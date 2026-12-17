// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Tests the --trace output: each executed instruction, the memory accesses it
// completed, then its architectural register writes or the trap it raised,
// and each interrupt taken. Accesses by the simulator, the trap callback or the
// debugger are not the instruction's and are not traced.

#include <cstdint>
#include <string>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "cheriot/cheriot_decoder.h"
#include "cheriot/cheriot_register.h"
#include "cheriot/cheriot_state.h"
#include "cheriot/cheriot_top.h"
#include "googlemock/include/gmock/gmock.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/proto/component_data.pb.h"
#include "mpact/sim/util/memory/tagged_flat_demand_memory.h"

ABSL_DECLARE_FLAG(bool, trace);

namespace {

using ::mpact::sim::cheriot::CheriotDecoder;
using ::mpact::sim::cheriot::CheriotRegister;
using ::mpact::sim::cheriot::CheriotState;
using ::mpact::sim::cheriot::CheriotTop;
using ::mpact::sim::proto::ComponentValueEntry;
using ::mpact::sim::util::TaggedFlatDemandMemory;
using ::testing::_;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::IsEmpty;
using ::testing::Matcher;
using ::testing::MatchesRegex;
using ::testing::StartsWith;

constexpr uint32_t kCode = 0x1000;     // First instruction.
constexpr uint32_t kHandler = 0x2000;  // MTCC address (trap vector).
constexpr uint32_t kData = 0x3000;     // Address in c11 (ca1).

// One 32-bit encoding per instruction.
const std::vector<uint32_t> kProgram = {
    0x0050'0513,  // 0x1000 addi a0, zero, 5
    0x0070'0013,  // 0x1004 addi zero, zero, 7
    0x00a5'a023,  // 0x1008 sw a0, 0(ca1)
    0x0005'a603,  // 0x100c lw a2, 0(ca1)
    0x0005'a603,  // 0x1010 lw a2, 0(ca1): the same value again
    0x00b5'b423,  // 0x1014 csc ca1, 8(ca1)
    0x00a5'b823,  // 0x1018 csc ca0, 16(ca1): an untagged value
    0x0085'b683,  // 0x101c clc ca3, 8(ca1)
    0x3435'1773,  // 0x1020 csrrw a4, mtval, a0
    0x00a5'a82f,  // 0x1024 amoadd.w a6, a0, (a1)
    0x1005'a8af,  // 0x1028 lr.w a7, (a1)
    0x18a5'ae2f,  // 0x102c sc.w t3, a0, (a1): succeeds
    0x18a5'ae2f,  // 0x1030 sc.w t3, a0, (a1): fails, no reservation
    0x0000'2783,  // 0x1034 lw a5, 0(cnull): tag violation
};

Matcher<std::string> Instruction(uint32_t address) {
  return StartsWith(absl::StrCat("[0x", absl::Hex(address), "] "));
}

class CheriotTraceTest : public testing::Test {
 protected:
  ~CheriotTraceTest() override {
    delete top_;
    delete decoder_;
    delete state_;
    delete mem_;
    absl::SetFlag(&FLAGS_trace, false);
  }

  // CheriotTop reads --trace when it is created.
  void Create(bool trace, const std::vector<uint32_t>& program) {
    absl::SetFlag(&FLAGS_trace, trace);
    mem_ = new TaggedFlatDemandMemory(8);
    state_ = new CheriotState("test", mem_);
    decoder_ = new CheriotDecoder(state_, mem_);
    top_ = new CheriotTop("test", state_, decoder_);
    state_->pcc()->ResetExecuteRoot();
    state_->pcc()->set_address(kCode);
    state_->mtcc()->ResetExecuteRoot();
    state_->mtcc()->set_address(kHandler);
    auto* ca1 = static_cast<CheriotRegister*>(state_->registers()->at("c11"));
    ca1->ResetMemoryRoot();
    ca1->set_address(kData);
    for (int i = 0; i < program.size(); ++i) {
      auto* db = state_->db_factory()->Allocate<uint32_t>(1);
      db->Set<uint32_t>(0, program[i]);
      mem_->Store(kCode + 4 * i, db);
      db->DecRef();
    }
  }

  // Steps the program and returns the trace lines it logged.
  std::vector<std::string> Run(int steps) {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    std::vector<std::string> lines;
    EXPECT_CALL(log, Log(absl::LogSeverity::kInfo, _, _))
        .WillRepeatedly([&lines](absl::LogSeverity, const std::string&,
                                 const std::string& message) {
          if (absl::StartsWith(message, "[") ||
              absl::StartsWith(message, "    ")) {
            lines.push_back(message);
          }
        });
    log.StartCapturingLogs();
    CHECK_OK(top_->Step(steps).status());
    log.StopCapturingLogs();
    return lines;
  }

  TaggedFlatDemandMemory* mem_ = nullptr;
  CheriotState* state_ = nullptr;
  CheriotDecoder* decoder_ = nullptr;
  CheriotTop* top_ = nullptr;
};

TEST_F(CheriotTraceTest, RegistersMemoryAtomicsAndTrap) {
  Create(/*trace=*/true, kProgram);
  auto lines = Run(kProgram.size());
  SCOPED_TRACE(absl::StrJoin(lines, "\n"));
  std::vector<Matcher<std::string>> expected = {
      Instruction(0x1000),
      Eq("    a0 <- 0x00000005"),
      Instruction(0x1004),  // Nothing for x0.
      Instruction(0x1008),
      Eq("    store 0x00003000: 0x00000005"),
      Instruction(0x100c),
      Eq("    load  0x00003000: 0x00000005"),
      Eq("    a2 <- 0x00000005"),
      Instruction(0x1010),
      Eq("    load  0x00003000: 0x00000005"),
      Eq("    a2 <- 0x00000005"),
      Instruction(0x1014),
      MatchesRegex("    store 0x00003008: 0x[0-9A-F]{16} tag: 1"),
      Instruction(0x1018),
      MatchesRegex("    store 0x00003010: 0x[0-9A-F]{8}00000005 tag: 0"),
      Instruction(0x101c),
      MatchesRegex("    load  0x00003008: 0x[0-9A-F]{16} tag: 1"),
      StartsWith("    ca3 <- 0x00003000 (v:1 "),
      Instruction(0x1020),  // Nothing for the CSR operand.
      Eq("    a4 <- 0x00000000"),
      Instruction(0x1024),
      Eq("    load  0x00003000: 0x00000005"),
      Eq("    store 0x00003000: 0x0000000A"),
      Eq("    a6 <- 0x00000005"),
      Instruction(0x1028),
      Eq("    load  0x00003000: 0x0000000A"),
      Eq("    a7 <- 0x0000000A"),
      Instruction(0x102c),
      Eq("    store 0x00003000: 0x00000005"),
      Eq("    t3 <- 0x00000000"),
      Instruction(0x1030),  // No store.
      Eq("    t3 <- 0x00000001"),
      Instruction(0x1034),  // No load and no register write.
      MatchesRegex("    trap: mcause 0x1C mtval 0x[0-9A-F]{8}"),
  };
  EXPECT_THAT(lines, ElementsAreArray(expected));
}

// The instruction word the simulator reads for mtval is not a program load.
TEST_F(CheriotTraceTest, IllegalInstruction) {
  Create(/*trace=*/true, {0x0000'0000});
  EXPECT_THAT(Run(1), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000),
                           Eq("    trap: mcause 0x2 mtval 0x00000000")}));
}

// The data cache passes the simulator's read of the instruction word to memory
// with an instruction of its own. That read is still not a program load.
TEST_F(CheriotTraceTest, IllegalInstructionWithDCache) {
  Create(/*trace=*/true, {
                             0x0050'0513,  // addi a0, zero, 5
                             0x00a5'a023,  // sw a0, 0(ca1)
                             0x0005'a603,  // lw a2, 0(ca1)
                             0x0000'0000,  // illegal
                         });
  // As the Renode wrapper does for its data cache.
  ComponentValueEntry dcache_value;
  dcache_value.set_name("dcache");
  dcache_value.set_string_value("1k,16,1,true");
  CHECK_OK(top_->GetConfig("dcache")->Import(&dcache_value));
  top_->dcache()->set_tagged_memory(state_->tagged_memory());
  state_->set_tagged_memory(top_->dcache());
  EXPECT_THAT(Run(4), ElementsAreArray<Matcher<std::string>>({
                          Instruction(0x1000),
                          Eq("    a0 <- 0x00000005"),
                          Instruction(0x1004),
                          Eq("    store 0x00003000: 0x00000005"),
                          Instruction(0x1008),
                          Eq("    load  0x00003000: 0x00000005"),
                          Eq("    a2 <- 0x00000005"),
                          Instruction(0x100c),
                          Eq("    trap: mcause 0x2 mtval 0x00000000"),
                      }));
}

// A fault that the trap callback handles writes no register.
TEST_F(CheriotTraceTest, LoadFaultHandledByCallback) {
  Create(/*trace=*/true, {
                             0x0070'0793,  // addi a5, zero, 7
                             0x0000'2783,  // lw a5, 0(cnull)
                         });
  int traps = 0;
  state_->set_on_trap([&traps](bool, uint64_t, uint64_t, uint64_t,
                               const ::mpact::sim::generic::Instruction*) {
    ++traps;
    return true;
  });
  EXPECT_THAT(Run(2), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000), Eq("    a5 <- 0x00000007"),
                           Instruction(0x1004)}));
  EXPECT_EQ(traps, 1);
}

TEST_F(CheriotTraceTest, PccFaultHandledByCallback) {
  Create(/*trace=*/true, {0x0050'0513});
  int traps = 0;
  state_->set_on_trap([&traps](bool, uint64_t, uint64_t, uint64_t,
                               const ::mpact::sim::generic::Instruction*) {
    ++traps;
    return true;
  });
  state_->pcc()->Invalidate();
  EXPECT_THAT(Run(1),
              ElementsAreArray<Matcher<std::string>>({Instruction(0x1000)}));
  EXPECT_EQ(traps, 1);
}

// A store by the trap callback is not the instruction's store.
TEST_F(CheriotTraceTest, StoresByTrapCallback) {
  Create(/*trace=*/true, {0x0000'0000});
  // A debug store, and two stores through the state without an instruction.
  state_->set_on_trap([this](bool, uint64_t, uint64_t, uint64_t,
                             const ::mpact::sim::generic::Instruction*) {
    for (uint32_t i = 0; i < 3; ++i) {
      auto* db = state_->db_factory()->Allocate<uint32_t>(1);
      db->Set<uint32_t>(0, 0x1234'5670 + i);
      if (i == 0) {
        state_->DbgStoreMemory(kData, db);
      } else {
        state_->StoreMemory(nullptr, kData + 4 * i, db);
      }
      db->DecRef();
    }
    return false;
  });
  EXPECT_THAT(Run(1), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000),
                           Eq("    trap: mcause 0x2 mtval 0x00000000")}));
  auto* db = state_->db_factory()->Allocate<uint32_t>(3);
  mem_->Load(kData, db, nullptr, nullptr);
  EXPECT_THAT(
      db->Get<uint32_t>(),
      ElementsAreArray<uint32_t>({0x1234'5670, 0x1234'5671, 0x1234'5672}));
  db->DecRef();
}

// Between instructions the state does not record, so a host store through
// the state is neither traced nor held.
TEST_F(CheriotTraceTest, StateStoreBetweenSteps) {
  Create(/*trace=*/true, {0x0050'0513});
  auto* db = state_->db_factory()->Allocate<uint32_t>(1);
  db->Set<uint32_t>(0, 0x1234'5678);
  state_->StoreMemory(nullptr, kData, db);
  EXPECT_EQ(state_->store_db(), nullptr);
  EXPECT_THAT(Run(1), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000), Eq("    a0 <- 0x00000005")}));
  EXPECT_FALSE(state_->tracing_active());
  state_->StoreMemory(nullptr, kData, db);
  EXPECT_EQ(state_->store_db(), nullptr);
  db->DecRef();
}

// Memory written by the debugger while halted is not traced.
TEST_F(CheriotTraceTest, DebugWritesBetweenSteps) {
  Create(/*trace=*/true, {0x0050'0513});
  for (uint32_t i = 0; i < 256; ++i) {
    CHECK_OK(top_->WriteMemory(kData + 4 * i, &i, sizeof(i)).status());
  }
  EXPECT_THAT(Run(1), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000), Eq("    a0 <- 0x00000005")}));
}

TEST_F(CheriotTraceTest, PccFault) {
  Create(/*trace=*/true, {0x0050'0513});
  state_->pcc()->Invalidate();
  EXPECT_THAT(Run(1), ElementsAreArray<Matcher<std::string>>(
                          {Instruction(0x1000),
                           MatchesRegex("    trap: mcause 0x1C mtval "
                                        "0x[0-9A-F]{8}")}));
}

TEST_F(CheriotTraceTest, Interrupt) {
  Create(/*trace=*/true, {0x0050'0513});
  state_->mstatus()->set_mie(1);
  state_->mstatus()->Submit();
  state_->mie()->set_mtie(1);
  state_->mip()->set_mtip(1);
  state_->CheckForInterrupt();
  EXPECT_THAT(Run(1),
              ElementsAreArray<Matcher<std::string>>(
                  {Instruction(0x1000), Eq("    a0 <- 0x00000005"),
                   Eq("[interrupt] mcause 0x80000007 epc 0x00001004")}));
}

TEST_F(CheriotTraceTest, NothingWithoutTheFlag) {
  Create(/*trace=*/false, kProgram);
  EXPECT_THAT(Run(kProgram.size()), IsEmpty());
}

}  // namespace
