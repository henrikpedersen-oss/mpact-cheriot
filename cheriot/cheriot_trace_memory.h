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

#ifndef MPACT_CHERIOT_CHERIOT_TRACE_MEMORY_H_
#define MPACT_CHERIOT_CHERIOT_TRACE_MEMORY_H_

#include <cstdint>
#include <string>
#include <vector>

#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"
#include "mpact/sim/util/memory/memory_interface.h"

namespace mpact {
namespace sim {
namespace cheriot {

using ::mpact::sim::generic::DataBuffer;
using ::mpact::sim::generic::Instruction;
using ::mpact::sim::generic::ReferenceCount;

// Collects the scalar loads and stores of one instruction for --trace. It sits
// between the atomic memory unit and its memory, and records every access the
// unit makes (LR, SC, AMO). The top adds the core's other loads and stores,
// which CheriotState records. Vector accesses are forwarded but not recorded.
class CheriotTraceMemory : public util::MemoryInterface {
 public:
  struct Access {
    bool is_store;
    uint64_t address;
    std::vector<uint8_t> data;
    // One entry per tag granule for a capability access, else empty.
    std::vector<uint8_t> tags;
  };

  explicit CheriotTraceMemory(util::MemoryInterface* memory)
      : memory_(memory) {}

  void Load(uint64_t address, DataBuffer* db, Instruction* inst,
            ReferenceCount* context) override;
  void Load(DataBuffer* address_db, DataBuffer* mask_db, int el_size,
            DataBuffer* db, Instruction* inst,
            ReferenceCount* context) override;
  void Store(uint64_t address, DataBuffer* db) override;
  void Store(DataBuffer* address, DataBuffer* mask, int el_size,
             DataBuffer* db) override;

  // Adds a completed access. tags is null for a non-capability access.
  void Record(bool is_store, uint64_t address, const DataBuffer* db,
              const DataBuffer* tags);

  // The accesses since the last call to Clear().
  const std::vector<Access>& accesses() const { return accesses_; }
  void Clear() { accesses_.clear(); }

  // A text representation of one access, e.g. "load  0x00001000: 0x12345678".
  static std::string AsString(const Access& access);

 private:
  util::MemoryInterface* memory_;
  std::vector<Access> accesses_;
};

}  // namespace cheriot
}  // namespace sim
}  // namespace mpact

#endif  // MPACT_CHERIOT_CHERIOT_TRACE_MEMORY_H_
