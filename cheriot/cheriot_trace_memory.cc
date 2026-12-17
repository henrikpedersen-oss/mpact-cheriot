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

#include "cheriot/cheriot_trace_memory.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "mpact/sim/generic/data_buffer.h"
#include "mpact/sim/generic/instruction.h"

namespace mpact {
namespace sim {
namespace cheriot {

void CheriotTraceMemory::Load(uint64_t address, DataBuffer* db,
                              Instruction* inst, ReferenceCount* context) {
  memory_->Load(address, db, inst, context);
  Record(/*is_store=*/false, address, db, nullptr);
}

void CheriotTraceMemory::Load(DataBuffer* address_db, DataBuffer* mask_db,
                              int el_size, DataBuffer* db, Instruction* inst,
                              ReferenceCount* context) {
  memory_->Load(address_db, mask_db, el_size, db, inst, context);
}

void CheriotTraceMemory::Store(uint64_t address, DataBuffer* db) {
  memory_->Store(address, db);
  Record(/*is_store=*/true, address, db, nullptr);
}

void CheriotTraceMemory::Store(DataBuffer* address, DataBuffer* mask,
                               int el_size, DataBuffer* db) {
  memory_->Store(address, mask, el_size, db);
}

void CheriotTraceMemory::Record(bool is_store, uint64_t address,
                                const DataBuffer* db, const DataBuffer* tags) {
  Access access{is_store, address, {}, {}};
  // A load of tags only has no data buffer.
  if (db != nullptr) {
    auto bytes = db->Get<uint8_t>();
    access.data.assign(bytes.begin(), bytes.end());
  }
  if (tags != nullptr) {
    auto bits = tags->Get<uint8_t>();
    access.tags.assign(bits.begin(), bits.end());
  }
  accesses_.push_back(std::move(access));
}

std::string CheriotTraceMemory::AsString(const Access& access) {
  std::string output = absl::StrFormat(
      "%s 0x%08X:", access.is_store ? "store" : "load ", access.address);
  // Print the data as little-endian values of at most 8 bytes, most
  // significant byte first.
  for (size_t start = 0; start < access.data.size(); start += 8) {
    size_t end = std::min(access.data.size(), start + 8);
    absl::StrAppend(&output, " 0x");
    for (size_t i = end; i > start; --i) {
      absl::StrAppend(&output, absl::StrFormat("%02X", access.data[i - 1]));
    }
  }
  if (!access.tags.empty()) {
    absl::StrAppend(&output, " tag:");
    for (uint8_t tag : access.tags) absl::StrAppend(&output, " ", tag ? 1 : 0);
  }
  return output;
}

}  // namespace cheriot
}  // namespace sim
}  // namespace mpact
