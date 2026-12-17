/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "op/scan/gpu_ingestible_types.hpp"
#include "op/scan/scan_plan.hpp"
#include "vortex_scan/vortex_table_function.hpp"

namespace sirius::vortex_scan {

struct lookahead_limits {
  size_t calls         = 1024;
  size_t range_records = 65536;
  ::vortex::SegmentHintLimits native{128, 1, 4096, 65536, 64, 1024, 64 * 1024 * 1024, 65536};
};
lookahead_limits configured_lookahead_limits(bool remote);
struct lookahead_fields {
  std::string stage;
  std::vector<std::string> names;
  bool refused = false;
};
// Traversal and copies are bounded before allocation; names are literal top-level fields.
lookahead_fields select_lookahead_fields(
  std::span<op::scan::scan_plan::data_column const> columns,
  std::span<predicate const> predicates,
  std::function<std::string_view(size_t)> const& original_name,
  lookahead_limits const& limits = {});

struct lookahead_observations {
  bool selected = false;
  std::string stage;
  std::atomic<bool> effective{false};
  std::atomic<uint64_t> splits{0}, attempted{0}, ready{0}, empty{0}, disabled{0}, ineligible{0};
  std::atomic<uint64_t> fields_refused{0}, unsupported_source{0}, unsupported_layout{0},
    native_budget{0}, calls_exhausted{0}, ranges_exhausted{0};
  std::atomic<uint64_t> ranges{0}, range_capacity{0}, logical_bytes{0}, planning_ns{0},
    native_range_record_bound_bytes{0}, binding_range_record_bound_bytes{0},
    cpp_range_peak_bytes{0}, retained_metadata_bytes{0};
};

// One ledger per ingestible, shared with every coalescer/retry. No GPU session,
// raw operator pointer, fadvise handle, or IO is created by the metadata helper.
class split_lookahead {
 public:
  split_lookahead(bool selected,
                  io_mode mode,
                  ::vortex::DataSource source,
                  std::shared_ptr<retained_host_source> retained,
                  std::shared_ptr<query_sources> sources,
                  lookahead_fields fields,
                  lookahead_limits limits                        = {},
                  std::shared_ptr<retained_remote_source> remote = nullptr);
  std::vector<op::scan::scan_info::fadvise_entry> plan(uint64_t begin, uint64_t end);
  std::shared_ptr<lookahead_observations> observations() const { return _stats; }
  void log_observations() const noexcept;

 private:
  bool _eligible;
  io_mode _mode;
  std::shared_ptr<retained_remote_source> _remote;
  ::vortex::DataSource _source;
  std::shared_ptr<retained_host_source> _retained;
  std::shared_ptr<query_sources> _sources;
  lookahead_fields _fields;
  lookahead_limits _limits;
  std::shared_ptr<lookahead_observations> _stats = std::make_shared<lookahead_observations>();
  std::mutex _mutex;  // Serial native calls; no IO/cleanup wait while held.
  size_t _calls = 0, _capacity = 0;
};
}  // namespace sirius::vortex_scan
