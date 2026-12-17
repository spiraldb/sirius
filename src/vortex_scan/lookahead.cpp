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

#include "vortex_scan/lookahead.hpp"

#include "log/logging.hpp"

#include <chrono>
#include <limits>
#include <unordered_set>

namespace sirius::vortex_scan {
lookahead_limits configured_lookahead_limits(bool remote)
{
  lookahead_limits result;
  if (remote) result.native.max_bytes = 256ull << 20;
  return result;
}
lookahead_fields select_lookahead_fields(
  std::span<op::scan::scan_plan::data_column const> columns,
  std::span<predicate const> predicates,
  std::function<std::string_view(size_t)> const& original_name,
  lookahead_limits const& limits)
{
  lookahead_fields result{predicates.empty() ? "ordinary" : "native-predicate"};
  std::unordered_set<size_t> seen;
  size_t bytes = 0, visits = 0;
  auto add = [&](size_t id) {
    if (seen.contains(id)) return true;
    if (seen.size() >= limits.native.max_fields) return false;
    auto name = original_name(id);  // Invalid primary indices remain errors.
    if (name.size() > limits.native.max_field_name_bytes - bytes) return false;
    bytes += name.size();
    seen.insert(id);
    result.names.emplace_back(name);
    return true;
  };
  if (predicates.empty()) {
    // Bound even repeated columns before traversing a large input list.
    if (columns.size() > 4096)
      result.refused = true;
    else
      for (auto const& column : columns) {
        if (!add(column.primary_idx)) {
          result.refused = true;
          break;
        }
      }
  } else {
    using E    = duckdb::ExpressionType;
    auto visit = [&](auto&& self, predicate const& p, size_t depth) -> bool {
      if (++visits > 4096 || depth > 64) return false;
      if (!p.children.empty()) {
        if (p.children.size() > 4096 - visits) return false;
        if (p.type != E::CONJUNCTION_AND && p.type != E::CONJUNCTION_OR &&
            !(p.type == E::OPERATOR_NOT && p.children.size() == 1))
          return false;
        for (auto const& child : p.children)
          if (!self(self, child, depth + 1)) return false;
        return true;
      }
      switch (p.type) {
        case E::COMPARE_EQUAL:
        case E::COMPARE_NOTEQUAL:
        case E::COMPARE_LESSTHAN:
        case E::COMPARE_LESSTHANOREQUALTO:
        case E::COMPARE_GREATERTHAN:
        case E::COMPARE_GREATERTHANOREQUALTO:
        case E::COMPARE_IN:
        case E::COMPARE_NOT_IN:
        case E::OPERATOR_IS_NULL:
        case E::OPERATOR_IS_NOT_NULL: return add(p.column);
        default: return p.string_function != string_predicate::none && add(p.column);
      }
    };
    if (predicates.size() > 4096)
      result.refused = true;
    else
      for (auto const& p : predicates) {
        if (!visit(visit, p, 1)) {
          result.refused = true;
          break;
        }
      }
  }
  if (result.refused) result.names.clear();
  return result;
}

split_lookahead::split_lookahead(bool selected,
                                 io_mode mode,
                                 ::vortex::DataSource source,
                                 std::shared_ptr<retained_host_source> retained,
                                 std::shared_ptr<query_sources> sources,
                                 lookahead_fields fields,
                                 lookahead_limits limits,
                                 std::shared_ptr<retained_remote_source> remote)
  : _eligible(mode == io_mode::uring_cached || (remote && mode == io_mode::cuda_device)),
    _mode(mode),
    _remote(std::move(remote)),
    _source(std::move(source)),
    _retained(std::move(retained)),
    _sources(std::move(sources)),
    _fields(std::move(fields)),
    _limits(limits)
{
  _stats->selected = selected;
  _stats->stage    = _fields.stage;
  if (_limits.range_records >
        std::numeric_limits<size_t>::max() / sizeof(cudf::io::text::byte_range_info) ||
      _limits.calls >
        std::numeric_limits<size_t>::max() / sizeof(op::scan::scan_info::fadvise_entry))
    throw std::invalid_argument("Vortex lookahead metadata bound overflows");
}
std::vector<op::scan::scan_info::fadvise_entry> split_lookahead::plan(uint64_t begin, uint64_t end)
{
  ++_stats->splits;
  if (!_stats->selected) {
    ++_stats->disabled;
    return {};
  }
  if (!_eligible || (!_retained && !_remote)) {
    ++_stats->ineligible;
    return {};
  }
  if (_fields.refused) {
    ++_stats->fields_refused;
    return {};
  }
  if (begin == end || _fields.names.empty()) {
    ++_stats->empty;
    return {};
  }
  std::lock_guard lock(_mutex);
  if (_calls >= _limits.calls) {
    ++_stats->calls_exhausted;
    return {};
  }
  auto remaining = _limits.range_records - _capacity;
  if (!remaining) {
    ++_stats->ranges_exhausted;
    return {};
  }
  // Exhausted ledgers require no datasource allocation or fstat. Admission
  // remains held through the native call; query close drains admitted planners.
  auto admitted = _sources->duplicate_for_lookahead();
  if (!admitted) {
    ++_stats->ineligible;
    return {};
  }
  _stats->effective = true;
  ++_calls;
  ++_stats->attempted;
  auto started = std::chrono::steady_clock::now();
  struct timer {
    lookahead_observations& stats;
    std::chrono::steady_clock::time_point started;
    ~timer()
    {
      stats.planning_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    }
  } timing{*_stats, started};
  auto limits         = _limits.native;
  limits.max_segments = std::min<uint64_t>(limits.max_segments, remaining);
  std::vector<std::string_view> names;
  names.reserve(_fields.names.size());
  for (auto const& field : _fields.names)
    names.push_back(field);
  auto validate = [&] {
    // Remote execution was validated before split publication. Planning is metadata-only;
    // its duplicate retains the generation, and every new cache fill uses checked GETs.
    if (!_remote) _retained->validate();
  };
  validate();
  auto hints = _source.segment_hints(names, begin, end, limits);
  validate();
  using S = ::vortex::SegmentHintStatus;
  switch (hints.status) {
    case S::UnsupportedSource: ++_stats->unsupported_source; return {};
    case S::UnsupportedLayout: ++_stats->unsupported_layout; return {};
    case S::BudgetExceeded: ++_stats->native_budget; return {};
    case S::Ready: break;
  }
  if (hints.ranges.empty()) {
    ++_stats->empty;
    return {};
  }
  if (hints.ranges.size() > limits.max_segments)
    throw std::runtime_error("Vortex hint count exceeded bound");
  std::vector<cudf::io::text::byte_range_info> ranges;
  ranges.reserve(hints.ranges.size());
  if (ranges.capacity() > remaining) {
    ++_stats->ranges_exhausted;
    return {};
  }
  uint64_t bytes   = 0;
  auto source_size = _remote ? _remote->size() : _retained->size();
  for (auto const& hint : hints.ranges) {
    if (hint.offset > source_size || hint.length > source_size - hint.offset ||
        hint.offset > uint64_t(std::numeric_limits<int64_t>::max()) ||
        hint.length > uint64_t(std::numeric_limits<int64_t>::max()) - hint.offset ||
        !hint.alignment_bytes || (hint.alignment_bytes & (hint.alignment_bytes - 1)) ||
        hint.offset % hint.alignment_bytes != 0 || hint.length > limits.max_bytes - bytes)
      throw std::runtime_error("Invalid Vortex encoded segment hint");
    bytes += hint.length;
    ranges.emplace_back(hint.offset, hint.length);
  }
  _capacity += ranges.capacity();
  _stats->ranges += ranges.size();
  _stats->range_capacity = _capacity;
  _stats->logical_bytes += bytes;
  ++_stats->ready;
  // Logical range-record allowances, not allocator/RSS measurements. Native
  // traversal nodes/masks have separate limits; only C++ vector capacity is observed.
  auto native_bound = limits.max_segments * sizeof(::vortex::SegmentHintRange);
  _stats->native_range_record_bound_bytes =
    std::max(_stats->native_range_record_bound_bytes.load(), native_bound);
  _stats->binding_range_record_bound_bytes =
    std::max(_stats->binding_range_record_bound_bytes.load(), native_bound);
  auto cpp_bytes = hints.ranges.capacity() * sizeof(::vortex::SegmentHintRange) +
                   ranges.capacity() * sizeof(cudf::io::text::byte_range_info);
  _stats->cpp_range_peak_bytes = std::max(_stats->cpp_range_peak_bytes.load(), cpp_bytes);
  _stats->retained_metadata_bytes =
    _capacity * sizeof(cudf::io::text::byte_range_info) +
    _stats->ready.load() * sizeof(op::scan::scan_info::fadvise_entry);
  std::vector<op::scan::scan_info::fadvise_entry> result;
  result.push_back({std::move(admitted->datasource), std::move(ranges)});
  return result;
}
void split_lookahead::log_observations() const noexcept
{
  if (!_stats->selected) return;
  try {
    SIRIUS_LOG_DEBUG(
      "[vortex-lookahead] selected={} effective={} mode={} backend={} stage={} splits={} "
      "attempted={} "
      "ready={} empty={} disabled={} ineligible={} fields_refused={} unsupported_source={} "
      "unsupported_layout={} native_budget={} calls_exhausted={} ranges_exhausted={} "
      "range_records={} range_capacity={} logical_bytes={} planning_ns={} "
      "retained_range_entry_bytes={} "
      "native_range_record_bound_bytes={} binding_range_record_bound_bytes={} "
      "cpp_range_peak_bytes={} call_limit={} range_limit={} per_call_segments={} "
      "per_call_bytes={}",
      _stats->selected,
      _stats->effective.load(),
      io_mode_name(_mode),
      _remote ? "rest" : "local",
      _stats->stage,
      _stats->splits.load(),
      _stats->attempted.load(),
      _stats->ready.load(),
      _stats->empty.load(),
      _stats->disabled.load(),
      _stats->ineligible.load(),
      _stats->fields_refused.load(),
      _stats->unsupported_source.load(),
      _stats->unsupported_layout.load(),
      _stats->native_budget.load(),
      _stats->calls_exhausted.load(),
      _stats->ranges_exhausted.load(),
      _stats->ranges.load(),
      _stats->range_capacity.load(),
      _stats->logical_bytes.load(),
      _stats->planning_ns.load(),
      _stats->retained_metadata_bytes.load(),
      _stats->native_range_record_bound_bytes.load(),
      _stats->binding_range_record_bound_bytes.load(),
      _stats->cpp_range_peak_bytes.load(),
      _limits.calls,
      _limits.range_records,
      _limits.native.max_segments,
      _limits.native.max_bytes);
  } catch (...) {
    // Logging may fail during noexcept query cleanup.
  }
}
}  // namespace sirius::vortex_scan
