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

#include "expression/ast/node.hpp"
#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/scan_plan.hpp"
#include "vortex_scan/device_sessions.hpp"
#include "vortex_scan/encoded_pin.hpp"
#include "vortex_scan/lookahead.hpp"
#include "vortex_scan/transfer_options.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <duckdb/common/arrow/arrow.hpp>

#include <atomic>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_set>

namespace sirius::op::scan {

// Checks the projected and DuckDB-retained filter columns in column_ids. Unread
// columns keep an empty native type so CPU-only types do not reject a projection.
duckdb::vector<sirius::logical_type> vortex_gpu_scan_types(
  vortex_scan::bind_data const& data, duckdb::vector<duckdb::ColumnIndex> const& column_ids);

// Planning declines if any schedulable GPU lacks an independent selected-device session.
void check_vortex_gpu_devices(vortex_scan::device_sessions const& sessions,
                              std::span<int const> device_ids);

// Checks LIST/STRING offsets and LIST child counts at every nested level using host metadata
// only. Throws NotImplementedException before a split exceeds cuDF size_type.
void check_vortex_concat_capacity(std::span<cudf::table_view const> batches);

// Given sorted layout boundaries and begin < limit, prefer whole intervals near soft_rows.
// An interval wider than hard_rows is split to respect cuDF capacity.
uint64_t vortex_split_end(uint64_t begin,
                          uint64_t limit,
                          uint64_t soft_rows,
                          uint64_t hard_rows,
                          std::span<uint64_t const> boundaries);

namespace testing {
// Temporarily lower only the concatenation capacity check. Only one guard can be active.
class scoped_vortex_concat_capacity_limit {
 public:
  explicit scoped_vortex_concat_capacity_limit(cudf::size_type limit);
  ~scoped_vortex_concat_capacity_limit();
  scoped_vortex_concat_capacity_limit(scoped_vortex_concat_capacity_limit const&) = delete;
  scoped_vortex_concat_capacity_limit& operator=(scoped_vortex_concat_capacity_limit const&) =
    delete;

 private:
  cudf::size_type _previous_limit;
};
}  // namespace testing

/** @brief Bound Vortex scan, optionally using Sirius encoded-byte transport. */
class vortex_ingestible_table_info : public ingestible_table_info {
 public:
  duckdb::unique_ptr<vortex_scan::bind_data> bind;
  std::shared_ptr<const vortex_scan::device_sessions> sessions;
  duckdb::ClientContext* context = nullptr;
  duckdb::vector<sirius::logical_type> returned_types;
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  duckdb::vector<duckdb::idx_t> projection_ids;
  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  std::size_t approximate_batch_size = 0;
  std::size_t output_arity           = 0;
  // Pin-time only: store one batch per layout interval; the byte budget bounds sub-decodes.
  bool pin_layout_batches = false;
  bool local_lookahead    = false;

  bool synthesizes_row_count() const override;
  std::span<std::string const> column_names() const override { return bind->names; }
  std::span<std::string const> file_paths() const override
  {
    return std::span<std::string const>(&bind->path, 1);
  }
  std::string display_name() const override { return bind->path; }
};

/** @brief Replayable half-open row range in one Vortex file, before filtering. */
class vortex_scan_info : public scan_info {
 public:
  vortex_scan_info(std::string file,
                   uint64_t begin,
                   uint64_t end,
                   std::size_t row_bytes,
                   std::vector<scan_info::fadvise_entry> hints = {})
    : scan_info(std::move(hints)),
      file(std::move(file)),
      row_begin(begin),
      row_end(end),
      row_bytes(row_bytes)
  {
  }
  std::string file;
  std::string source_generation;
  uint64_t row_begin;
  uint64_t row_end;
  std::size_t row_bytes;
  std::size_t estimated_bytes() const noexcept override;
};

/** @brief Imports Vortex row splits into task-owned cuDF tables and applies DuckDB table filters.
 */
class vortex_gpu_ingestible : public gpu_ingestible {
 public:
  explicit vortex_gpu_ingestible(std::unique_ptr<vortex_ingestible_table_info> info);
  void preflight_for_query() override;
  std::unique_ptr<batch_coalescer> create_batch_coalescer() const override;
  bool has_processed_all_metadata() const override { return _claimed.load(); }
  metadata_scan_task_t next_split_provider(io::ioctx_resolver resolve) override;
  std::function<void()> query_io_cleanup() const override;
  std::shared_ptr<vortex_scan::lookahead_observations> lookahead_statistics() const
  {
    return _lookahead->observations();
  }
  filtered_table materialize_metadata_to_table(
    scan_info const& info,
    cucascade::memory::memory_space const& mem_space,
    ::cuda::stream_ref stream,
    bool like_swar_fastpath,
    std::shared_ptr<const sirius::expression_query_caches> expression_caches,
    expression_query_policy policy   = {},
    scan_execution_context execution = {}) override;
  std::unique_ptr<cudf::table> post_filter_and_project(
    filtered_table&& input,
    cucascade::memory::memory_space const& mem_space,
    ::cuda::stream_ref stream,
    bool like_swar_fastpath,
    std::shared_ptr<const sirius::expression_query_caches> expression_caches,
    std::unique_ptr<cudf::column>* survivors = nullptr,
    std::span<std::size_t const> elided      = {},
    expression_query_policy policy           = {}) override;
  scan_filter_analysis const& filter_analysis() const override { return _filter_analysis; }
  bool has_row_filter() const noexcept override { return bool(_filter); }
  bool can_report_survivors() const noexcept override { return true; }
  bool can_serve_cached_view() const noexcept override;
  std::optional<cached_view_layout> view_layout(filtered_table const& input,
                                                std::span<std::size_t const> elided) const override;
  [[nodiscard]] bool output_assembly_is_leading_identity() const noexcept override;
  [[nodiscard]] bool output_is_leading_prefix() const noexcept override;
  ingestible_table_info const& table_info() const noexcept override { return *_info; }
  std::vector<std::size_t> materialized_column_order() const override;
  std::vector<std::size_t> filter_only_column_ids() const;
  std::shared_ptr<vortex_scan::io_observations> io_statistics() const
  {
    return _sources->observations();
  }
  std::shared_ptr<vortex_scan::batch_observations> batch_statistics() const noexcept
  {
    return _batch_observations;
  }
  ::vortex::cudf::TransferOptions const& transfer_options() const noexcept
  {
    return _transfer_options;
  }

 private:
  std::unique_ptr<vortex_ingestible_table_info> _info;
  // The transfer policy is fixed for all splits of this scan.
  ::vortex::cudf::TransferOptions const _transfer_options;
  std::shared_ptr<vortex_scan::query_sources> _sources;
  std::shared_ptr<vortex_scan::batch_observations> _batch_observations;
  struct filter_counters {
    std::atomic<std::uint64_t> decode_row_filtered{0}, sirius_refiltered{0};
    std::atomic<bool> emitted{false};
  };
  std::shared_ptr<filter_counters> _filter_counters = std::make_shared<filter_counters>();
  std::shared_ptr<vortex_scan::split_lookahead> _lookahead;
  mutable std::mutex _pooled_sessions_mutex;
  std::map<int, vortex_scan::pooled_device_session> _pooled_sessions;
  vortex_scan::pooled_device_session get_pooled_session(
    cucascade::memory::memory_space const& mem_space);
  filtered_table materialize_metadata_impl(scan_info const& info,
                                           cucascade::memory::memory_space const& mem_space,
                                           ::cuda::stream_ref stream,
                                           bool assemble_pin_layout);
  scan_plan _plan;
  // Gather projected columns only when filtering can produce the final output layout.
  bool _project_during_filter = false;
  std::unique_ptr<sirius::ast::node> _filter;
  scan_filter_analysis _filter_analysis;
  residual_filter _residual;
  std::unordered_set<std::size_t> _answerable_positions;
  std::optional<::vortex::Expression> _pushed_filter;
  // Device modes and decoded pins: boundaries common to the projected columns.
  std::vector<uint64_t> _layout_splits;
  std::size_t _row_bytes      = 0;
  std::size_t _max_array_size = 1;
  std::atomic<bool> _claimed{false};
};

std::shared_ptr<vortex_gpu_ingestible> make_ingestible(
  std::unique_ptr<vortex_ingestible_table_info> info);

}  // namespace sirius::op::scan
