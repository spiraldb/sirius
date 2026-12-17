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

#include "op/scan/vortex_gpu_ingestible.hpp"

#include "cudf/column_data_buffer.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression_evaluator/expression_evaluator.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/scan/scan_utils.hpp"
#include "sirius_config.hpp"
#include "vortex_scan/encoded_pin.hpp"
#include "vortex_scan/integration_options.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>

#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>

namespace sirius::op::scan {
namespace {
using namespace duckdb;

// Natural CUDA layout blocks at or above this row count are emitted one block per unpinned
// split so concurrent pipeline threads do not concatenate multiple large blocks at once.
constexpr uint64_t kUnpinnedSingleBlockThreshold = 1'000'000;

std::size_t add_column(scan_plan& plan,
                       vortex_scan::bind_data const& bind,
                       std::size_t id,
                       scan_column_layout::data_role role)
{
  for (std::size_t pos = 0; pos < plan.data_columns.size(); ++pos) {
    if (plan.data_columns[pos].primary_idx == id) { return pos; }
  }
  plan.data_columns.push_back({id, bind.names.at(id)});
  plan.columns.data_roles.push_back(role);
  plan.columns.materialized_primary_indices.push_back(id);
  return plan.data_columns.size() - 1;
}

// Row-count splits can decode a boundary block twice. Device reads prefer layout boundaries.
class vortex_batch_coalescer : public batch_coalescer {
 public:
  vortex_batch_coalescer(std::string file,
                         std::string generation,
                         scan_contract_id contract,
                         std::size_t row_bytes,
                         std::size_t budget,
                         std::size_t max_array_size,
                         std::shared_ptr<vortex_scan::split_lookahead> lookahead,
                         std::vector<uint64_t> layout_splits = {},
                         bool pin_layout_batches             = false)
    : _lookahead(std::move(lookahead)),
      _layout_splits(std::move(layout_splits)),
      _file(std::move(file)),
      _generation(std::move(generation)),
      _contract(contract),
      _row_bytes(row_bytes),
      _budget(budget),
      _pin_layout_batches(pin_layout_batches),
      // Leave room for the terminal LIST/STRING offset in every split.
      // ARRAYs also need a size_type-sized value child.
      _hard_rows(
        std::min<std::size_t>(std::numeric_limits<cudf::size_type>::max() - 1,
                              std::numeric_limits<cudf::size_type>::max() / max_array_size)),
      _rows(std::min<std::size_t>(std::max<std::size_t>(budget / row_bytes, 256), _hard_rows))
  {
  }

  std::size_t target_batch_bytes() const noexcept override { return _budget; }

  cursor_step advance(scan_info& input, std::size_t& cursor, std::size_t) override
  {
    auto const& source = dynamic_cast<vortex_scan_info const&>(input);
    auto const begin   = source.row_begin + cursor;
    if (begin >= source.row_end) return {nullptr, true};
    uint64_t end;
    if (_pin_layout_batches) {
      auto const next = std::upper_bound(_layout_splits.begin(), _layout_splits.end(), begin);
      auto const layout_end =
        next == _layout_splits.end() ? source.row_end : std::min<uint64_t>(*next, source.row_end);
      end = begin + std::min<uint64_t>(layout_end - begin, _hard_rows);
      if (end < layout_end)
        SIRIUS_LOG_WARN(
          "[vortex_pin] decoded layout split requires extra stored batches: "
          "file='{}' begin={} layout_end={} hard_rows={}",
          source.file,
          begin,
          layout_end,
          _hard_rows);
    } else {
      end = vortex_split_end(begin, source.row_end, _rows, _hard_rows, _layout_splits);
    }
    auto split = std::make_unique<vortex_scan_info>(
      source.file, begin, end, _row_bytes, _lookahead->plan(begin, end));
    split->source_generation = _generation;
    split->set_contract_payload(_contract, {}, {});
    cursor   = end - source.row_begin;
    _emitted = true;
    return {std::move(split), end == source.row_end};
  }

  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info> info) override
  {
    std::vector<std::unique_ptr<scan_info>> result;
    std::size_t cursor = 0;
    for (;;) {
      auto step = advance(*info, cursor, 1);
      if (step.batch) result.push_back(std::move(step.batch));
      if (step.finished) return result;
    }
  }
  std::vector<std::unique_ptr<scan_info>> flush() override
  {
    std::vector<std::unique_ptr<scan_info>> result;
    if (!_emitted) {
      // Sirius waits for at least one split per scan, so emit an empty split
      // for zero-row or fully pruned files.
      auto split               = std::make_unique<vortex_scan_info>(_file, 0, 0, _row_bytes);
      split->source_generation = _generation;
      split->set_contract_payload(_contract, {}, {});
      result.push_back(std::move(split));
      _emitted = true;
    }
    return result;
  }

 private:
  std::shared_ptr<vortex_scan::split_lookahead> _lookahead;
  std::vector<uint64_t> _layout_splits;
  std::string _file;
  std::string _generation;
  scan_contract_id _contract;
  std::size_t _row_bytes;
  std::size_t _budget;
  bool _pin_layout_batches;
  std::size_t _hard_rows;
  std::size_t _rows;
  bool _emitted = false;
};

// This is also the empty-column construction contract. Nested ARRAYs cannot
// use the result collector's top-level fixed-stride copy_array path.
std::optional<sirius::logical_type> vortex_gpu_type(LogicalType const& type, bool top_level = true)
{
  switch (type.id()) {
    case LogicalTypeId::STRUCT:
      for (auto const& child : StructType::GetChildTypes(type)) {
        if (!vortex_gpu_type(child.second, false)) { return std::nullopt; }
      }
      break;
    case LogicalTypeId::LIST:
      if (!vortex_gpu_type(ListType::GetChildType(type), false)) { return std::nullopt; }
      break;
    case LogicalTypeId::ARRAY: {
      if (!top_level) { return std::nullopt; }
      auto const& child = ArrayType::GetChildType(type);
      auto native       = vortex_gpu_type(child, false);
      // copy_array memcpys at the DuckDB width; strings and nested children
      // need a different collector, and small decimals have mismatched widths.
      if (!native || !native->is_fixed_width() ||
          GetTypeIdSize(child.InternalType()) != native->fixed_width_byte_size()) {
        return std::nullopt;
      }
      break;
    }
    default: break;
  }
  try {
    auto native = sirius::from_duckdb(type);
    if (sirius::get_cudf_type(native)) { return native; }
  } catch (InvalidInputException const&) {
    // An unmapped leaf (e.g. TIMESTAMPTZ) is a plan-time decline, including
    // when it precedes a usable COUNT(*) carrier.
  }
  return std::nullopt;
}

std::unique_ptr<cudf::column> empty_column(LogicalType const& type,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr,
                                           bool top_level = true)
{
  D_ASSERT(vortex_gpu_type(type, top_level));
  if (type.id() == LogicalTypeId::STRUCT) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (auto const& child : StructType::GetChildTypes(type)) {
      children.push_back(empty_column(child.second, stream, mr, false));
    }
    return cudf::make_structs_column(
      0,
      std::move(children),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
      stream,
      mr);
  }
  if (type.id() == LogicalTypeId::LIST || type.id() == LogicalTypeId::ARRAY) {
    auto const& child = type.id() == LogicalTypeId::LIST ? ListType::GetChildType(type)
                                                         : ArrayType::GetChildType(type);
    auto offsets      = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, 1, cudf::mask_state::UNALLOCATED, stream, mr);
    CUDF_CUDA_TRY(
      cudaMemsetAsync(offsets->mutable_view().data<int32_t>(), 0, sizeof(int32_t), stream.get()));
    return cudf::make_lists_column(
      0,
      std::move(offsets),
      empty_column(child, stream, mr, false),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
  }
  return cudf::make_empty_column(sirius::require_cudf_type(sirius::from_duckdb(type)));
}
}  // namespace

duckdb::vector<sirius::logical_type> vortex_gpu_scan_types(
  vortex_scan::bind_data const& data, duckdb::vector<duckdb::ColumnIndex> const& column_ids)
{
  auto fields = data.dtype.fields();
  std::vector<std::size_t> ids;
  for (auto const& id : column_ids) {
    if (id.HasChildren()) { throw duckdb::NotImplementedException("Vortex nested projection"); }
    if (!id.IsVirtualColumn()) { ids.push_back(id.GetPrimaryIndex()); }
  }
  // Vortex evaluates bind predicates on the host. Retained DuckDB predicates
  // already put their required columns in column_ids.
  duckdb::vector<sirius::logical_type> types(data.types.size());
  for (auto id : ids) {
    // Check the column in a record-batch root: nullable nested structs are
    // columns, not nullable record-batch roots (the latter already decline at bind).
    auto support =
      ::vortex::cudf::supported(*data.session, ::vortex::dtype::struct_({fields.at(id)}));
    if (!support) {
      throw duckdb::NotImplementedException(
        "Vortex GPU column '%s': %s", data.names.at(id), support.reason);
    }
    auto type = vortex_gpu_type(data.types.at(id));
    if (!type) {
      throw duckdb::NotImplementedException(
        "Vortex GPU column '%s' has no safe Sirius cuDF carrier", data.names.at(id));
    }
    types.at(id) = std::move(*type);
  }
  if (ids.empty()) {
    // COUNT(*) needs a real column. Prefer the narrowest importable fixed-width
    // carrier, falling back to the first variable-width or nested column.
    std::optional<std::size_t> selected;
    std::size_t best_width = std::numeric_limits<std::size_t>::max();
    for (std::size_t id = 0; id < fields.size(); ++id) {
      if (!::vortex::cudf::supported(*data.session, ::vortex::dtype::struct_({fields[id]}))) {
        continue;
      }
      auto type = vortex_gpu_type(data.types[id]);
      if (!type) { continue; }
      auto const width = type->is_fixed_width() ? type->fixed_width_byte_size()
                                                : std::numeric_limits<std::size_t>::max();
      if (selected && width >= best_width) { continue; }
      if (selected) { types[*selected] = sirius::logical_type{}; }
      selected   = id;
      best_width = width;
      types[id]  = std::move(*type);
    }
    if (!selected) { throw duckdb::NotImplementedException("Vortex has no GPU row-count carrier"); }
  }
  return types;
}

void check_vortex_gpu_devices(vortex_scan::device_sessions const& sessions,
                              std::span<int const> device_ids)
{
  if (device_ids.empty()) {
    throw duckdb::NotImplementedException("Vortex GPU scans require a configured GPU space");
  }
  for (auto const id : device_ids) {
    vortex_scan::select_device_session(sessions, cucascade::memory::Tier::GPU, id);
  }
}

namespace {
std::atomic<cudf::size_type> concat_capacity_limit{std::numeric_limits<cudf::size_type>::max()};
std::atomic<bool> concat_capacity_limit_owned{false};

void check_nested_capacity(std::vector<cudf::column_view> const& columns,
                           std::string const& path,
                           uint64_t max)
{
  auto const type = columns.front().type().id();
  if (type == cudf::type_id::STRING) {
    uint64_t rows = 0;
    for (auto const& column : columns) {
      if (static_cast<uint64_t>(column.size()) > max - 1 - rows) {
        throw duckdb::NotImplementedException(
          "Vortex GPU STRING column %s: concatenated offsets (rows + 1) exceed cuDF size_type "
          "capacity; this split requires CPU execution",
          path);
      }
      rows += column.size();
    }
    return;
  }
  if (type != cudf::type_id::LIST && type != cudf::type_id::STRUCT) { return; }
  // cuDF permits childless empty columns. Use a populated schema when another
  // batch has children, and leave an entirely childless empty input alone.
  auto const schema = std::find_if(
    columns.begin(), columns.end(), [](auto const& column) { return column.num_children() != 0; });
  if (schema == columns.end()) { return; }
  if (type == cudf::type_id::LIST) {
    uint64_t rows     = 0;
    uint64_t elements = 0;
    std::vector<cudf::column_view> children;
    for (auto const& column : columns) {
      if (column.size() == 0 && column.num_children() == 0) { continue; }
      // Vortex exports unsliced batches. Count full children without reading
      // device offsets; this also conservatively bounds any future sliced batch.
      auto const child = column.child(cudf::lists_column_view::child_column_index);
      if (static_cast<uint64_t>(column.size()) > max - 1 - rows) {
        throw duckdb::NotImplementedException(
          "Vortex GPU LIST column %s: concatenated offsets (rows + 1) exceed cuDF size_type "
          "capacity; this split requires CPU execution",
          path);
      }
      rows += column.size();
      if (static_cast<uint64_t>(child.size()) > max - elements) {
        throw duckdb::NotImplementedException(
          "Vortex GPU LIST column %s: concatenated child element count exceeds cuDF size_type "
          "capacity; this split requires CPU execution",
          path);
      }
      elements += child.size();
      children.push_back(child);
    }
    check_nested_capacity(children, path + ".elements", max);
  } else {
    for (cudf::size_type field = 0; field < schema->num_children(); ++field) {
      std::vector<cudf::column_view> children;
      for (auto const& column : columns) {
        if (column.size() == 0 && column.num_children() == 0) { continue; }
        children.push_back(column.child(field));
      }
      check_nested_capacity(children, path + ".field[" + std::to_string(field) + "]", max);
    }
  }
}
}  // namespace

testing::scoped_vortex_concat_capacity_limit::scoped_vortex_concat_capacity_limit(
  cudf::size_type limit)
{
  if (limit < 2) { throw duckdb::InvalidInputException("Vortex test capacity must be at least 2"); }
  if (concat_capacity_limit_owned.exchange(true, std::memory_order_acquire)) {
    throw duckdb::InvalidInputException("Vortex test capacity limit already has an active guard");
  }
  _previous_limit = concat_capacity_limit.exchange(limit, std::memory_order_relaxed);
}

testing::scoped_vortex_concat_capacity_limit::~scoped_vortex_concat_capacity_limit()
{
  concat_capacity_limit.store(_previous_limit, std::memory_order_relaxed);
  concat_capacity_limit_owned.store(false, std::memory_order_release);
}

uint64_t vortex_split_end(uint64_t begin,
                          uint64_t limit,
                          uint64_t soft_rows,
                          uint64_t hard_rows,
                          std::span<uint64_t const> boundaries)
{
  auto const remaining = limit - begin;
  // The last boundary in (begin, bound], if any.
  auto last_within = [&](uint64_t bound) -> std::optional<uint64_t> {
    auto fit = std::upper_bound(boundaries.begin(), boundaries.end(), bound);
    if (fit == boundaries.begin() || *std::prev(fit) <= begin) { return std::nullopt; }
    return *std::prev(fit);
  };
  auto end = begin + std::min(soft_rows, remaining);
  if (!boundaries.empty()) {
    // Whole blocks within the budget, else the first block past begin.
    if (auto fit = last_within(end)) {
      end = *fit;
    } else if (auto next = std::upper_bound(boundaries.begin(), boundaries.end(), begin);
               next != boundaries.end()) {
      end = *next;
    }
  }
  if (end - begin > hard_rows) {
    // Above the hard capacity: stop at a block boundary within it, else sub-split the block.
    end = last_within(begin + hard_rows).value_or(begin + hard_rows);
  }
  end = std::min(end, limit);
  // Pack small intervals only up to the start of the first large block.
  auto block_begin = begin;
  for (auto next = std::upper_bound(boundaries.begin(), boundaries.end(), begin);
       next != boundaries.end() && *next <= end;
       ++next) {
    if (*next - block_begin >= kUnpinnedSingleBlockThreshold)
      return block_begin == begin ? *next : block_begin;
    block_begin = *next;
  }
  return end;
}

void check_vortex_concat_capacity(std::span<cudf::table_view const> batches)
{
  if (batches.empty()) { return; }
  auto const max = static_cast<uint64_t>(concat_capacity_limit.load(std::memory_order_relaxed));
  for (cudf::size_type column = 0; column < batches.front().num_columns(); ++column) {
    std::vector<cudf::column_view> columns;
    for (auto const& batch : batches) {
      columns.push_back(batch.column(column));
    }
    check_nested_capacity(columns, std::to_string(column), max);
  }
}

std::size_t vortex_scan_info::estimated_bytes() const noexcept
{
  return sirius::memory::saturating_mul(row_end - row_begin, row_bytes);
}

vortex_gpu_ingestible::vortex_gpu_ingestible(std::unique_ptr<vortex_ingestible_table_info> info)
  : _info(std::move(info)),
    _transfer_options(vortex_scan::configured_transfer_options()),
    _sources(
      std::make_shared<vortex_scan::query_sources>(_info->bind->reader_mode,
                                                   _info->bind->path,
                                                   _info->bind->retained_source,
                                                   _info->bind->reader_options.assembly_limits,
                                                   _info->bind->remote_source,
                                                   _info->bind->metadata,
                                                   _info->bind->remote_read_concurrency_limit))
{
  if (_info->bind->reader_options.batch_diagnostics) {
    try {
      _batch_observations =
        std::make_shared<vortex_scan::batch_observations>(_info->bind->path,
                                                          _info->bind->source_generation(),
                                                          _info->bind->reader_mode,
                                                          _info->bind->reader_options);
    } catch (...) {
      // Missing diagnostics are ineligible evidence; they must not fail a query.
    }
  }
  // Recheck admission for callers that construct an ingestible without the planner.
  _info->returned_types = vortex_gpu_scan_types(*_info->bind, _info->column_ids);
  _plan                 = build_scan_plan(_info->column_ids,
                          _info->projection_ids,
                          _info->bind->names,
                          _info->returned_types,
                          _info->output_arity,
                                          {});
  if (_plan.data_columns.empty()) {
    for (std::size_t id = 0; id < _info->returned_types.size(); ++id) {
      if (_info->returned_types[id].id() != sirius::type_id::SQLNULL) {
        add_column(_plan, *_info->bind, id, scan_column_layout::data_role::ROW_COUNT_CARRIER);
        break;
      }
    }
  }
  // Never send an empty projection: Vortex interprets it as all columns.
  if (_plan.data_columns.empty()) {
    throw duckdb::NotImplementedException("Vortex has no GPU row-count carrier");
  }
  auto conjunction =
    duckdb::make_uniq<duckdb::BoundConjunctionExpression>(duckdb::ExpressionType::CONJUNCTION_AND);
  if (_info->table_filters) {
    for (auto const& entry : *_info->table_filters) {
      auto const column = entry.GetIndex().GetIndex();
      auto id           = _info->column_ids.at(column).GetPrimaryIndex();
      if (_info->bind->types.at(id).IsNested()) {
        throw duckdb::NotImplementedException("Vortex GPU predicate on nested column '%s'",
                                              _info->bind->names.at(id));
      }
    }
    // Filter-only columns can be absent from projection_ids. Publish their appended
    // positions on the plan too, so the original and substituted filters share one map.
    _plan.batch_position_by_column_id.assign(_info->column_ids.size(), std::nullopt);
    for (std::size_t i = 0; i < _info->column_ids.size(); ++i) {
      auto const& id = _info->column_ids[i];
      if (!id.IsVirtualColumn()) {
        _plan.batch_position_by_column_id[i] = add_column(
          _plan, *_info->bind, id.GetPrimaryIndex(), scan_column_layout::data_role::FILTER_ONLY);
      }
    }
    auto filter = sirius::op::convert_table_filters_to_expression(*_info->table_filters,
                                                                  _info->column_ids,
                                                                  _info->returned_types,
                                                                  _plan.batch_position_by_column_id,
                                                                  {},
                                                                  {});
    if (filter) { conjunction->GetChildrenMutable().push_back(std::move(filter)); }
  }
  if (_info->table_filters && !conjunction->GetChildrenMutable().empty()) {
    std::unordered_set<std::size_t> filter_only;
    for (auto const position : _plan.filter_only_batch_positions()) {
      auto const id    = _plan.data_columns.at(position).primary_idx;
      auto const& type = _info->bind->types.at(id);
      if (type.id() == duckdb::LogicalTypeId::VARCHAR &&
          duckdb::StringType::GetCollation(type).empty())
        filter_only.insert(id);
    }
    _filter_analysis = sirius::op::analyze_scan_filters(
      *_info->table_filters, _info->column_ids, _info->returned_types, {}, filter_only);
    for (auto const position : _plan.filter_only_batch_positions())
      if (_filter_analysis.equality_sets.count(_plan.data_columns.at(position).primary_idx))
        _answerable_positions.insert(position);
    _residual = residual_filter(decompose_table_filters(*_info->table_filters,
                                                        _info->column_ids,
                                                        _info->returned_types,
                                                        _plan.batch_position_by_column_id,
                                                        {},
                                                        {}),
                                _answerable_positions);
  }
  // Vortex host predicates cannot read device buffers. Sirius evaluates these filters on the GPU.
  bool const device_reads = vortex_scan::device_reads(_info->bind->reader_mode);
  std::vector<::vortex::Expression> pushed;
  if (!device_reads) {
    for (auto const& predicate : _info->bind->filters) {
      pushed.push_back(vortex_scan::make_filter(predicate, *_info->bind));
    }
  }
  if (!pushed.empty()) { _pushed_filter = ::vortex::expr::and_all(pushed); }
  if (!conjunction->GetChildrenMutable().empty()) {
    _filter = sirius::ast::from_duckdb(*conjunction);
    if (!_filter) {
      throw duckdb::NotImplementedException("Vortex GPU table-filter predicate is unsupported");
    }
  }
  auto const fields = _info->bind->dtype.fields();
  for (auto& column : _plan.data_columns) {
    // DuckDB deduplicates SQL names (X/x, or an empty name). The reader must
    // select the original file name; positions still map to the SQL schema.
    column.name      = fields.at(column.primary_idx).name;
    auto const& type = _info->returned_types.at(column.primary_idx);
    // Variable-width/nested sizes are estimates, except ARRAYs with fixed-width
    // children. Include the validity mask in the per-row budget.
    auto width = type.is_fixed_width() ? type.fixed_width_byte_size() : std::size_t{32};
    if (type.id() == sirius::type_id::ARRAY) {
      _max_array_size = std::max<std::size_t>(_max_array_size, type.array_size());
      if (type.array_child().is_fixed_width()) {
        width = sirius::memory::saturating_add(
          sirius::memory::saturating_mul(type.array_size(),
                                         type.array_child().fixed_width_byte_size()),
          sizeof(cudf::size_type));
      }
    }
    _row_bytes =
      sirius::memory::saturating_add(_row_bytes, sirius::memory::saturating_add(width, 1));
  }
  _row_bytes = std::max<std::size_t>(1, _row_bytes);
  if (device_reads || _info->pin_layout_batches ||
      _info->bind->row_count >= kUnpinnedSingleBlockThreshold) {
    // Boundaries common to every projected column: no split cuts a projected column's block
    // below the hard capacity, and an unprojected column's chunking is ignored.
    std::vector<std::string> names;
    for (auto const& column : _plan.data_columns) {
      names.push_back(column.name);
    }
    _layout_splits = _info->bind->source.layout_splits(names);
  }
  {
    // Gathering only works when the materialized table starts with the output columns in order.
    std::size_t gathered = 0;
    bool leading         = !_plan.has_user_virtual_columns() && !_plan.has_partitions();
    for (auto const& entry : _plan.output_layout) {
      if (entry.source != scan_plan::output_entry::DATA) continue;
      if (entry.idx != gathered++) leading = false;
    }
    _project_during_filter = leading && gathered > 0;
  }
  auto remote      = bool(_info->bind->remote_source);
  auto selected    = remote || _info->local_lookahead;
  auto hint_limits = vortex_scan::configured_lookahead_limits(remote);
  vortex_scan::lookahead_fields hint_fields{"disabled"};
  if (selected && (remote || _info->bind->reader_mode == vortex_scan::io_mode::uring_cached)) {
    hint_fields = vortex_scan::select_lookahead_fields(
      _plan.data_columns,
      remote ? std::span<vortex_scan::predicate const>{}
             : std::span<vortex_scan::predicate const>{_info->bind->filters},
      [&](size_t id) -> std::string_view { return fields.at(id).name; },
      hint_limits);
  }
  _lookahead = std::make_shared<vortex_scan::split_lookahead>(selected,
                                                              _info->bind->reader_mode,
                                                              _info->bind->source,
                                                              _info->bind->retained_source,
                                                              _sources,
                                                              std::move(hint_fields),
                                                              hint_limits,
                                                              _info->bind->remote_source);
}

std::unique_ptr<batch_coalescer> vortex_gpu_ingestible::create_batch_coalescer() const
{
  return std::make_unique<vortex_batch_coalescer>(_info->bind->path,
                                                  _info->bind->source_generation(),
                                                  _info->contract_id,
                                                  _row_bytes,
                                                  _info->approximate_batch_size
                                                    ? _info->approximate_batch_size
                                                    : sirius::config::DEFAULT_SCAN_TASK_BATCH_SIZE,
                                                  _max_array_size,
                                                  _lookahead,
                                                  _layout_splits,
                                                  _info->pin_layout_batches);
}

void vortex_gpu_ingestible::preflight_for_query()
{
  if (!_info->context) { throw duckdb::InternalException("Vortex scan requires a client context"); }
  vortex_scan::require_bound_file_access(*_info->context, *_info->bind);
  _info->bind->validate_source();
}

gpu_ingestible::metadata_scan_task_t vortex_gpu_ingestible::next_split_provider(
  io::ioctx_resolver resolve)
{
  // Recheck authorization before readahead can issue any reads.
  preflight_for_query();
  if (_claimed.exchange(true)) { return nullptr; }
  if (_info->bind->remote_source || vortex_scan::bridges_io(_info->bind->reader_mode)) {
    _sources->prepare(resolve(_info->bind->path));
  }
  return [this](scan_manager::preparation_stop_token stop) {
    if (stop.stop_requested()) {
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    }
    // Direct/deferred providers can be invoked after configuration changes.
    // Recheck before publishing metadata to the coalescer and readahead worker.
    preflight_for_query();
    auto split =
      std::make_unique<vortex_scan_info>(_info->bind->path, 0, _info->bind->row_count, _row_bytes);
    split->source_generation = _info->bind->source_generation();
    split->set_contract_payload(_info->contract_id, {}, {});
    return split;
  };
}

filtered_table vortex_gpu_ingestible::materialize_metadata_to_table(
  scan_info const& info,
  cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool,
  std::shared_ptr<const sirius::expression_query_caches>,
  expression_query_policy,
  scan_execution_context)
{
  return materialize_metadata_impl(info, mem_space, stream, true);
}

vortex_scan::pooled_device_session vortex_gpu_ingestible::get_pooled_session(
  cucascade::memory::memory_space const& mem_space)
{
  auto const device_id = mem_space.get_device_id();
  std::lock_guard lock(_pooled_sessions_mutex);
  if (auto it = _pooled_sessions.find(device_id); it != _pooled_sessions.end()) {
    return it->second;
  }
  auto base_session =
    vortex_scan::select_device_session(*_info->sessions, mem_space.get_tier(), device_id);
  auto pooled = vortex_scan::make_pooled_device_session(base_session, mem_space);
  _pooled_sessions.emplace(device_id, pooled);
  return pooled;
}

filtered_table vortex_gpu_ingestible::materialize_metadata_impl(
  scan_info const& info,
  cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool assemble_pin_layout)
try {
  vortex_scan::testing::before_file_scan();
  // Prepared statements recheck the same access helper as the CPU scan, before
  // any Vortex IO. The task executor has made mem_space's device current.
  preflight_for_query();
  if (!_info->sessions) {
    throw duckdb::NotImplementedException("Vortex CUDA sessions are unavailable");
  }
  auto pooled       = get_pooled_session(mem_space);
  auto session      = pooled.session;
  auto const& split = dynamic_cast<vortex_scan_info const&>(info);
  rmm::device_async_resource_ref mr(mem_space.get_default_allocator());
  if (_info->pin_layout_batches && assemble_pin_layout && split.row_end > split.row_begin) {
    auto const budget =
      std::min(_info->approximate_batch_size ? _info->approximate_batch_size
                                             : sirius::config::DEFAULT_SCAN_TASK_BATCH_SIZE,
               mem_space.get_available_memory(stream));
    // As in scan-task admission, leave room for decode scratch and imported/output copies.
    // This allowance excludes retained sub-tables and the final concatenation destination.
    auto const working_row_bytes = sirius::memory::saturating_mul(_row_bytes, 8);
    if (budget < working_row_bytes)
      throw duckdb::InvalidInputException(
        "Vortex decoded pin budget cannot admit one row (budget=%llu working_row_bytes=%llu)",
        budget,
        working_row_bytes);
    auto const rows = budget / working_row_bytes;
    std::vector<std::unique_ptr<cudf::table>> tables;
    for (auto begin = split.row_begin; begin < split.row_end;) {
      auto const end = begin + std::min<uint64_t>(rows, split.row_end - begin);
      vortex_scan_info part{split.file, begin, end, _row_bytes};
      vortex_scan::testing::observe_decoded_pin_subsplit(begin, end);
      auto decoded = materialize_metadata_impl(part, mem_space, stream, false);
      auto table   = decoded.table.release(stream, mr);
      if (static_cast<uint64_t>(table->num_rows()) != end - begin)
        throw duckdb::InvalidInputException("Vortex decoded pin sub-split lost rows");
      tables.push_back(std::move(table));
      begin = end;
    }
    if (tables.size() == 1)
      return {owning_table_view{std::move(tables.front())}, filter_state::UNFILTERED};
    std::vector<cudf::table_view> views;
    for (auto const& table : tables)
      views.push_back(table->view());
    check_vortex_concat_capacity(views);
    auto table = cudf::concatenate(views, stream, mr);
    return {owning_table_view{std::move(table)}, filter_state::UNFILTERED};
  }
  using observations = vortex_scan::batch_observations;
  observations::attempt observation(_batch_observations,
                                    split.row_begin,
                                    split.row_end,
                                    mem_space.get_device_id(),
                                    observations::phase::normal);
  ::vortex::cudf::PartitionSpec spec{split.file,
                                     ::vortex::cudf::SplitRows{split.row_begin, split.row_end},
                                     _plan.data_column_names(),
                                     _pushed_filter};
  spec.output_batching_policy = _info->bind->reader_options.output_batching_policy;
  auto batches                = [&] {
    try {
      if (_info->bind->reader_mode == vortex_scan::io_mode::native_per_split) {
        return ::vortex::cudf::scan_partition(*session, spec, stream, mr, _transfer_options);
      }
      auto source = _sources->source(*session, mem_space.get_device_id());
      ::vortex::cudf::SourcePartitionSpec shared_spec{
        ::vortex::cudf::SplitRows{split.row_begin, split.row_end},
        _plan.data_column_names(),
        _pushed_filter,
        std::nullopt};
      shared_spec.output_batching_policy = _info->bind->reader_options.output_batching_policy;
      return ::vortex::cudf::scan_source_partition(
        source, shared_spec, stream, mr, _transfer_options);
    } catch (::vortex::VortexException const& error) {
      if (pooled.rethrow_pool_error) pooled.rethrow_pool_error(error.what());
      throw;
    }
  }();
  std::unique_ptr<cudf::table> table;
  if (batches.empty()) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto const& column : _plan.data_columns) {
      columns.push_back(empty_column(_info->bind->types.at(column.primary_idx), stream, mr));
    }
    table = std::make_unique<cudf::table>(std::move(columns));
  } else {
    std::vector<cudf::table_view> views;
    for (auto const& batch : batches) {
      batch.wait_for_import(stream);
      views.push_back(batch.view());
    }
    // One split produces one table; data-dependent LIST children cannot be
    // bounded by the plan-time row sizer. Decline before cuDF concatenation.
    check_vortex_concat_capacity(views);
    if (batches.size() == 1 && _filter) {
      // The residual filter creates the task-owned output. Keep the import alive
      // until its reader event is recorded instead of copying every input row.
      auto view = batches.front().view();
      observation.finish(batches, observations::assembly::borrow);
      return {owning_table_view{std::move(batches.front()), view}, filter_state::UNFILTERED};
    }
    // Copy into the task's allocator before handing buffers to cuCascade.
    // Batch destruction waits for these reader events before releasing Arrow.
    table = batches.size() == 1 ? batches.front().to_table(stream, mr)
                                : cudf::concatenate(views, stream, mr);
    for (auto const& batch : batches) {
      batch.record_reader_event(stream);
    }
  }
  observation.finish(batches,
                     batches.empty()       ? observations::assembly::empty
                     : batches.size() == 1 ? observations::assembly::copy
                                           : observations::assembly::concat);
  return {owning_table_view{std::move(table)}, filter_state::UNFILTERED};
} catch (::vortex::VortexException const& error) {
  throw duckdb::IOException("Cannot scan Vortex on GPU: %s", error.what());
}

std::function<void()> vortex_gpu_ingestible::query_io_cleanup() const
{
  return [close     = _sources->cleanup(),
          lookahead = _lookahead,
          batches   = _batch_observations,
          filters   = _filter_counters,
          file      = _info->bind->path] {
    close();
    lookahead->log_observations();
    if (batches) batches->emit();
    if (filters->emitted.exchange(true, std::memory_order_relaxed)) return;
    try {
      SIRIUS_LOG_DEBUG(
        "[vortex_pin] scan filters: file='{}' decode_row_filtered_batches={} "
        "sirius_refiltered_batches={}",
        file,
        filters->decode_row_filtered.load(std::memory_order_relaxed),
        filters->sirius_refiltered.load(std::memory_order_relaxed));
    } catch (...) {
      // Diagnostics are best effort during query teardown.
    }
  };
}

bool vortex_ingestible_table_info::synthesizes_row_count() const
{
  return std::ranges::all_of(column_ids, [](auto const& id) { return id.IsEmptyColumn(); }) &&
         (!table_filters ||
          (!table_filters->HasFilters() && !table_filters->HasMultiColumnFilters()));
}

std::unique_ptr<cudf::table> vortex_gpu_ingestible::post_filter_and_project(
  filtered_table&& input,
  cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const sirius::expression_query_caches> expression_caches,
  std::unique_ptr<cudf::column>* survivors,
  std::span<std::size_t const> elided,
  expression_query_policy policy)
{
  rmm::device_async_resource_ref mr(mem_space.get_default_allocator());
  if (_info->synthesizes_row_count()) {
    // A decoded subset pin may use any physical column as its row-count carrier. Normalize
    // it to the virtual COUNT(*) schema here, on the task's device/allocator, without Vortex.
    auto const view = input.table.view();
    if (view.num_columns() == 1 && view.column(0).type().id() == cudf::type_id::BOOL8)
      return input.table.release(stream, mr);
    vortex_scan::testing::before_count_carrier_allocation();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                                view.num_rows(),
                                                cudf::mask_state::UNALLOCATED,
                                                stream,
                                                mr));
    return std::make_unique<cudf::table>(std::move(columns));
  }
  std::optional<scan_plan> reduced_plan;
  if (!input.omitted_filter_columns.empty()) {
    if (input.state != filter_state::ROW_FILTERED || !input.predicate_columns.empty() ||
        !_answerable_positions.empty() || _plan.has_partitions() ||
        _plan.has_user_virtual_columns())
      throw duckdb::IOException("Vortex omitted filter fields require a fully filtered batch");
    auto const pure     = _plan.filter_only_batch_positions();
    auto const& omitted = input.omitted_filter_columns;
    if (!std::is_sorted(omitted.begin(), omitted.end()) ||
        std::adjacent_find(omitted.begin(), omitted.end()) != omitted.end() ||
        std::any_of(omitted.begin(), omitted.end(), [&](auto i) { return !pure.count(i); }) ||
        input.table.view().num_columns() + omitted.size() != _plan.data_columns.size())
      throw duckdb::IOException("Vortex omitted filter field positions do not match the scan");
    reduced_plan = _plan;
    for (auto& entry : reduced_plan->output_layout) {
      if (std::binary_search(omitted.begin(), omitted.end(), entry.idx))
        throw duckdb::IOException("Vortex omitted a scan output field");
      entry.idx -= std::lower_bound(omitted.begin(), omitted.end(), entry.idx) - omitted.begin();
    }
  }
  auto residual =
    input.predicate_columns.empty() ? nullptr : _residual.against(input.predicate_columns);
  for (auto const position : input.predicate_columns) {
    if (!_answerable_positions.count(position) ||
        position >= static_cast<std::size_t>(input.table.view().num_columns()) ||
        input.table.view().column(position).type().id() != cudf::type_id::BOOL8)
      throw duckdb::IOException("Vortex predicate substitution slot/type mismatch");
  }
  if (!input.predicate_columns.empty() && !residual)
    throw duckdb::IOException("Vortex predicate substitution has no residual filter");
  for (auto const position : _answerable_positions) {
    auto const answered =
      std::find(input.predicate_columns.begin(), input.predicate_columns.end(), position) !=
      input.predicate_columns.end();
    auto const expected = answered ? cudf::type_id::BOOL8 : cudf::type_id::STRING;
    if (position >= static_cast<std::size_t>(input.table.view().num_columns()) ||
        input.table.view().column(position).type().id() != expected)
      throw duckdb::IOException("Vortex equality answer is missing its matching predicate stamp");
  }
  auto const* filter      = residual ? residual.get() : _filter.get();
  bool const row_filtered = input.state == filter_state::ROW_FILTERED;
  bool const evaluate     = filter && (!row_filtered || !input.predicate_columns.empty());
  if (evaluate) {
    sirius::expression_evaluator evaluator(sirius::filter_set_predicate{filter},
                                           mr,
                                           stream,
                                           policy,
                                           sirius::expression_evaluator::default_min_ast_size,
                                           like_swar_fastpath,
                                           std::move(expression_caches));
    auto view = input.table.view();
    std::unique_ptr<cudf::table> filtered;
    if (survivors && view.num_columns() > 0) {
      auto positions = output_data_positions(_plan);
      if (!_project_during_filter) {
        positions.resize(view.num_columns());
        std::iota(positions.begin(), positions.end(), cudf::size_type{0});
      }
      filtered = evaluator.select_with_survivors(view, positions, *survivors);
    } else {
      filtered = _project_during_filter ? evaluator.select(view, output_data_positions(_plan))
                                        : evaluator.select(view);
    }
    input.table.record_reader_event(stream);
    input.table = owning_table_view{std::move(filtered)};
  }
  // Omitted positions describe this batch only; declined batches keep the original plan.
  auto output = assemble_scan_output(
    reduced_plan ? *reduced_plan : _plan, std::move(input.table), {}, stream, mr);
  if (!elided.empty() && elided.size() < static_cast<std::size_t>(output.view().num_columns())) {
    std::vector<std::size_t> kept;
    for (std::size_t pos = 0; pos < static_cast<std::size_t>(output.view().num_columns()); ++pos) {
      if (std::ranges::find(elided, pos) == elided.end()) kept.push_back(pos);
    }
    output.select_columns(kept);
  }
  // Always explicit: owning_table_view's default is the legacy default stream.
  auto result = output.release(stream, mr);
  _filter_counters->decode_row_filtered.fetch_add(row_filtered, std::memory_order_relaxed);
  _filter_counters->sirius_refiltered.fetch_add(evaluate, std::memory_order_relaxed);
  vortex_scan::testing::observe_scan_filter(
    row_filtered, evaluate, !input.predicate_columns.empty());
  return result;
}

std::vector<std::size_t> vortex_gpu_ingestible::filter_only_column_ids() const
{
  if (!_filter_analysis.ranges_cover_whole_filter || !_answerable_positions.empty() ||
      _plan.output_layout.empty() || _plan.has_partitions() || _plan.has_user_virtual_columns())
    return {};
  std::vector<std::size_t> result;
  for (auto const position : _plan.filter_only_batch_positions()) {
    auto const id = _plan.data_columns.at(position).primary_idx;
    if (_filter_analysis.ranges.count(id) && !_filter_analysis.equality_sets.count(id))
      result.push_back(id);
  }
  return result;
}

bool vortex_gpu_ingestible::can_serve_cached_view() const noexcept
{
  auto const& options = vortex_scan::default_pin_integration_options();
  // A table filter travels as the view's residual. bind->filters are Vortex prefilters only: their
  // exact evaluation stays in the table filters or in a filter above the scan.
  bool const filter_ok = options.cached_view_filtered ? !(_filter && _residual.empty())
                                                      : !_filter && _info->bind->filters.empty();
  return options.cached_view && filter_ok && !_plan.has_partitions() &&
         !_plan.has_user_virtual_columns() && !_plan.output_layout.empty() &&
         std::ranges::all_of(
           _plan.output_layout,
           [](auto const& entry) { return entry.source == scan_plan::output_entry::DATA; }) &&
         std::ranges::all_of(_info->column_ids, [](auto const& id) {
           return id.HasPrimaryIndex() && !id.IsEmptyColumn() && !id.IsVirtualColumn();
         });
}

std::optional<cached_view_layout> vortex_gpu_ingestible::view_layout(
  filtered_table const& input, std::span<std::size_t const> elided) const
{
  if (!can_serve_cached_view() || !elided.empty() || input.state != filter_state::UNFILTERED ||
      !input.predicate_columns.empty() || !input.omitted_filter_columns.empty() ||
      input.table.n_columns() != _plan.data_columns.size()) {
    return std::nullopt;
  }
  cached_view_layout layout;
  layout.output_columns    = output_data_positions(_plan);
  layout.projected_columns = layout.output_columns;
  // An unfiltered resident batch still owes the whole table filter, in batch positions.
  if (_filter) { layout.residual = _residual.against({}); }
  return layout;
}

bool vortex_gpu_ingestible::output_assembly_is_leading_identity() const noexcept
{
  // A decode-filtered table can use execute's transactional carrier conversion
  // only when bypassing post_filter_and_project preserves the complete output layout.
  return !_plan.output_layout.empty() && !needs_output_assembly(_plan) &&
         !_plan.has_user_virtual_columns();
}

bool vortex_gpu_ingestible::output_is_leading_prefix() const noexcept
{
  if (!vortex_scan::default_pin_integration_options().decode_prefix_bindings) {
    return output_assembly_is_leading_identity();
  }
  return !_plan.output_layout.empty() && scan::output_is_leading_prefix(_plan) &&
         !_plan.has_partitions() && !_plan.has_user_virtual_columns();
}

std::vector<std::size_t> vortex_gpu_ingestible::materialized_column_order() const
{
  std::vector<std::size_t> result;
  for (auto const& column : _plan.data_columns) {
    result.push_back(column.primary_idx);
  }
  return result;
}

std::shared_ptr<vortex_gpu_ingestible> make_ingestible(
  std::unique_ptr<vortex_ingestible_table_info> info)
{
  return std::make_shared<vortex_gpu_ingestible>(std::move(info));
}
}  // namespace sirius::op::scan
