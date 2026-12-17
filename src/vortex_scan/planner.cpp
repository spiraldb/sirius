/*
 * Copyright 2025, Sirius Contributors.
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

#include "vortex_scan/planner.hpp"

#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "vortex_scan/footer_bounds.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <cudf/types.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

namespace sirius::vortex_scan {

bind_data const* validated_bind(duckdb::ClientContext& context, duckdb::LogicalGet const& get)
{
  if (get.function.GetName() != "sirius_read_vortex") return nullptr;
  auto const* source = planner::lookup_connector(get, context);
  if (!source || source->kind != op::scan::source_kind::vortex) return nullptr;
  auto const& bind = get.bind_data->Cast<bind_data>();
  bind.validate_source();
  return &bind;
}

std::optional<double> integer_value_span(bind_data const& bind, std::size_t column)
{
  auto const range = footer_bounds(bind, column);
  if (!range || range->domain == numeric_range_domain::DECIMAL || range->maximum < range->minimum)
    return {};
  return static_cast<double>(range->maximum - range->minimum + 1);
}

namespace {
bool collect_string_membership(duckdb::Expression const& expression,
                               std::optional<duckdb::idx_t>& position,
                               duckdb::vector<duckdb::Value>& values)
{
  using namespace duckdb;
  auto append = [&](Expression const& column, Expression const& constant) {
    if (column.GetExpressionClass() != ExpressionClass::BOUND_REF ||
        constant.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT)
      return false;
    auto const& ref   = column.Cast<BoundReferenceExpression>();
    auto const& value = constant.Cast<BoundConstantExpression>().GetValue();
    if (ref.GetReturnType().id() != LogicalTypeId::VARCHAR ||
        !StringType::GetCollation(ref.GetReturnType()).empty() || value.IsNull() ||
        value.type() != ref.GetReturnType() || (position && *position != ref.Index()))
      return false;
    position = ref.Index();
    values.push_back(value);
    return true;
  };
  if (expression.GetExpressionType() == ExpressionType::COMPARE_EQUAL) {
    auto const& equal = expression.Cast<BoundFunctionExpression>();
    return append(BoundComparisonExpression::Left(equal),
                  BoundComparisonExpression::Right(equal)) ||
           append(BoundComparisonExpression::Right(equal), BoundComparisonExpression::Left(equal));
  }
  if (expression.GetExpressionType() == ExpressionType::CONJUNCTION_OR) {
    auto const& disjunction = expression.Cast<BoundConjunctionExpression>();
    return !disjunction.GetChildren().empty() &&
           std::all_of(disjunction.GetChildren().begin(),
                       disjunction.GetChildren().end(),
                       [&](auto const& child) {
                         return collect_string_membership(*child, position, values);
                       });
  }
  if (expression.GetExpressionType() != ExpressionType::COMPARE_IN) return false;
  auto const& in = expression.Cast<BoundOperatorExpression>();
  for (std::size_t i = 1; i < in.GetChildren().size(); ++i)
    if (!append(*in.GetChildren()[0], *in.GetChildren()[i])) return false;
  return in.GetChildren().size() > 1;
}

}  // namespace

// DuckDB retains string IN above the scan and pushes only an OPTIONAL_FILTER.
// Its later IN rewriter usually changes short lists to ORs of equalities.
// Move an exact, filter-only IN into the Vortex scan so encoded pins can answer
// it off dictionary keys. Other predicates and the filter's output order stay intact.
void fold_vortex_string_in(duckdb::ClientContext& context,
                           duckdb::LogicalFilter& filter,
                           sirius::op::sirius_physical_operator& child)
{
  using namespace duckdb;
  if (child.type != sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN ||
      !filter.HasProjectionMap())
    return;
  auto& scan = child.Cast<sirius::op::sirius_physical_table_scan>();
  if (scan.function.GetName() != "sirius_read_vortex") return;
  auto const* source = planner::lookup_connector(scan.function, scan.bind_data.get(), context);
  if (!source || source->kind != sirius::op::scan::source_kind::vortex) return;

  vector<unique_ptr<Expression>> conjuncts;
  std::function<void(unique_ptr<Expression>)> split = [&](unique_ptr<Expression> expr) {
    if (expr->GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
      for (auto& part : expr->Cast<BoundConjunctionExpression>().GetChildrenMutable())
        split(std::move(part));
    } else {
      conjuncts.push_back(std::move(expr));
    }
  };
  for (auto& expr : filter.expressions)
    split(std::move(expr));

  auto projection = scan.projection_ids;
  if (projection.empty()) {
    projection.resize(scan.column_ids.size());
    std::iota(projection.begin(), projection.end(), 0);
  }
  auto const arity = scan.types.size();
  if (projection.size() < arity)
    throw InternalException("Vortex scan projection is shorter than its output schema");
  std::vector<std::size_t> uses(arity);
  for (auto const& expr : conjuncts)
    ExpressionIterator::VisitExpression<BoundReferenceExpression>(
      *expr, [&](auto const& ref) { ++uses.at(ref.Index()); });
  for (auto const position : filter.projection_map)
    ++uses.at(position);

  std::vector<bool> removed(arity);
  filter.expressions.clear();
  for (auto& expr : conjuncts) {
    std::optional<idx_t> position;
    vector<Value> values;
    auto const membership  = collect_string_membership(*expr, position, values);
    std::size_t references = 0;
    ExpressionIterator::VisitExpression<BoundReferenceExpression>(
      *expr, [&](auto const&) { ++references; });
    if (!membership || !position || uses.at(*position) != references) position.reset();
    if (position) {
      auto const column = projection.at(*position);
      auto const& id    = scan.column_ids.at(column);
      // Do not combine the answer with another restricting predicate on this
      // column, or change a duplicate output's type behind its consumer.
      bool const duplicate =
        std::count_if(projection.begin(), projection.begin() + arity, [&](auto p) {
          return scan.column_ids.at(p) == id;
        }) != 1;
      auto key = ProjectionIndex(column);
      bool const restricting =
        scan.table_filters && scan.table_filters->HasFilter(key) &&
        !ExpressionFilter::IsOptionalFilter(scan.table_filters->GetFilterByColumnIndex(key));
      if (id.IsVirtualColumn() || id.HasChildren() || duplicate || restricting) {
        position.reset();
      } else {
        if (!scan.table_filters) scan.table_filters = make_uniq<TableFilterSet>();
        auto pushed = expr->Copy();
        ExpressionIterator::VisitExpressionMutable<BoundReferenceExpression>(
          pushed, [](auto& ref, auto&) { ref.IndexMutable() = 0; });
        scan.table_filters->SetFilterByColumnIndex(key,
                                                   make_uniq<ExpressionFilter>(std::move(pushed)));
        removed[*position] = true;
      }
    }
    if (!position) filter.expressions.push_back(std::move(expr));
  }
  if (std::none_of(removed.begin(), removed.end(), [](bool value) { return value; })) return;

  std::vector<std::size_t> remap(arity);
  vector<std::size_t> selected;
  vector<sirius::logical_type> types;
  vector<duckdb::LogicalType> duckdb_types;
  std::vector<cudf::data_type> physical;
  for (std::size_t i = 0; i < arity; ++i) {
    if (removed[i]) continue;
    remap[i] = selected.size();
    selected.push_back(projection.at(i));
    types.push_back(scan.types[i]);
    if (!scan.duckdb_types.empty()) duckdb_types.push_back(scan.duckdb_types.at(i));
    if (scan.has_physical_overrides()) physical.push_back(scan.get_physical_types().at(i));
  }
  scan.projected_output_count = selected.size();
  for (auto const column : projection)
    if (std::find(selected.begin(), selected.end(), column) == selected.end())
      selected.push_back(column);
  scan.projection_ids = std::move(selected);
  scan.types          = std::move(types);
  scan.duckdb_types   = std::move(duckdb_types);
  scan.set_physical_types(std::move(physical));
  for (auto& expr : filter.expressions)
    ExpressionIterator::VisitExpressionMutable<BoundReferenceExpression>(
      expr, [&](auto& ref, auto&) { ref.IndexMutable() = remap.at(ref.Index()); });
  for (auto& position : filter.projection_map)
    position = duckdb::ProjectionIndex(remap.at(position));
}

}  // namespace sirius::vortex_scan
