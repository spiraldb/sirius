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

#include "compression/compressed_scan.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp>
#include <duckdb/catalog/catalog_entry/schema_catalog_entry.hpp>
#include <duckdb/catalog/catalog_transaction.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/common/serializer/deserializer.hpp>
#include <duckdb/common/serializer/serializer.hpp>
#include <duckdb/common/types/date.hpp>
#include <duckdb/common/types/timestamp.hpp>
#include <duckdb/function/scalar/string_common.hpp>
#include <duckdb/function/scalar/string_functions.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/filter/conjunction_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/table_filter.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace sirius::vortex_scan {
std::optional<::vortex::cudf::FusedFilterOptions> make_fused_filter_request(
  pushdown_request const& request, std::vector<std::string> const& names)
{
  if (request.row_selection_disabled) return std::nullopt;
  ::vortex::cudf::FusedFilterOptions result;
  result.whole_filter               = request.ranges_cover_whole_filter;
  result.max_selectivity            = request.fused_scan.max_selectivity;
  result.full_route_max_selectivity = request.fused_scan.full_route_max_selectivity;
  for (std::size_t i = 0; i < request.columns.size(); ++i) {
    if (!request.columns[i].range) continue;
    if (i >= names.size())
      throw duckdb::InvalidInputException("Vortex range slot exceeds projection");
    auto const range = *request.columns[i].range;
    result.ranges.push_back({names[i], range.lo, range.hi});
  }
  if (result.ranges.size() > 8) return std::nullopt;
  return result;
}

namespace {
using namespace duckdb;

using string_callback = void (*)(DataChunk&, ExpressionState&, Vector&);

template <class Function>
std::optional<string_callback> plain_callback(Function const& function)
{
  auto callback = function.GetFunctionCallback();
  auto target   = callback.template target<string_callback>();
  return target && *target ? std::optional<string_callback>(*target) : std::nullopt;
}

bool ordinary_varchar(LogicalType const& type)
{
  return type.id() == LogicalTypeId::VARCHAR && StringType::GetCollation(type).empty();
}

template <class Function>
bool same_behavior(Function const& function, ScalarFunction const& expected)
{
  return function.GetNullHandling() == expected.GetNullHandling() &&
         function.GetStability() == expected.GetStability() &&
         function.GetErrorMode() == expected.GetErrorMode() &&
         function.GetCollationHandling() == expected.GetCollationHandling() &&
         function.GetBindExpressionCallback() == expected.GetBindExpressionCallback() &&
         function.GetInitStateCallback() == expected.GetInitStateCallback() &&
         function.GetModifiedDatabasesCallback() == expected.GetModifiedDatabasesCallback() &&
         function.GetSerializeCallback() == expected.GetSerializeCallback() &&
         function.GetDeserializeCallback() == expected.GetDeserializeCallback() &&
         !function.HasExtraFunctionInfo();
}

bool function_metadata_matches(ScalarFunction const& function, ScalarFunction const& expected)
{
  return function == expected && function.GetSignature() == expected.GetSignature() &&
         same_behavior(function, expected);
}

bool pristine_entry(CatalogEntry& entry,
                    Catalog& catalog,
                    SchemaCatalogEntry& schema,
                    transaction_t initial)
{
  if (entry.type != CatalogType::SCALAR_FUNCTION_ENTRY || !entry.internal || entry.deleted ||
      &entry.ParentCatalog() != &catalog || &entry.ParentSchema() != &schema ||
      entry.timestamp.load() != initial || entry.HasParent() || !entry.HasChild())
    return false;
  auto const& child = entry.Child();
  return child.type == CatalogType::INVALID && child.deleted && child.timestamp.load() == 0 &&
         !child.HasChild();
}

void validate_string_shape(predicate const& filter)
{
  auto kind = filter.string_function;
  if (kind == string_predicate::none) {
    if (filter.type == ExpressionType::FUNCTION) {
      throw InvalidInputException("Vortex function predicate lacks a string function tag");
    }
    return;
  }
  if (kind != string_predicate::prefix && kind != string_predicate::contains) {
    throw InvalidInputException("Unknown Vortex string function tag");
  }
  if (filter.type != ExpressionType::FUNCTION || !filter.children.empty() ||
      filter.values.size() != 1 || filter.column == DConstants::INVALID_INDEX ||
      !ordinary_varchar(filter.values[0].type()) || filter.values[0].IsNull() ||
      StringValue::Get(filter.values[0]).size() > (kind == string_predicate::prefix ? 253 : 254)) {
    throw InvalidInputException("Malformed Vortex string predicate");
  }
}

std::optional<idx_t> column_index(LogicalGet const* get,
                                  bind_data const& data,
                                  Expression const& expression)
{
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) { return {}; }
  auto const& ref = expression.Cast<BoundColumnRefExpression>();
  if (!get) {
    auto index = ref.Binding().column_index.GetIndex();
    if (ref.Depth() || ref.Binding().table_index.index != 0 || index >= data.types.size() ||
        ref.GetReturnType() != data.types[index])
      return {};
    return index;
  }
  auto const& ids = get->GetColumnIds();
  if (ref.Depth() != 0 || ref.Binding().table_index != get->table_index ||
      ref.Binding().column_index.GetIndex() >= ids.size()) {
    return {};
  }
  auto const& id = ids[ref.Binding().column_index.GetIndex()];
  // Resolve root columns only; value predicates under a
  // nullable struct ignore parent validity and can over-include rows.
  if (!id.HasPrimaryIndex() || id.HasChildren() || id.IsVirtualColumn() ||
      id.GetPrimaryIndex() >= data.types.size()) {
    return {};
  }
  auto index = id.GetPrimaryIndex();
  if (ref.GetReturnType() != data.types[index]) { return {}; }
  return index;
}

bool literal_type(LogicalType const& type)
{
  switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS: return true;
    case LogicalTypeId::VARCHAR: return StringType::GetCollation(type).empty();
    default: return false;
  }
}

bool eligible_constant(LogicalType const& type, Value const& value, ExpressionType operation)
{
  if (type != value.type() || !literal_type(type)) { return false; }
  if (type.id() == LogicalTypeId::FLOAT || type.id() == LogicalTypeId::DOUBLE) {
    if (operation != ExpressionType::COMPARE_EQUAL &&
        operation != ExpressionType::COMPARE_NOTEQUAL && operation != ExpressionType::COMPARE_IN &&
        operation != ExpressionType::COMPARE_NOT_IN) {
      return false;
    }
    if (value.IsNull()) { return false; }
    auto number = value.GetValue<double>();
    return number != 0 && !std::isnan(number);
  }
  // DuckDB reserves the extreme date/timestamp integers for infinities, whereas
  // Vortex treats those integers as ordinary temporal values.
  if (!value.IsNull() && type.id() == LogicalTypeId::DATE) {
    return Value::IsFinite(value.GetValue<date_t>());
  }
  if (!value.IsNull() &&
      (type.id() == LogicalTypeId::TIMESTAMP || type.id() == LogicalTypeId::TIMESTAMP_SEC ||
       type.id() == LogicalTypeId::TIMESTAMP_MS || type.id() == LogicalTypeId::TIMESTAMP_NS)) {
    return Value::IsFinite(timestamp_t(value.GetValueUnsafe<int64_t>()));
  }
  return true;
}

std::optional<predicate> comparison(LogicalGet const* get,
                                    bind_data const& data,
                                    Expression const& left,
                                    Expression const& right,
                                    ExpressionType type)
{
  auto column = column_index(get, data, left);
  if (!column || right.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { return {}; }
  auto const& value = right.Cast<BoundConstantExpression>().GetValue();
  if (!eligible_constant(data.types[*column], value, type)) { return {}; }
  return predicate{type, *column, {value}, {}};
}

::vortex::Scalar scalar(Value const& value, ::vortex::DataType const& dtype)
{
  namespace vs = ::vortex::scalar;
  if (value.IsNull()) { return vs::null(dtype); }
  switch (value.type().id()) {
    case LogicalTypeId::BOOLEAN: return vs::of(value.GetValue<bool>());
    case LogicalTypeId::TINYINT: return vs::of(value.GetValue<int8_t>());
    case LogicalTypeId::SMALLINT: return vs::of(value.GetValue<int16_t>());
    case LogicalTypeId::INTEGER: return vs::of(value.GetValue<int32_t>());
    case LogicalTypeId::BIGINT: return vs::of(value.GetValue<int64_t>());
    case LogicalTypeId::UTINYINT: return vs::of(value.GetValue<uint8_t>());
    case LogicalTypeId::USMALLINT: return vs::of(value.GetValue<uint16_t>());
    case LogicalTypeId::UINTEGER: return vs::of(value.GetValue<uint32_t>());
    case LogicalTypeId::UBIGINT: return vs::of(value.GetValue<uint64_t>());
    case LogicalTypeId::FLOAT: return vs::of(value.GetValue<float>());
    case LogicalTypeId::DOUBLE: return vs::of(value.GetValue<double>());
    case LogicalTypeId::VARCHAR: return vs::of(std::string_view(StringValue::Get(value)));
    case LogicalTypeId::DECIMAL: {
      hugeint_t unscaled;
      switch (value.type().InternalType()) {
        case PhysicalType::INT16: unscaled = hugeint_t(value.GetValueUnsafe<int16_t>()); break;
        case PhysicalType::INT32: unscaled = hugeint_t(value.GetValueUnsafe<int32_t>()); break;
        case PhysicalType::INT64: unscaled = hugeint_t(value.GetValueUnsafe<int64_t>()); break;
        default: unscaled = value.GetValueUnsafe<hugeint_t>(); break;
      }
      std::array<uint8_t, 16> bytes;
      for (size_t i = 0; i < 8; ++i) {
        bytes[i]     = static_cast<uint8_t>(unscaled.lower >> (8 * i));
        bytes[i + 8] = static_cast<uint8_t>(static_cast<uint64_t>(unscaled.upper) >> (8 * i));
      }
      return vs::decimal(bytes, dtype.decimal_precision(), dtype.decimal_scale());
    }
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS: {
      auto storage = value.type().id() == LogicalTypeId::DATE
                       ? vs::of(value.GetValue<date_t>().days)
                       : vs::of(value.GetValueUnsafe<int64_t>());
      return vs::extension(dtype, storage);
    }
    default: throw InternalException("Unsupported Vortex filter literal");
  }
}
}  // namespace

string_filter_functions pristine_string_functions(duckdb::ClientContext& context)
{
  using namespace duckdb;
  auto& catalog = Catalog::GetSystemCatalog(context);
  auto& schema  = catalog.GetSchema(context, DEFAULT_SCHEMA);
  auto initial = CatalogTransaction::GetSystemTransaction(catalog.GetDatabase()).GetTransactionId();
  string_filter_functions result;
  // Scan holds the catalog-set lock while we inspect version links and copy callbacks.
  schema.Scan(context, CatalogType::SCALAR_FUNCTION_ENTRY, [&](CatalogEntry& entry) {
    if (entry.name != "prefix" && entry.name != "contains") { return; }
    if (!pristine_entry(entry, catalog, schema, initial)) return;
    auto expected = entry.name == "prefix" ? PrefixFun::GetFunction() : GetStringContains();
    std::optional<ScalarFunction> selected;
    for (auto const& function : entry.Cast<ScalarFunctionCatalogEntry>().functions.functions) {
      if (!function_metadata_matches(*function, expected) || !plain_callback(*function)) {
        continue;
      }
      if (selected) { return; }
      selected = *function;
    }
    if (entry.name == "prefix") {
      result.prefix = std::move(selected);
    } else {
      result.contains = std::move(selected);
    }
  });
  return result;
}

// The host DuckDB and the extension can each contain a copy of LikeFun.
static bool is_pristine_catalog_function(duckdb::ClientContext& context,
                                         duckdb::BoundScalarFunction const& function)
{
  using namespace duckdb;
  auto actual = plain_callback(function);
  if (!actual) return false;
  auto& catalog = Catalog::GetSystemCatalog(context);
  auto& schema  = catalog.GetSchema(context, DEFAULT_SCHEMA);
  auto initial = CatalogTransaction::GetSystemTransaction(catalog.GetDatabase()).GetTransactionId();
  bool found   = false;
  schema.Scan(context, CatalogType::SCALAR_FUNCTION_ENTRY, [&](CatalogEntry& entry) {
    if (entry.name != function.GetName()) return;
    if (!pristine_entry(entry, catalog, schema, initial)) return;
    for (auto const& candidate : entry.Cast<ScalarFunctionCatalogEntry>().functions.functions)
      if (function.GetDefinition().get() == candidate.get() &&
          same_behavior(function, *candidate) && plain_callback(*candidate) == actual)
        found = true;
  });
  return found;
}

bool is_pristine_like(duckdb::ClientContext& context, duckdb::BoundScalarFunction const& function)
{
  return (function.GetName() == "~~" || function.GetName() == "!~~") &&
         is_pristine_catalog_function(context, function);
}

void predicate::Serialize(duckdb::Serializer& serializer) const
{
  serializer.WriteProperty(100, "type", type);
  serializer.WriteProperty(101, "column", column);
  serializer.WriteProperty(102, "values", values);
  serializer.WriteProperty(103, "children", children);
  serializer.WritePropertyWithDefault(
    104, "string_function", static_cast<uint8_t>(string_function), uint8_t{0});
}

predicate predicate::Deserialize(duckdb::Deserializer& deserializer)
{
  predicate result;
  deserializer.ReadProperty(100, "type", result.type);
  deserializer.ReadProperty(101, "column", result.column);
  deserializer.ReadProperty(102, "values", result.values);
  deserializer.ReadProperty(103, "children", result.children);
  result.string_function = static_cast<string_predicate>(
    deserializer.ReadPropertyWithExplicitDefault<uint8_t>(104, "string_function", 0));
  validate_string_shape(result);
  return result;
}

bool predicate::operator==(predicate const& other) const
{
  return type == other.type && string_function == other.string_function && column == other.column &&
         values.size() == other.values.size() &&
         std::equal(values.begin(),
                    values.end(),
                    other.values.begin(),
                    [](auto const& a, auto const& b) {
                      return a.type() == b.type() && duckdb::Value::NotDistinctFrom(a, b);
                    }) &&
         children == other.children;
}

static std::optional<predicate> translate_filter_impl(duckdb::LogicalGet const* get,
                                                      bind_data const& data,
                                                      duckdb::Expression const& expression,
                                                      string_filter_functions const* functions)
{
  using namespace duckdb;
  switch (expression.GetExpressionClass()) {
    case ExpressionClass::BOUND_FUNCTION: {
      auto const& expr = expression.Cast<BoundFunctionExpression>();
      if (BoundComparisonExpression::IsComparison(expr)) {
        auto type = expr.GetExpressionType();
        if (type < ExpressionType::COMPARE_EQUAL ||
            type > ExpressionType::COMPARE_GREATERTHANOREQUALTO)
          return {};
        auto const& left  = BoundComparisonExpression::Left(expr);
        auto const& right = BoundComparisonExpression::Right(expr);
        if (auto match = comparison(get, data, left, right, type)) return match;
        return comparison(get, data, right, left, FlipComparisonExpression(type));
      }
      if (expr.GetExpressionType() == ExpressionType::COMPARE_BETWEEN &&
          BoundBetweenExpression::HasValidBindData(expr)) {
        auto const& column = BoundBetweenExpression::Input(expr);
        auto lower         = comparison(get,
                                data,
                                column,
                                BoundBetweenExpression::LowerBound(expr),
                                BoundBetweenExpression::LowerComparisonType(expr));
        auto upper         = comparison(get,
                                data,
                                column,
                                BoundBetweenExpression::UpperBound(expr),
                                BoundBetweenExpression::UpperComparisonType(expr));
        if (!lower || !upper) return {};
        return predicate{
          ExpressionType::CONJUNCTION_AND, 0, {}, {std::move(*lower), std::move(*upper)}};
      }
      if (!functions || expr.GetExpressionType() != ExpressionType::BOUND_FUNCTION ||
          expr.GetReturnType() != LogicalType::BOOLEAN || expr.GetChildren().size() != 2 ||
          expr.BindInfo()) {
        return {};
      }
      auto kind                                    = string_predicate::none;
      std::optional<ScalarFunction> const* allowed = nullptr;
      if (expr.Function().GetName() == "prefix") {
        kind    = string_predicate::prefix;
        allowed = &functions->prefix;
      } else if (expr.Function().GetName() == "contains") {
        kind    = string_predicate::contains;
        allowed = &functions->contains;
      }
      if (!allowed || !*allowed ||
          !function_metadata_matches(*expr.Function().GetDefinition(), **allowed) ||
          !same_behavior(expr.Function(), **allowed)) {
        return {};
      }
      auto actual_callback  = plain_callback(expr.Function());
      auto allowed_callback = plain_callback(**allowed);
      if (!actual_callback || !allowed_callback || *actual_callback != *allowed_callback) {
        return {};
      }
      auto column = column_index(get, data, *expr.GetChildren()[0]);
      if (!column || !ordinary_varchar(expr.GetChildren()[0]->GetReturnType()) ||
          !ordinary_varchar(data.types[*column]) ||
          data.dtype.variant() != ::vortex::DataTypeVariant::Struct ||
          *column >= data.dtype.fields().size() ||
          data.dtype.fields()[*column].dtype.variant() != ::vortex::DataTypeVariant::Utf8 ||
          expr.GetChildren()[1]->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
          !ordinary_varchar(expr.GetChildren()[1]->GetReturnType())) {
        return {};
      }
      auto const& value = expr.GetChildren()[1]->Cast<BoundConstantExpression>().GetValue();
      if (!ordinary_varchar(value.type()) || value.IsNull() ||
          StringValue::Get(value).size() > (kind == string_predicate::prefix ? 253 : 254)) {
        return {};
      }
      return predicate{ExpressionType::FUNCTION, *column, {value}, {}, kind};
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
      predicate result{expression.GetExpressionType(), 0, {}, {}};
      for (auto const& child : expression.Cast<BoundConjunctionExpression>().GetChildren()) {
        auto translated = translate_filter_impl(get, data, *child, functions);
        if (!translated) { return {}; }
        result.children.push_back(std::move(*translated));
      }
      if (result.children.empty()) { return {}; }
      return result;
    }
    case ExpressionClass::BOUND_OPERATOR: {
      auto const& expr = expression.Cast<BoundOperatorExpression>();
      if (expr.GetExpressionType() == ExpressionType::OPERATOR_NOT &&
          expr.GetChildren().size() == 1) {
        auto child = translate_filter_impl(get, data, *expr.GetChildren()[0], functions);
        if (!child) { return {}; }
        return predicate{expr.GetExpressionType(), 0, {}, {std::move(*child)}};
      }
      if (expr.GetChildren().empty()) { return {}; }
      auto column = column_index(get, data, *expr.GetChildren()[0]);
      if (!column) { return {}; }
      predicate result{expr.GetExpressionType(), *column, {}, {}};
      if ((expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NULL ||
           expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL) &&
          expr.GetChildren().size() == 1) {
        // StructReader replaces the root with a validity-free pack in
        // vortex-layout/src/layouts/struct_/reader.rs, losing struct validity.
        if (StructType::IsStruct(data.types[*column])) { return {}; }
        return result;
      }
      if ((expr.GetExpressionType() != ExpressionType::COMPARE_IN &&
           expr.GetExpressionType() != ExpressionType::COMPARE_NOT_IN) ||
          expr.GetChildren().size() < 2) {
        return {};
      }
      for (size_t i = 1; i < expr.GetChildren().size(); ++i) {
        auto const& child = *expr.GetChildren()[i];
        if (child.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) { return {}; }
        auto const& value = child.Cast<BoundConstantExpression>().GetValue();
        if (!eligible_constant(data.types[*column], value, expr.GetExpressionType())) { return {}; }
        if (value.IsNull() && !data.dtype.fields()[*column].dtype.nullable()) { return {}; }
        result.values.push_back(value);
      }
      return result;
    }
    default: return {};
  }
}

std::optional<predicate> translate_filter(duckdb::LogicalGet const& get,
                                          bind_data const& data,
                                          duckdb::Expression const& expression,
                                          string_filter_functions const* functions)
{
  return translate_filter_impl(&get, data, expression, functions);
}

std::optional<predicate> translate_table_filter(duckdb::TableFilter const& filter,
                                                duckdb::idx_t primary,
                                                bind_data const& data,
                                                string_filter_functions const* functions)
{
  using duckdb::TableFilterType;
  auto static_filter = [](auto const& self, duckdb::TableFilter const& candidate) -> bool {
    switch (candidate.filter_type) {
      case TableFilterType::LEGACY_CONJUNCTION_AND:
      case TableFilterType::LEGACY_CONJUNCTION_OR: {
        auto const& children =
          static_cast<duckdb::LegacyConjunctionFilter const&>(candidate).child_filters;
        return std::all_of(children.begin(), children.end(), [&](auto const& child) {
          return child && self(self, *child);
        });
      }
      case TableFilterType::LEGACY_CONSTANT_COMPARISON:
      case TableFilterType::LEGACY_IS_NULL:
      case TableFilterType::LEGACY_IS_NOT_NULL:
      case TableFilterType::LEGACY_IN_FILTER:
      case TableFilterType::EXPRESSION_FILTER: return true;
      default: return false;
    }
  };
  if (!static_filter(static_filter, filter)) return {};
  duckdb::BoundColumnRefExpression column(
    data.types.at(primary),
    duckdb::ColumnBinding(duckdb::TableIndex(0), duckdb::ProjectionIndex(primary)));
  auto expression = filter.ToExpression(column);
  return translate_filter_impl(nullptr, data, *expression, functions);
}

::vortex::Expression make_filter(predicate const& filter, bind_data const& data)
{
  using duckdb::ExpressionType;
  namespace ve = ::vortex::expr;
  validate_string_shape(filter);
  if (!filter.children.empty()) {
    std::vector<::vortex::Expression> children;
    for (auto const& child : filter.children) {
      children.push_back(make_filter(child, data));
    }
    switch (filter.type) {
      case ExpressionType::CONJUNCTION_AND: return ve::and_all(children);
      case ExpressionType::CONJUNCTION_OR: return ve::or_all(children);
      case ExpressionType::OPERATOR_NOT: return ve::logical_not(children.front());
      default: throw duckdb::InternalException("Invalid Vortex conjunction");
    }
  }
  if (filter.string_function != string_predicate::none &&
      data.dtype.variant() != ::vortex::DataTypeVariant::Struct) {
    throw duckdb::InvalidInputException("Vortex string predicate requires a root struct schema");
  }
  auto const fields = data.dtype.fields();
  if (filter.string_function != string_predicate::none) {
    if (filter.column >= fields.size() || filter.column >= data.types.size() ||
        !ordinary_varchar(data.types[filter.column]) ||
        fields[filter.column].dtype.variant() != ::vortex::DataTypeVariant::Utf8) {
      throw duckdb::InvalidInputException(
        "Vortex string predicate requires a root VARCHAR/Utf8 column");
    }
    std::string pattern;
    auto const& needle = duckdb::StringValue::Get(filter.values[0]);
    pattern.reserve(needle.size() * 2 + 2);
    if (filter.string_function == string_predicate::contains) { pattern.push_back('%'); }
    for (char byte : needle) {
      if (byte == '%' || byte == '_' || byte == '\\') { pattern.push_back('\\'); }
      pattern.push_back(byte);
    }
    pattern.push_back('%');
    return ve::like(ve::col(fields[filter.column].name),
                    ve::lit(::vortex::scalar::of(std::string_view(pattern))));
  }
  auto const& field = fields.at(filter.column);
  auto column       = ve::col(field.name);
  if (filter.type == ExpressionType::OPERATOR_IS_NULL) { return ve::is_null(column); }
  if (filter.type == ExpressionType::OPERATOR_IS_NOT_NULL) { return ve::is_not_null(column); }
  std::vector<::vortex::Scalar> values;
  for (auto const& value : filter.values) {
    values.push_back(scalar(value, field.dtype));
  }
  if (filter.type == ExpressionType::COMPARE_IN || filter.type == ExpressionType::COMPARE_NOT_IN) {
    auto result = ve::in_list(column, ve::lit(::vortex::scalar::list(field.dtype, values)));
    return filter.type == ExpressionType::COMPARE_NOT_IN ? ve::logical_not(result) : result;
  }
  auto value = ve::lit(values.at(0));
  switch (filter.type) {
    case ExpressionType::COMPARE_EQUAL: return ve::eq(column, value);
    case ExpressionType::COMPARE_NOTEQUAL: return ve::neq(column, value);
    case ExpressionType::COMPARE_LESSTHAN: return ve::lt(column, value);
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return ve::lte(column, value);
    case ExpressionType::COMPARE_GREATERTHAN: return ve::gt(column, value);
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO: return ve::gte(column, value);
    default: throw duckdb::InternalException("Invalid Vortex comparison");
  }
}
}  // namespace sirius::vortex_scan
