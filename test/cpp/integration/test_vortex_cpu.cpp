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

#include "expression/ast/utils.hpp"
#include "op/scan/vortex_gpu_ingestible.hpp"
#include "planner/connector_registry.hpp"
#include "planner/dynamic_filter/dynamic_filter_target_discovery.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "util/env_guard.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "vortex_scan/encoded_pin.hpp"
#include "vortex_scan/integration_options.hpp"
#include "vortex_scan/planner.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <catch.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <duckdb.h>
#include <duckdb.hpp>
#include <duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp>
#include <duckdb/catalog/catalog_entry/schema_catalog_entry.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/catalog/catalog_transaction.hpp>
#include <duckdb/common/arrow/arrow_converter.hpp>
#include <duckdb/common/arrow/arrow_wrapper.hpp>
#include <duckdb/common/arrow/schema_metadata.hpp>
#include <duckdb/common/serializer/binary_deserializer.hpp>
#include <duckdb/common/serializer/binary_serializer.hpp>
#include <duckdb/common/serializer/memory_stream.hpp>
#include <duckdb/function/replacement_scan.hpp>
#include <duckdb/function/scalar/string_common.hpp>
#include <duckdb/function/scalar/string_functions.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/prepared_statement.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parsed_data/create_scalar_function_info.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/parser/statement/logical_plan_statement.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/constant_filter.hpp>
#include <duckdb/planner/filter/dynamic_filter.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/null_filter.hpp>
#include <duckdb/planner/filter/optional_filter.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>
#include <duckdb/storage/statistics/numeric_stats.hpp>
#include <duckdb/storage/statistics/string_stats.hpp>
#include <utils/table_filter_test_utils.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <tuple>

namespace {
using namespace duckdb;
using sirius::test::query;
using sirius::test::sql_literal;
namespace vs = sirius::vortex_scan;

std::filesystem::path get_project_root()
{
#ifdef SIRIUS_PROJECT_ROOT
  return std::filesystem::path(SIRIUS_PROJECT_ROOT);
#else
  return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
#endif
}

void compare_results(QueryResult& actual, QueryResult& expected)
{
  REQUIRE_FALSE(actual.HasError());
  REQUIRE(actual.GetTypes() == expected.GetTypes());
  REQUIRE(actual.RowCount() == expected.RowCount());
  auto const actual_rows   = actual.Collection().GetRows();
  auto const expected_rows = expected.Collection().GetRows();
  for (idx_t row = 0; row < actual.RowCount(); ++row) {
    for (idx_t col = 0; col < actual.ColumnCount(); ++col) {
      CHECK(
        Value::NotDistinctFrom(actual_rows.GetValue(col, row), expected_rows.GetValue(col, row)));
    }
  }
}

struct cpu_fixture {
  sirius::util::env_guard disabled{"SIRIUS_DISABLE", std::string("1")};
  DuckDB db;
  Connection con{db};
  sirius::test::scoped_temp_directory dir;
  ::vortex::Session session;
  std::string path    = dir.directory + "/fixture.vortex";
  std::string parquet = dir.directory + "/fixture.parquet";

  cpu_fixture()
  {
    // Registration also works in an embedded DuckDB without a Sirius context.
    vs::register_table_function(*db.instance);
    vs::register_replacement_scan(*db.instance);
    query(con, "SET gpu_execution = false");
    query(con, "SET threads = 1");
  }

  std::string scan() const { return "sirius_read_vortex(" + sql_literal(path) + ")"; }

  void write(std::string const& sql, std::function<void(ArrowSchema&)> const& adjust_schema = {})
  {
    query(con, "CREATE TABLE reference AS " + sql);
    auto result      = query(con, "SELECT * FROM reference");
    auto make_schema = [&](ArrowSchemaWrapper& schema) {
      ArrowConverter::ToArrowSchema(&schema.arrow_schema,
                                    result->GetTypes(),
                                    IdentifiersToStrings(result->GetNames()),
                                    result->client_properties);
      if (adjust_schema) { adjust_schema(schema.arrow_schema); }
    };
    ArrowSchemaWrapper schema;
    make_schema(schema);
    auto dtype  = ::vortex::DataType::from_arrow(session, &schema.arrow_schema);
    auto writer = ::vortex::Writer::open(session, path, dtype);
    while (auto chunk = result->Fetch()) {
      if (chunk->size() == 0) { break; }
      ArrowArrayWrapper array;
      ArrowSchemaWrapper batch_schema;
      ArrowConverter::ToArrowArray(*chunk, &array.arrow_array, result->client_properties, {});
      make_schema(batch_schema);
      writer.push(::vortex::Array::from_arrow(
        session, &array.arrow_array, &batch_schema.arrow_schema, false));
    }
    writer.finish();
    query(con, "COPY reference TO " + sql_literal(parquet) + " (FORMAT PARQUET)");
  }

  void compare(std::string const& projection, std::string const& where = "")
  {
    auto sql      = "SELECT " + projection + " FROM ";
    auto actual   = query(con, sql + scan() + where);
    auto expected = query(con, sql + "read_parquet(" + sql_literal(parquet) + ")" + where);
    compare_results(*actual, *expected);
  }

  unique_ptr<LogicalOperator> plan(std::string const& where)
  {
    return con.ExtractPlan("SELECT * FROM " + scan() + " WHERE " + where);
  }
};

LogicalGet* find_scan(LogicalOperator& plan)
{
  if (plan.type == LogicalOperatorType::LOGICAL_GET) { return &plan.Cast<LogicalGet>(); }
  for (auto& child : plan.children) {
    if (auto* get = find_scan(*child)) { return get; }
  }
  return nullptr;
}

LogicalGet& get_scan(LogicalOperator& plan)
{
  auto* get = find_scan(plan);
  REQUIRE(get);
  return *get;
}

bool has_residual(LogicalOperator const& plan)
{
  if (plan.type == LogicalOperatorType::LOGICAL_FILTER) { return true; }
  for (auto const& child : plan.children) {
    if (has_residual(*child)) { return true; }
  }
  return false;
}

bool references_column(Expression const& expression,
                       LogicalGet const& get,
                       column_t column,
                       vector<ColumnBinding> const* bindings = nullptr)
{
  if (expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
    auto const& binding = expression.Cast<BoundColumnRefExpression>().Binding();
    if (binding.table_index == get.table_index &&
        get.GetColumnIds().at(binding.column_index).GetPrimaryIndex() == column) {
      return true;
    }
  }
  if (bindings && expression.GetExpressionClass() == ExpressionClass::BOUND_REF) {
    auto const& binding = bindings->at(expression.Cast<BoundReferenceExpression>().Index());
    if (binding.table_index == get.table_index &&
        get.GetColumnIds().at(binding.column_index).GetPrimaryIndex() == column) {
      return true;
    }
  }
  bool found = false;
  ExpressionIterator::EnumerateChildren(expression, [&](Expression const& child) {
    found |= references_column(child, get, column, bindings);
  });
  return found;
}

bool retains_filter(LogicalOperator& plan, LogicalGet& get, column_t column)
{
  for (auto const& entry : get.table_filters) {
    auto const& id = get.GetColumnIds().at(entry.GetIndex());
    if (id.HasPrimaryIndex() && id.GetPrimaryIndex() == column &&
        !ExpressionFilter::IsOptionalFilter(entry.Filter()))
      return true;
  }
  if (plan.type == LogicalOperatorType::LOGICAL_FILTER) {
    auto bindings = plan.children.at(0)->GetColumnBindings();
    for (auto const& expression : plan.expressions) {
      if (references_column(*expression, get, column, &bindings)) { return true; }
    }
  }
  for (auto const& child : plan.children) {
    if (retains_filter(*child, get, column)) { return true; }
  }
  return false;
}

vector<column_t> predicate_columns(cpu_fixture& fixture, std::string const& where)
{
  fixture.con.BeginTransaction();
  Parser parser(*fixture.con.context);
  parser.ParseQuery("SELECT * FROM " + fixture.scan() + " WHERE " + where);
  Planner planner(*fixture.con.context);
  planner.CreatePlan(std::move(parser.statements[0]));
  auto& get = get_scan(*planner.plan);
  vector<column_t> columns;
  std::function<void(LogicalOperator const&)> visit = [&](LogicalOperator const& op) {
    if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
      for (auto const& expression : op.expressions) {
        for (column_t column = 0; column < get.names.size(); ++column) {
          if (references_column(*expression, get, column) &&
              std::find(columns.begin(), columns.end(), column) == columns.end()) {
            columns.push_back(column);
          }
        }
      }
    }
    for (auto const& child : op.children) {
      visit(*child);
    }
  };
  visit(*planner.plan);
  fixture.con.Commit();
  REQUIRE_FALSE(columns.empty());
  return columns;
}

void check_pushdown(cpu_fixture& fixture, std::string const& where, bool pushed)
{
  INFO(where);
  auto plan        = fixture.plan(where);
  auto const& data = get_scan(*plan).bind_data->Cast<vs::bind_data>();
  CHECK(!data.filters.empty() == pushed);
  for (auto column : predicate_columns(fixture, where)) {
    INFO(data.names.at(column));
    CHECK(retains_filter(*plan, get_scan(*plan), column));
  }
  fixture.compare("id", " WHERE " + where + " ORDER BY id");
}
idx_t string_predicate_count(vector<vs::predicate> const& filters)
{
  idx_t count = 0;
  for (auto const& filter : filters) {
    count += filter.string_function != vs::string_predicate::none;
    count += string_predicate_count(filter.children);
  }
  return count;
}

bool contains_string_predicate(vs::predicate const& filter)
{
  return filter.string_function != vs::string_predicate::none ||
         string_predicate_count(filter.children) > 0;
}

void check_roundtrips(cpu_fixture& f,
                      std::string const& where,
                      bool pushed                       = true,
                      std::optional<idx_t> string_count = {})
{
  INFO(where);
  auto expected = query(f.con, "SELECT * FROM reference WHERE " + where + " ORDER BY id");
  f.con.BeginTransaction();
  Parser parser = Parser::GetBuiltinParser();
  parser.ParseQuery("SELECT * FROM " + f.scan() + " WHERE " + where + " ORDER BY id");
  Planner planner(*f.con.context);
  planner.CreatePlan(std::move(parser.statements[0]));
  Optimizer optimizer(*planner.binder, *f.con.context);
  auto original = optimizer.Optimize(std::move(planner.plan));
  original->ResolveOperatorTypes();
  auto* get = find_scan(*original);
  if (get) {
    CHECK(!get->bind_data->Cast<vs::bind_data>().filters.empty() == pushed);
    if (string_count) {
      CHECK(string_predicate_count(get->bind_data->Cast<vs::bind_data>().filters) == *string_count);
    }
  } else {
    CHECK_FALSE(pushed);
    REQUIRE(expected->RowCount() == 0);
  }
  unique_ptr<FunctionData> expected_bind;
  if (get) {
    expected_bind = get->bind_data->Copy();
    auto& filters = expected_bind->Cast<vs::bind_data>().filters;
    filters.erase(std::remove_if(filters.begin(), filters.end(), contains_string_predicate),
                  filters.end());
  }
  auto copy = original->Copy(*f.con.context);
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  bytes.Rewind();
  bound_parameter_map_t parameters;
  auto restored =
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
  f.con.Commit();
  for (auto* plan : {&copy, &restored}) {
    if (get) { CHECK(expected_bind->Equals(*get_scan(**plan).bind_data)); }
    if (get && string_count) {
      CHECK(string_predicate_count(get_scan(**plan).bind_data->Cast<vs::bind_data>().filters) == 0);
    }
    (*plan)->ResolveOperatorTypes();
    auto actual = f.con.Query(make_uniq<LogicalPlanStatement>(std::move(*plan)));
    INFO((actual->HasError() ? actual->GetError() : ""));
    compare_results(*actual, *expected);
  }
}

void write_empty_root(cpu_fixture& f,
                      std::string const& sql,
                      std::function<void(ArrowSchema&)> const& adjust_schema = {})
{
  auto result = query(f.con, sql);
  ArrowSchemaWrapper schema;
  ArrowConverter::ToArrowSchema(&schema.arrow_schema,
                                result->GetTypes(),
                                IdentifiersToStrings(result->GetNames()),
                                result->client_properties);
  if (adjust_schema) { adjust_schema(schema.arrow_schema); }
  auto dtype  = ::vortex::DataType::from_arrow(f.session, &schema.arrow_schema).fields()[0].dtype;
  auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
  writer.finish();
}

void check_schema_declined(cpu_fixture& f,
                           std::function<void()> const& write,
                           std::string const& reason)
{
  f.write("SELECT 1::INTEGER id");
  auto original = f.plan("id = 1");
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  bytes.Rewind();
  query(f.con, "DROP TABLE reference");
  write();

  auto prepared = f.con.Prepare("SELECT * FROM " + f.scan());
  REQUIRE(prepared->HasError());
  INFO(prepared->GetError());
  CHECK(prepared->GetErrorObject().Type() == ExceptionType::NOT_IMPLEMENTED);
  CHECK(prepared->GetError().find(reason) != std::string::npos);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));

  auto replacement = f.con.Query("SELECT * FROM " + sql_literal(f.path));
  REQUIRE(replacement->HasError());
  INFO(replacement->GetError());
  CHECK(replacement->GetErrorType() == ExceptionType::NOT_IMPLEMENTED);
  CHECK(replacement->GetError().find(reason) != std::string::npos);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));

  f.con.BeginTransaction();
  bound_parameter_map_t parameters;
  bool declined = false;
  try {
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
  } catch (NotImplementedException const& error) {
    declined = true;
    INFO(error.what());
    CHECK(std::string(error.what()).find(reason) != std::string::npos);
  }
  CHECK(declined);
  f.con.Rollback();
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}
}  // namespace

TEST_CASE("vortex CPU scan preserves TPC-H types, nulls, projections and cardinality",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, i::BIGINT big, (i - 20)::SMALLINT small, "
    "CASE WHEN i % 5 = 0 THEN NULL ELSE (i - 10)::DECIMAL(15,2) END price, "
    "CASE WHEN i % 7 = 0 THEN NULL ELSE DATE '1960-01-01' + i::INTEGER END ship_date, "
    "CASE WHEN i % 3 = 0 THEN NULL WHEN i % 3 = 1 THEN '' ELSE 'café' END item_name, "
    "(i % 2 = 0)::BOOLEAN flag, (i / 2)::FLOAT single, (i / 3)::DOUBLE measure "
    "FROM range(10000) t(i)");
  REQUIRE_FALSE(f.con.context->registered_state->Get<ClientContextState>("sirius_state"));
  f.compare("*", " ORDER BY id");
  f.compare("item_name, price, id", " WHERE id > 2048 AND ship_date IS NOT NULL ORDER BY id");
  f.compare("count(*)");
  f.compare("count(*)", " WHERE price < 100");
  f.compare("42", " WHERE id < 3");
  auto plan  = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get  = get_scan(*plan);
  auto stats = get.function.cardinality(*f.con.context, get.bind_data.get());
  REQUIRE(stats->estimated_cardinality == 10000);
  REQUIRE(stats->max_cardinality == 10000);
}

TEST_CASE("vortex CPU scan handles empty and fully filtered files", "[vortex][cpu]")
{
  cpu_fixture f;
  auto empty = GENERATE(true, false);
  f.write("SELECT i::INTEGER id FROM range(" + std::string(empty ? "0" : "20") + ") t(i)");
  f.compare("*");
  f.compare("count(*)");
  f.compare("*", " WHERE id > 100");
}

TEST_CASE("vortex CPU pushdown is exact and declined predicates retain their residual",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i % 5 = 0 THEN NULL ELSE i::INTEGER END nullable, "
    "(i - 10)::DECIMAL(15,2) price, DATE '1960-01-01' + i::INTEGER ship_date, "
    "CASE WHEN i % 3 = 0 THEN NULL WHEN i % 3 = 1 THEN 'a' ELSE 'B' END item_name "
    "FROM range(32) t(i)");
  for (auto const& where : {"id = 4",
                            "id <> 4",
                            "id < 4",
                            "4 < id",
                            "id <= 4",
                            "id >= 4",
                            "id BETWEEN 4 AND 9",
                            "id = 3 OR id = 8",
                            "nullable IS NULL",
                            "nullable IS NOT NULL",
                            "nullable IN (2, 4, NULL)",
                            "id IN (2, 4, NULL)",
                            "NOT (nullable = 4)",
                            "nullable NOT IN (2, 4)",
                            "nullable IN (2, 4)",
                            "price < 4.0::DECIMAL(15,2)",
                            "ship_date < DATE '1960-01-10'",
                            "item_name = 'a'",
                            "item_name LIKE '%a%'"}) {
    check_pushdown(f, where, true);
  }
  for (auto const& where : {"abs(id) = 4",
                            "id::VARCHAR = '4'",
                            "id = nullable",
                            "item_name COLLATE nocase = 'b'",
                            "id % 3 = 0"}) {
    check_pushdown(f, where, false);
  }
  f.compare("id", " WHERE id > 2 AND abs(nullable) < 6 ORDER BY id");
  f.compare("id", " WHERE nullable NOT IN (2, 4, NULL) ORDER BY id");
  f.compare("id", " WHERE abs(id) = 4 OR id = 8 ORDER BY id");
  f.compare("id", " WHERE nullable IN (SELECT id FROM reference WHERE false) ORDER BY id");
  f.compare("id", " WHERE nullable NOT IN (SELECT id FROM reference WHERE false) ORDER BY id");
}

TEST_CASE("vortex CPU nullable timestamp equality and membership preserve values", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, "
    "CASE WHEN i % 4 = 0 THEN NULL ELSE TIMESTAMP '2001-02-03 04:05:06' + to_seconds(i) END ts, "
    "CASE WHEN i % 4 = 0 THEN NULL ELSE "
    "(TIMESTAMP '2001-02-03 04:05:06' + to_seconds(i))::TIMESTAMP_S END ts_s, "
    "CASE WHEN i % 4 = 0 THEN NULL ELSE "
    "(TIMESTAMP '2001-02-03 04:05:06' + to_seconds(i))::TIMESTAMP_MS END ts_ms, "
    "CASE WHEN i % 4 = 0 THEN NULL ELSE "
    "(TIMESTAMP '2001-02-03 04:05:06' + to_seconds(i))::TIMESTAMP_NS END ts_ns "
    "FROM range(64) t(i)");
  for (auto const& [column, type] : {std::pair{"ts", "TIMESTAMP"},
                                     std::pair{"ts_s", "TIMESTAMP_S"},
                                     std::pair{"ts_ms", "TIMESTAMP_MS"},
                                     std::pair{"ts_ns", "TIMESTAMP_NS"}}) {
    auto c          = std::string(column);
    auto literal    = "'2001-02-03 04:05:09'::" + std::string(type);
    auto membership = literal + ", '2001-02-03 04:05:11'::" + std::string(type);
    for (auto const& where : {c + " = " + literal,
                              c + " <> " + literal,
                              c + " IN (" + membership + ")",
                              c + " NOT IN (" + membership + ")",
                              "NOT (" + c + " = " + literal + ")",
                              "NOT (" + c + " IN (" + membership + "))",
                              "NOT (" + c + " = " + literal + " AND id > 1)"}) {
      check_pushdown(f, where, true);
    }
    for (auto const& where : {c + " > " + literal,
                              "NOT (" + c + " < " + literal + ")",
                              c + " IS NULL",
                              c + " IS NOT NULL"}) {
      check_pushdown(f, where, true);
    }
  }
}

TEST_CASE("vortex CPU struct null tests retain residuals while list and array null tests push down",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, "
    "CASE WHEN i % 3 = 0 THEN NULL ELSE {'x': i::INTEGER} END s, "
    "CASE WHEN i % 3 = 0 THEN NULL ELSE {'y': {'z': i::INTEGER}, 'w': i::INTEGER} END ns, "
    "CASE WHEN i % 3 = 0 THEN NULL ELSE [i::INTEGER, i::INTEGER + 1] END li, "
    "(CASE WHEN i % 3 = 0 THEN NULL ELSE [i::INTEGER, i::INTEGER + 1] END)::INTEGER[2] ar "
    "FROM range(9) t(i)");
  for (auto const& where : {"s IS NULL",
                            "s IS NOT NULL",
                            "NOT (s IS NULL)",
                            "s IS NULL OR id = 1",
                            "ns IS NULL",
                            "ns IS NOT NULL",
                            "NOT (ns IS NULL)",
                            "ns IS NULL OR id = 1"}) {
    check_roundtrips(f, where, false);
    check_pushdown(f, where, false);
  }
  for (auto const& where : {"li IS NULL", "li IS NOT NULL", "ar IS NULL", "ar IS NOT NULL"}) {
    check_pushdown(f, where, true);
  }
}

TEST_CASE("vortex CPU nested field predicates retain residuals under nullable structs",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i % 5 = 0 THEN NULL ELSE "
    "{'x': i::INTEGER, 'y': {'z': i::INTEGER}, 'w': i::INTEGER} END s FROM range(256) t(i)");
  for (auto const& where : {"s.x = 6",
                            "s.x <> 6",
                            "s.x > 10",
                            "s.x BETWEEN 10 AND 20",
                            "s.x IN (6, 10, NULL)",
                            "s.x NOT IN (6, 10)",
                            "NOT (s.x = 6)",
                            "s.x > 10 OR id = 0",
                            "s.x > 10 AND s.y.z < 20",
                            "s.y.z > 10",
                            "s.x IS NULL",
                            "s.y IS NOT NULL"}) {
    check_pushdown(f, where, false);
    check_roundtrips(f, where, false);
  }
  check_pushdown(f, "id > 10", true);
  auto mixed          = f.plan("id > 10 AND s.x < 20");
  auto const& filters = get_scan(*mixed).bind_data->Cast<vs::bind_data>().filters;
  REQUIRE(filters.size() == 1);
  CHECK(filters[0].column == 0);
  CHECK(retains_filter(*mixed, get_scan(*mixed), 1));
  check_roundtrips(f, "id > 10 AND s.x < 20");
}

TEST_CASE("vortex CPU non-nullable membership with NULL retains residuals through plan round trips",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(8) t(i)");
  std::array<int32_t, 8> ids{0, 1, 2, 3, 4, 5, 6, 7};
  auto array  = ::vortex::make_struct({{"id", ::vortex::Array::primitive<int32_t>(ids)}});
  auto writer = ::vortex::Writer::open(f.session, f.path, array.dtype());
  writer.push(array);
  writer.finish();

  for (auto const& where : {"id IN (2, 4, NULL)",
                            "id NOT IN (2, NULL)",
                            "(id IN (2, NULL) OR id = 5)",
                            "NOT (id IN (2, NULL))"}) {
    INFO(where);
    check_pushdown(f, where, false);
    auto expected = query(f.con,
                          "SELECT id FROM read_parquet(" + sql_literal(f.parquet) + ") WHERE " +
                            where + " ORDER BY id");

    f.con.BeginTransaction();
    // Keep column bindings unresolved so the copied plans can enter DuckDB's planner again.
    Parser parser = Parser::GetBuiltinParser();
    parser.ParseQuery("SELECT id FROM " + f.scan() + " WHERE " + where + " ORDER BY id");
    Planner planner(*f.con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    Optimizer optimizer(*planner.binder, *f.con.context);
    auto original = optimizer.Optimize(std::move(planner.plan));
    original->ResolveOperatorTypes();
    auto const& data = get_scan(*original).bind_data->Cast<vs::bind_data>();
    REQUIRE_FALSE(data.dtype.fields()[0].dtype.nullable());
    auto copy = original->Copy(*f.con.context);
    MemoryStream bytes;
    BinarySerializer::Serialize(*original, bytes);
    bytes.Rewind();
    bound_parameter_map_t parameters;
    auto roundtrip =
      BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
    f.con.Commit();

    for (auto* plan : {&copy, &roundtrip}) {
      CHECK(data.Equals(*get_scan(**plan).bind_data));
      CHECK(get_scan(**plan).bind_data->Cast<vs::bind_data>().filters.empty());
      CHECK(retains_filter(**plan, get_scan(**plan), 0));
      (*plan)->ResolveOperatorTypes();
      auto actual = f.con.Query(make_uniq<LogicalPlanStatement>(std::move(*plan)));
      INFO((actual->HasError() ? actual->GetError() : ""));
      compare_results(*actual, *expected);
    }
  }
}

TEST_CASE("vortex CPU float gate preserves signed zeros and both signs of NaN", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE i WHEN 0 THEN 0.0 WHEN 1 THEN '-0.0'::DOUBLE "
    "WHEN 2 THEN 'nan'::DOUBLE WHEN 3 THEN '-nan'::DOUBLE WHEN 4 THEN NULL "
    "WHEN 5 THEN 2.0 ELSE -2.0 END::DOUBLE measure, "
    "CASE i WHEN 0 THEN 0.0 WHEN 1 THEN '-0.0'::FLOAT WHEN 2 THEN 'nan'::FLOAT "
    "WHEN 3 THEN '-nan'::FLOAT WHEN 4 THEN NULL WHEN 5 THEN 2.0 ELSE -2.0 END::FLOAT single "
    "FROM range(7) t(i)");
  // Construct the payloads explicitly: SQL parsers may canonicalize NaN signs.
  std::array<int32_t, 7> ids{0, 1, 2, 3, 4, 5, 6};
  std::array<double, 7> doubles{0.0,
                                -0.0,
                                std::bit_cast<double>(uint64_t{0x7ff8000000000001}),
                                std::bit_cast<double>(uint64_t{0xfff8000000000002}),
                                0,
                                2.0,
                                -2.0};
  std::array<float, 7> singles{0.0f,
                               -0.0f,
                               std::bit_cast<float>(uint32_t{0x7fc00001}),
                               std::bit_cast<float>(uint32_t{0xffc00002}),
                               0,
                               2.0f,
                               -2.0f};
  uint8_t validity_bits = 0x6f;
  auto validity =
    ::vortex::Validity::from_array(::vortex::Array::bool_array({&validity_bits, 7, 0}));
  auto array =
    ::vortex::make_struct({{"id", ::vortex::Array::primitive<int32_t>(ids)},
                           {"measure", ::vortex::Array::primitive<double>(doubles, validity)},
                           {"single", ::vortex::Array::primitive<float>(singles, validity)}});
  auto writer = ::vortex::Writer::open(f.session, f.path, array.dtype());
  writer.push(array);
  writer.finish();
  for (auto const& column : {"measure", "single"}) {
    auto cast = std::string(column) == "measure" ? "::DOUBLE" : "::FLOAT";
    for (auto const& suffix : {" = 2.0", " <> 2.0", " IN (2.0, -2.0)", " NOT IN (2.0, -2.0)"}) {
      check_pushdown(f, std::string(column) + suffix, true);
    }
    for (auto const& suffix : {" = 0.0",
                               " <> 0.0",
                               " IN (0.0, 2.0)",
                               " NOT IN (0.0, 2.0)",
                               " < 2.0",
                               " >= 2.0",
                               " BETWEEN -2.0 AND 2.0"}) {
      check_pushdown(f, std::string(column) + suffix, false);
    }
    check_pushdown(f, std::string(column) + " = 'nan'" + cast, false);
    check_pushdown(f, std::string(column) + " IN ('-nan'" + cast + ", 2.0)", false);
  }
}

TEST_CASE("vortex CPU plan copy and serialization keep pushed predicates executable",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id, (i - 4)::DECIMAL(15,2) price FROM range(20) t(i)");
  auto original = f.plan("id > 3 AND price IN (1.0::DECIMAL(15,2), 2.0::DECIMAL(15,2), NULL)");
  auto& before  = get_scan(*original);
  auto const& filters = before.bind_data->Cast<vs::bind_data>().filters;
  REQUIRE_FALSE(filters.empty());
  bool has_null = false;
  for (auto const& filter : filters) {
    for (auto const& value : filter.values) {
      has_null |= value.IsNull();
    }
  }
  REQUIRE(has_null);
  f.con.BeginTransaction();
  auto copy = original->Copy(*f.con.context);
  CHECK(before.bind_data->Equals(*get_scan(*copy).bind_data));
  auto bind_copy = before.bind_data->Copy();
  CHECK(before.bind_data->Equals(*bind_copy));
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  bytes.Rewind();
  bound_parameter_map_t parameters;
  auto roundtrip =
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
  auto& get = get_scan(*roundtrip);
  REQUIRE(before.bind_data->Equals(*get.bind_data));
  vector<idx_t> projection;
  TableFunctionInitInput init(get.bind_data.get(), vector<column_t>{0, 1}, projection, nullptr);
  auto state = get.function.init_global(*f.con.context, init);
  TableFunctionInput input(get.bind_data.get(), nullptr, state.get());
  DataChunk result;
  result.Initialize(*f.con.context, get.returned_types);
  idx_t rows = 0;
  while (true) {
    result.Reset();
    get.function.function(*f.con.context, input, result);
    if (!result.size()) { break; }
    for (idx_t row = 0; row < result.size(); ++row) {
      CHECK(result.GetValue(0, row).GetValue<int32_t>() == 5 + rows++);
    }
  }
  CHECK(rows == 2);
  f.con.Commit();
}

TEST_CASE("vortex CPU replacement scans and path errors bind through the public function",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto result = query(f.con, "SELECT * FROM " + sql_literal(f.path));
  CHECK(result->Collection().GetValue(0, 0) == Value::INTEGER(42));
  auto plan = f.con.ExtractPlan("SELECT * FROM " + sql_literal(f.path));
  CHECK(get_scan(*plan).function.GetName() == "sirius_read_vortex");
  CHECK(
    query(f.con, "SELECT fixture.id FROM " + sql_literal(f.path))->Collection().GetValue(0, 0) ==
    Value::INTEGER(42));
  CHECK(
    query(f.con, "SELECT t.id FROM " + sql_literal(f.path) + " t")->Collection().GetValue(0, 0) ==
    Value::INTEGER(42));
  for (auto const& path :
       {"https://example.com/x.vortex", "*.vortex", "x?.vortex", "x[ab].vortex"}) {
    auto& scans = DBConfig::GetConfig(*f.db.instance).replacement_scans;
    auto scan   = scans.Snapshot().back();
    std::string empty, table_name(path);
    ReplacementScanInput input{QualifiedName(Identifier(table_name))};
    CHECK_FALSE(scan->function(*f.con.context, input, scan->data.get()));
  }
  auto relative = std::filesystem::relative(f.path).string();
  query(f.con, "SELECT * FROM sirius_read_vortex(" + sql_literal(relative) + ")");
  for (auto const& path : {"https://example.com/x.vortex", "*.vortex", "", "missing.vortex"}) {
    INFO(path);
    auto error = f.con.Query("SELECT * FROM sirius_read_vortex(" + sql_literal(path) + ")");
    REQUIRE(error->HasError());
  }
  REQUIRE(f.con.Query("SELECT * FROM sirius_read_vortex(NULL)")->HasError());
}

TEST_CASE("Vortex connector lookup verifies the bound callbacks and local source", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto plan = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get = get_scan(*plan);
  f.con.BeginTransaction();
  auto const lookup = sirius::planner::lookup_connector_classified(get, *f.con.context);
  REQUIRE(lookup.entry);
  CHECK(vs::validated_bind(*f.con.context, get) == get.bind_data.get());
  CHECK(lookup.entry->kind == sirius::op::scan::source_kind::vortex);
  auto const view = sirius::op::scan::capture_bound_read_view(get, *f.con.context);
  REQUIRE(view.identity);
  CHECK(view.identity->selector == get.bind_data->Cast<vs::bind_data>().source_generation());
  CHECK(view.replay_policy.source == sirius::transparent::byte_source_class::local_file);
  CHECK(view.replay_policy.permits_cpu_replay);
  auto const policy = sirius::transparent::derive_plan_source_policy(*plan, *f.con.context);
  CHECK(policy.cpu_replay_permitted());
  CHECK_FALSE(policy.reads_sirius_owned_s3());

  get.function.pushdown_expression = nullptr;
  auto const changed = sirius::planner::lookup_connector_classified(get, *f.con.context);
  CHECK_FALSE(changed.entry);
  CHECK_FALSE(vs::validated_bind(*f.con.context, get));
  CHECK(changed.decline == sirius::planner::lookup_decline::callback_mismatch);
  f.con.Commit();
}

TEST_CASE("Remote Vortex scans reject host reads before opening the object", "[vortex][cpu]")
{
  cpu_fixture f;
  auto result = f.con.Query("SELECT * FROM sirius_read_vortex('s3://example/test.vortex')");
  REQUIRE(result->HasError());
  CHECK_THAT(result->GetError(), Catch::Matchers::ContainsSubstring("require GPU execution"));
}

TEST_CASE("vortex CPU scans enforce DuckDB file access policy on input and canonical paths",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto allowed_dir  = f.dir.directory + "/allowed";
  auto allowed_file = allowed_dir + "/fixture.vortex";
  auto escape       = allowed_dir + "/escape.vortex";
  std::filesystem::create_directory(allowed_dir);
  std::filesystem::copy_file(f.path, allowed_file);
  std::filesystem::create_symlink(f.path, escape);

  auto original = f.plan("id = 42");
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  bytes.Rewind();
  for (auto replacement : {false, true}) {
    auto uri    = "file://" + f.path;
    auto scan   = replacement ? sql_literal(uri) : "sirius_read_vortex(" + sql_literal(uri) + ")";
    auto result = query(f.con, "SELECT * FROM " + scan);
    REQUIRE(result->RowCount() == 1);
    CHECK(result->Collection().GetValue(0, 0) == Value::INTEGER(42));
    auto remote = "file://otherhost" + f.path;
    auto remote_scan =
      replacement ? sql_literal(remote) : "sirius_read_vortex(" + sql_literal(remote) + ")";
    auto error = f.con.Query("SELECT * FROM " + remote_scan);
    REQUIRE(error->HasError());
    CHECK(error->GetErrorType() ==
          (replacement ? ExceptionType::CATALOG : ExceptionType::INVALID_INPUT));
  }
  query(f.con, "SET home_directory = " + sql_literal(f.dir.directory));
  query(f.con, "SET allowed_directories = [" + sql_literal(allowed_dir) + "]");
  query(f.con, "SET enable_external_access = false");

  for (auto replacement : {false, true}) {
    auto scan = [&](std::string const& path) {
      return replacement ? sql_literal(path) : "sirius_read_vortex(" + sql_literal(path) + ")";
    };
    INFO((replacement ? "replacement scan" : "table function"));
    for (auto const& path :
         {allowed_file, std::string("~/allowed/fixture.vortex"), "file://" + allowed_file}) {
      auto result = query(f.con, "SELECT * FROM " + scan(path));
      REQUIRE(result->RowCount() == 1);
      CHECK(result->Collection().GetValue(0, 0) == Value::INTEGER(42));
    }
    for (auto const& path : {f.path, escape, "file://" + f.path, "file://" + escape}) {
      INFO(path);
      auto result = f.con.Query("SELECT * FROM " + scan(path));
      REQUIRE(result->HasError());
      INFO(result->GetError());
      CHECK(result->GetErrorType() == ExceptionType::PERMISSION);
    }
  }

  f.con.BeginTransaction();
  bound_parameter_map_t parameters;
  REQUIRE_THROWS_AS(
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters),
    PermissionException);
  f.con.Rollback();
}

TEST_CASE("vortex CPU prepared scans recheck external access and honor allowed directories",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto allowed     = GENERATE(false, true);
  auto replacement = GENERATE(false, true);
  INFO(allowed);
  INFO(replacement);
  auto scan = replacement ? sql_literal(f.path) : f.scan();
  query(f.con, "PREPARE pv AS SELECT * FROM " + scan);
  if (allowed) { query(f.con, "SET allowed_directories = [" + sql_literal(f.dir.directory) + "]"); }
  query(f.con, "SET enable_external_access = false");
  f.con.BeginTransaction();
  auto result = f.con.Query("EXECUTE pv");
  if (allowed) {
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() == 1);
    CHECK(result->Collection().GetValue(0, 0) == Value::INTEGER(42));
    f.con.Commit();
  } else {
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->GetErrorType() == ExceptionType::PERMISSION);
    f.con.Rollback();
  }
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("vortex CPU disabled filesystems deny bind deserialize and prepared execution",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto original = f.plan("id = 42");
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  bytes.Rewind();
  query(f.con, "PREPARE pv AS SELECT * FROM " + f.scan());
  query(f.con, "PREPARE pr AS SELECT * FROM " + sql_literal(f.path));
  query(f.con, "SET disabled_filesystems = 'LocalFileSystem'");
  for (auto const& sql : {"SELECT * FROM " + f.scan(),
                          "SELECT * FROM " + sql_literal(f.path),
                          std::string("EXECUTE pv"),
                          std::string("EXECUTE pr")}) {
    INFO(sql);
    auto result = f.con.Query(sql);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->GetErrorType() == ExceptionType::PERMISSION);
  }
  f.con.BeginTransaction();
  bound_parameter_map_t parameters;
  REQUIRE_THROWS_AS(
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters),
    PermissionException);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  f.con.Rollback();
}

TEST_CASE("vortex CPU translator declines empty membership and mismatched literal types",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(3) t(i)");
  auto plan        = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get        = get_scan(*plan);
  auto const& data = get.bind_data->Cast<vs::bind_data>();
  for (auto type : {ExpressionType::COMPARE_IN, ExpressionType::COMPARE_NOT_IN}) {
    BoundOperatorExpression expression(type, LogicalType::BOOLEAN);
    expression.GetChildrenMutable().push_back(make_uniq<BoundColumnRefExpression>(
      LogicalType::INTEGER, ColumnBinding(get.table_index, ProjectionIndex(0))));
    CHECK_FALSE(vs::translate_filter(get, data, expression));
    expression.GetChildrenMutable().push_back(make_uniq<BoundConstantExpression>(Value::BIGINT(2)));
    CHECK_FALSE(vs::translate_filter(get, data, expression));
  }
}

TEST_CASE("vortex CPU bind accepts DuckDB types and declines unrepresentable schemas",
          "[vortex][cpu]")
{
  cpu_fixture f;
  auto negative_decimal = [&](std::string const& sql, std::vector<size_t> const& child_indices) {
    auto empty = GENERATE(true, false);
    INFO(empty);
    auto result = query(f.con, sql);
    auto schema = [&](ArrowSchemaWrapper& arrow) {
      ArrowConverter::ToArrowSchema(&arrow.arrow_schema,
                                    result->GetTypes(),
                                    IdentifiersToStrings(result->GetNames()),
                                    result->client_properties);
      auto* decimal = &arrow.arrow_schema;
      for (auto child : child_indices) {
        decimal = decimal->children[child];
      }
      decimal->format = "d:5,-2";
    };
    ArrowSchemaWrapper arrow;
    schema(arrow);
    auto dtype  = ::vortex::DataType::from_arrow(f.session, &arrow.arrow_schema);
    auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
    if (!empty) {
      auto chunk = result->Fetch();
      REQUIRE(chunk);
      ArrowArrayWrapper array;
      ArrowConverter::ToArrowArray(*chunk, &array.arrow_array, result->client_properties, {});
      ArrowSchemaWrapper batch_schema;
      schema(batch_schema);
      writer.push(::vortex::Array::from_arrow(
        f.session, &array.arrow_array, &batch_schema.arrow_schema, false));
    }
    writer.finish();
  };
  bool accepted = false;
  SECTION("binary")
  {
    f.write("SELECT 'abc'::BLOB bytes");
    accepted = true;
  }
  SECTION("time")
  {
    f.write("SELECT TIME '12:34:56' clock");
    accepted = true;
  }
  SECTION("float16")
  {
    std::array<::vortex::float16_t, 1> values{};
    auto array =
      ::vortex::make_struct({{"half", ::vortex::Array::primitive<::vortex::float16_t>(values)}});
    auto writer = ::vortex::Writer::open(f.session, f.path, array.dtype());
    writer.push(array);
    writer.finish();
  }
  SECTION("decimal256")
  {
    auto dtype  = ::vortex::dtype::struct_({{"wide", ::vortex::dtype::decimal(39, 2)}});
    auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
    writer.finish();
  }
  SECTION("empty nested struct")
  {
    auto dtype  = ::vortex::dtype::struct_({{"s", ::vortex::dtype::struct_({})}});
    auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
    writer.finish();
  }
  SECTION("negative decimal scale") { negative_decimal("SELECT 123::DECIMAL(5,2) amount", {0}); }
  SECTION("nested struct negative decimal scale")
  {
    negative_decimal("SELECT {'d': 123::DECIMAL(5,2)} s", {0, 0});
  }
  SECTION("list negative decimal scale")
  {
    negative_decimal("SELECT [123::DECIMAL(5,2)] li", {0, 0});
  }
  SECTION("array negative decimal scale")
  {
    negative_decimal("SELECT [123::DECIMAL(5,2)]::DECIMAL(5,2)[1] ar", {0, 0});
  }
  SECTION("nullable struct root")
  {
    std::filesystem::copy_file(SIRIUS_VORTEX_NULLABLE_ROOT_FIXTURE, f.path);
  }
  SECTION("date64")
  {
    auto result = query(f.con, "SELECT DATE '2000-01-01' ship_date");
    ArrowSchemaWrapper schema;
    ArrowConverter::ToArrowSchema(&schema.arrow_schema,
                                  result->GetTypes(),
                                  IdentifiersToStrings(result->GetNames()),
                                  result->client_properties);
    schema.arrow_schema.children[0]->format = "tdm";
    auto dtype  = ::vortex::DataType::from_arrow(f.session, &schema.arrow_schema);
    auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
    writer.finish();
  }
  if (accepted) {
    if (std::filesystem::exists(f.parquet)) {
      f.compare("*");
    } else {
      CHECK(query(f.con, "SELECT * FROM " + f.scan())->RowCount() == 0);
    }
    return;
  }
  auto error = f.con.Query("SELECT * FROM " + f.scan());
  REQUIRE(error->HasError());
  INFO(error->GetError());
  CHECK(error->GetErrorType() == ExceptionType::NOT_IMPLEMENTED);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("vortex CPU bind declines MAP roots and nested fields", "[vortex][cpu]")
{
  cpu_fixture f;
  std::string sql;
  bool root = false;
  SECTION("root") { root = true; }
  SECTION("column") { sql = "SELECT MAP([1], ['a']) m"; }
  SECTION("struct") { sql = "SELECT {'m': MAP([1], ['a'])} s"; }
  SECTION("list") { sql = "SELECT [MAP([1], ['a'])] l"; }
  SECTION("array") { sql = "SELECT [MAP([1], ['a'])]::MAP(INTEGER, VARCHAR)[1] a"; }
  check_schema_declined(
    f,
    [&] {
      if (root) {
        write_empty_root(f, "SELECT MAP([1], ['a']) m");
      } else {
        f.write(sql);
      }
    },
    root ? "requires a struct root" : "unsupported Arrow format '+m'");
}

TEST_CASE("vortex CPU schema allowlist preserves primitive binary and timezone values",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i = 2 THEN NULL ELSE (i - 1)::TINYINT END tiny, "
    "CASE WHEN i = 2 THEN NULL ELSE encode('é' || i::VARCHAR) END bytes, "
    "CASE WHEN i = 2 THEN NULL ELSE (i - 1)::DECIMAL(5,2) END small_decimal, "
    "CASE WHEN i = 2 THEN NULL WHEN i = 0 THEN TIMESTAMPTZ '2001-02-03 04:05:06+00' "
    "ELSE TIMESTAMPTZ '2001-02-03 04:05:07+05:30' END zoned FROM range(3) t(i)");
  f.compare("*", " ORDER BY id");
  auto array  = ::vortex::make_struct({{"null_values", ::vortex::Array::null(3)}});
  auto writer = ::vortex::Writer::open(f.session, f.path, array.dtype());
  writer.push(array);
  writer.finish();
  auto result = query(f.con, "SELECT * FROM " + f.scan());
  REQUIRE(result->RowCount() == 3);
  for (idx_t row = 0; row < result->RowCount(); ++row) {
    CHECK(result->Collection().GetValue(0, row).IsNull());
  }
}

TEST_CASE("vortex CPU schema allowlist preserves all TIME units and NULLs", "[vortex][cpu]")
{
  cpu_fixture f;
  auto unit =
    GENERATE(std::string("tts"), std::string("ttm"), std::string("ttu"), std::string("ttn"));
  INFO(unit);
  int64_t factor = unit == "tts" ? 1 : unit == "ttm" ? 1000 : unit == "ttu" ? 1000000 : 1000000000;
  auto type      = unit == "tts" || unit == "ttm" ? "INTEGER" : "BIGINT";
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i = 2 THEN NULL ELSE "
    "(i * 1234 * " +
      std::to_string(factor) + ")::" + type + " END t FROM range(3) t(i)",
    [&](ArrowSchema& schema) { schema.children[1]->format = unit.c_str(); });
  auto actual        = query(f.con, "SELECT * FROM " + f.scan() + " ORDER BY id");
  auto expected_type = unit == "ttn" ? "TIME_NS" : "TIME";
  auto expected      = query(f.con,
                        "SELECT i::INTEGER id, CASE WHEN i = 2 THEN NULL ELSE "
                             "CAST(TIME '00:00:00' + to_seconds(i * 1234) AS " +
                          std::string(expected_type) + ") END t FROM range(3) t(i) ORDER BY id");
  compare_results(*actual, *expected);
}

TEST_CASE("vortex CPU bind declines UNION roots and nested fields", "[vortex][cpu]")
{
  cpu_fixture f;
  auto kind =
    GENERATE(std::string("root"), std::string("column"), std::string("list"), std::string("array"));
  INFO(kind);
  auto fixture =
    get_project_root() / "test/cpp/integration/data/vortex" / ("union_" + kind + ".vortex");
  REQUIRE(std::filesystem::exists(fixture));
  check_schema_declined(
    f,
    [&] {
      std::filesystem::copy_file(
        fixture, f.path, std::filesystem::copy_options::overwrite_existing);
    },
    kind == "root" ? "requires a struct root" : "unsupported Vortex schema");
}

TEST_CASE("vortex CPU bind declines VARIANT roots and nested fields", "[vortex][cpu]")
{
  cpu_fixture f;
  std::string storage = "{'metadata': ''::BLOB, 'value': ''::BLOB}";
  std::string sql;
  std::string fixture;
  bool root = false;
  SECTION("root") { root = true; }
  SECTION("column") { sql = "SELECT " + storage + " v WHERE false"; }
  SECTION("struct") { fixture = "variant_struct.vortex"; }
  SECTION("list") { fixture = "variant_list.vortex"; }
  SECTION("array") { fixture = "variant_array.vortex"; }
  auto metadata =
    ArrowSchemaMetadata::ArrowCanonicalType("arrow.parquet.variant").SerializeMetadata();
  auto adjust = [&](ArrowSchema& schema) { schema.children[0]->metadata = metadata.get(); };
  check_schema_declined(
    f,
    [&] {
      if (!fixture.empty()) {
        auto path = get_project_root() / "test/cpp/integration/data/vortex" / fixture;
        REQUIRE(std::filesystem::exists(path));
        std::filesystem::copy_file(path, f.path, std::filesystem::copy_options::overwrite_existing);
      } else if (root) {
        write_empty_root(f, "SELECT " + storage + " v", adjust);
      } else {
        f.write(sql, adjust);
      }
    },
    root ? "requires a struct root" : "unsupported Arrow extension 'arrow.parquet.variant'");
}

TEST_CASE("vortex CPU bind declines Date64 values NULLs and overflow", "[vortex][cpu]")
{
  cpu_fixture f;
  std::string sql;
  std::vector<size_t> indices{1};
  SECTION("positive overflow") { sql = "SELECT 0::INTEGER id, 371085174374400000::BIGINT d"; }
  SECTION("negative overflow") { sql = "SELECT 0::INTEGER id, -371085174374400000::BIGINT d"; }
  SECTION("int32 day boundaries")
  {
    sql =
      "SELECT row_number() OVER ()::INTEGER id, d FROM (VALUES "
      "(-185542587273600000::BIGINT), (-185542587187200000), "
      "(185542587014400000), (185542587100800000), (185542587187200000)) t(d)";
  }
  SECTION("valid dates and NULLs")
  {
    sql =
      "SELECT row_number() OVER ()::INTEGER id, d FROM (VALUES "
      "(-86400000::BIGINT), (0), (86400000), (946684800000), (NULL)) t(d)";
  }
  SECTION("nested struct")
  {
    sql     = "SELECT 0::INTEGER id, {'d': 0::BIGINT} s";
    indices = {1, 0};
  }
  SECTION("list")
  {
    sql     = "SELECT 0::INTEGER id, [0::BIGINT, NULL] l";
    indices = {1, 0};
  }
  SECTION("array")
  {
    sql     = "SELECT 0::INTEGER id, [0::BIGINT, NULL]::BIGINT[2] a";
    indices = {1, 0};
  }
  check_schema_declined(
    f,
    [&] {
      f.write(sql, [&](ArrowSchema& schema) {
        auto* field = &schema;
        for (auto index : indices) {
          field = field->children[index];
        }
        field->format = "tdm";
      });
    },
    "Date64 requires a checked conversion to DuckDB DATE");
}

TEST_CASE("vortex CPU bind and deserialize decline exact-duplicate root field names",
          "[vortex][cpu]")
{
  cpu_fixture f;
  auto empty_names = GENERATE(false, true);
  auto fixture     = get_project_root() / "test/cpp/integration/data/vortex" /
                 (empty_names ? "duplicate_root_empty.vortex" : "duplicate_root.vortex");
  REQUIRE(std::filesystem::exists(fixture));
  std::string reason = "Vortex cannot select duplicate root field names: '" +
                       std::string(empty_names ? "" : "a") + "'";
  SECTION("prepare and replacement scan")
  {
    f.path        = fixture.string();
    auto prepared = f.con.Prepare("SELECT * FROM " + f.scan());
    REQUIRE(prepared->HasError());
    INFO(prepared->GetError());
    CHECK(prepared->GetErrorObject().Type() == ExceptionType::NOT_IMPLEMENTED);
    CHECK(prepared->GetError().find(reason) != std::string::npos);
    CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));

    auto replacement = f.con.Query("SELECT * FROM " + sql_literal(f.path));
    REQUIRE(replacement->HasError());
    INFO(replacement->GetError());
    CHECK(replacement->GetErrorType() == ExceptionType::NOT_IMPLEMENTED);
    CHECK(replacement->GetError().find(reason) != std::string::npos);
    CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  }
  SECTION("deserialize after replacing the file")
  {
    f.write("SELECT (i + 1)::INTEGER a, ((i + 1) * 10)::INTEGER a_1 FROM range(4) t(i)");
    auto original = f.plan("a_1 > 15");
    REQUIRE_FALSE(get_scan(*original).bind_data->Cast<vs::bind_data>().filters.empty());
    MemoryStream bytes;
    BinarySerializer::Serialize(*original, bytes);
    bytes.Rewind();
    std::filesystem::copy_file(fixture, f.path, std::filesystem::copy_options::overwrite_existing);
    f.con.BeginTransaction();
    bound_parameter_map_t parameters;
    bool declined = false;
    try {
      BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
    } catch (NotImplementedException const& error) {
      declined = true;
      INFO(error.what());
      CHECK(std::string(error.what()).find(reason) != std::string::npos);
    }
    CHECK(declined);
    f.con.Rollback();
    CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  }
}

TEST_CASE("vortex CPU bind handles struct field names DuckDB or Vortex cannot represent",
          "[vortex][cpu]")
{
  cpu_fixture f;
  std::string sql;
  std::vector<size_t> child_indices;
  bool direct           = false;
  bool mixed_names      = false;
  bool empty_first      = false;
  bool exact_duplicates = false;
  std::string reason    = "duplicate or case-insensitively equal struct field names";
  SECTION("direct struct")
  {
    sql = "SELECT i::INTEGER id, {'a': i::INTEGER, 'b': (i + 100)::INTEGER} s FROM range(3) t(i)";
    child_indices = {1};
    direct        = true;
  }
  SECTION("list of structs")
  {
    sql = "SELECT i::INTEGER id, [{'a': i::INTEGER, 'b': (i + 100)::INTEGER}] l FROM range(3) t(i)";
    child_indices = {1, 0};
  }
  SECTION("list of structs with exact-duplicate names")
  {
    sql = "SELECT i::INTEGER id, [{'a': i::INTEGER, 'b': (i + 100)::INTEGER}] l FROM range(3) t(i)";
    child_indices    = {1, 0};
    exact_duplicates = true;
  }
  SECTION("list of unnamed structs")
  {
    f.write(
      "SELECT i::INTEGER id, [{'a': i::INTEGER, 'b': (i + 100)::INTEGER}] l FROM range(3) t(i)",
      [](ArrowSchema& schema) {
        auto* element              = schema.children[1]->children[0];
        element->children[0]->name = "";
        element->children[1]->name = "";
      });
    auto actual   = query(f.con, "SELECT id, l[1][1], l[1][2] FROM " + f.scan() + " ORDER BY id");
    auto expected = query(f.con, "SELECT id, l[1].a, l[1].b FROM reference ORDER BY id");
    compare_results(*actual, *expected);
    return;
  }
  SECTION("fixed-size array of structs")
  {
    sql =
      "SELECT i::INTEGER id, "
      "[{'a': i::INTEGER, 'b': (i + 100)::INTEGER}, "
      "{'a': i::INTEGER, 'b': (i + 200)::INTEGER}]::STRUCT(a INTEGER, b INTEGER)[2] arr "
      "FROM range(3) t(i)";
    child_indices = {1, 0};
  }
  SECTION("struct at depth two")
  {
    sql =
      "SELECT i::INTEGER id, "
      "{'t': {'a': i::INTEGER, 'b': (i + 100)::INTEGER}, 'u': i::INTEGER} s "
      "FROM range(3) t(i)";
    child_indices = {1, 0};
  }
  SECTION("mixed empty and non-empty field names")
  {
    sql = "SELECT i::INTEGER id, {'a': i::INTEGER, 'b': (i + 100)::INTEGER} s FROM range(3) t(i)";
    child_indices = {1};
    direct        = true;
    mixed_names   = true;
    empty_first   = GENERATE(true, false);
    reason        = "mix empty and non-empty field names";
  }
  SECTION("non-ASCII names remain distinct")
  {
    f.write(
      "SELECT i::INTEGER id, {'é': i::INTEGER, 'É': (i + 100)::INTEGER} s "
      "FROM range(3) t(i)");
    auto prepared = f.con.Prepare("SELECT * FROM " + f.scan());
    REQUIRE_FALSE(prepared->HasError());
    f.compare("*", " ORDER BY id");
    f.compare("id, s.\"é\", s.\"É\"", " WHERE s.\"É\" = 101 ORDER BY id");
    return;
  }
  SECTION("root names are deduplicated")
  {
    f.write("SELECT i::INTEGER id, i::INTEGER X, (i + 100)::INTEGER x_1 FROM range(3) t(i)",
            [](ArrowSchema& schema) { schema.children[2]->name = "x"; });
    auto prepared = f.con.Prepare("SELECT * FROM " + f.scan());
    REQUIRE_FALSE(prepared->HasError());
    f.compare("*", " ORDER BY id");
    f.compare("id, X, x_1", " WHERE x_1 = 101 ORDER BY id");
    return;
  }
  SECTION("single empty root name")
  {
    f.write("SELECT i::INTEGER v0 FROM range(3) t(i)",
            [](ArrowSchema& schema) { schema.children[0]->name = ""; });
    auto prepared = f.con.Prepare("SELECT * FROM " + f.scan());
    REQUIRE_FALSE(prepared->HasError());
    f.compare("*");
    f.compare("v0", " WHERE v0 = 1");
    return;
  }
  f.write(sql, [&](ArrowSchema& schema) {
    auto* nested = &schema;
    for (auto child : child_indices) {
      nested = nested->children[child];
    }
    nested->children[0]->name = mixed_names ? (empty_first ? "" : "x") : "x";
    nested->children[1]->name =
      mixed_names ? (empty_first ? "x" : "") : (exact_duplicates ? "x" : "X");
  });
  auto error = f.con.Prepare("SELECT * FROM " + f.scan());
  REQUIRE(error->HasError());
  INFO(error->GetError());
  CHECK(error->GetErrorObject().Type() == ExceptionType::NOT_IMPLEMENTED);
  CHECK(error->GetError().find(reason) != std::string::npos);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  if (direct) {
    auto replacement = f.con.Query("SELECT * FROM " + sql_literal(f.path));
    REQUIRE(replacement->HasError());
    INFO(replacement->GetError());
    CHECK(replacement->GetErrorType() == ExceptionType::NOT_IMPLEMENTED);
    CHECK(replacement->GetError().find(reason) != std::string::npos);
    CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  }
}

TEST_CASE("vortex CPU bind declines one-field structs over nullable structs", "[vortex][cpu]")
{
  cpu_fixture f;
  std::string expression;
  bool non_nullable_parent = false;
  SECTION("always-valid parent")
  {
    expression = "{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END}";
  }
  SECTION("NULL-bearing parent")
  {
    expression =
      "CASE WHEN i % 5 = 0 THEN NULL ELSE "
      "{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END} END";
  }
  SECTION("three-level chain")
  {
    expression = "{'a': {'b': CASE WHEN i % 2 = 0 THEN NULL ELSE {'c': i::BIGINT} END}}";
  }
  SECTION("nested under a multi-field struct")
  {
    expression =
      "{'w': i::BIGINT, "
      "'y': {'a': CASE WHEN i % 2 = 0 THEN NULL ELSE {'b': i::BIGINT} END}}";
  }
  SECTION("non-nullable parent")
  {
    expression          = "{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END}";
    non_nullable_parent = true;
  }
  f.write("SELECT i::INTEGER id, " + expression + " c FROM range(4096) t(i)",
          [&](ArrowSchema& schema) {
            if (non_nullable_parent) { schema.children[1]->flags &= ~ARROW_FLAG_NULLABLE; }
          });
  auto source = ::vortex::DataSource::open(f.session, {f.path});
  CHECK(source.dtype().fields()[1].dtype.nullable() == !non_nullable_parent);
  for (auto const& scan : {f.scan(), sql_literal(f.path)}) {
    auto error = f.con.Prepare("SELECT * FROM " + scan);
    REQUIRE(error->HasError());
    INFO(error->GetError());
    CHECK(error->GetErrorObject().Type() == ExceptionType::NOT_IMPLEMENTED);
    CHECK(error->GetError().find("one-field structs over nullable structs") != std::string::npos);
    CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  }
}

TEST_CASE("vortex CPU struct schema controls preserve validity", "[vortex][cpu]")
{
  cpu_fixture f;
  std::string expression;
  std::string projection  = "c";
  bool non_nullable_child = false;
  SECTION("sibling field")
  {
    expression =
      "CASE WHEN i % 5 = 0 THEN NULL ELSE "
      "{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END, "
      "'w': i::BIGINT} END";
  }
  SECTION("list of one-field structs over nullable structs")
  {
    expression = "[{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END}]";
  }
  SECTION("array of one-field structs over nullable structs")
  {
    expression =
      "[{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END}]"
      "::STRUCT(y STRUCT(z BIGINT))[1]";
    // Parquet stores fixed-size arrays as lists; restore the reference's SQL type.
    projection = "c::STRUCT(y STRUCT(z BIGINT))[1]";
  }
  SECTION("struct containing a list of one-field structs")
  {
    expression = "{'l': [{'y': CASE WHEN i % 2 = 0 THEN NULL ELSE {'z': i::BIGINT} END}]}";
  }
  SECTION("nullable primitive child")
  {
    expression = "{'y': CASE WHEN i % 3 = 0 THEN NULL ELSE i::BIGINT END}";
  }
  SECTION("nullable list child")
  {
    expression = "{'y': CASE WHEN i % 3 = 0 THEN NULL ELSE [i::BIGINT] END}";
  }
  SECTION("root with one nullable multi-field struct column")
  {
    expression =
      "CASE WHEN i % 5 = 0 THEN NULL ELSE "
      "{'y': CASE WHEN i % 3 = 0 THEN NULL ELSE i::BIGINT END, 'w': i::BIGINT} END";
  }
  SECTION("non-nullable struct child")
  {
    expression         = "{'y': {'z': CASE WHEN i % 3 = 0 THEN NULL ELSE i::BIGINT END}}";
    non_nullable_child = true;
  }
  // A single column also exercises the root exemption in the schema walk.
  f.write("SELECT " + expression + " c FROM range(4096) t(i)", [&](ArrowSchema& schema) {
    if (non_nullable_child) { schema.children[0]->children[0]->flags &= ~ARROW_FLAG_NULLABLE; }
  });
  f.compare(projection);
}

TEST_CASE("vortex CPU bind declines fixed-size list widths outside DuckDB limits", "[vortex][cpu]")
{
  cpu_fixture f;
  auto width = GENERATE(uint32_t{0}, static_cast<uint32_t>(ArrayType::MAX_ARRAY_SIZE + 1));
  INFO(width);
  auto column = ::vortex::dtype::fixed_size_list(::vortex::dtype::int32(), width);
  SECTION("top-level array") {}
  SECTION("array inside a struct") { column = ::vortex::dtype::struct_({{"ar", column}}); }
  SECTION("array inside a list") { column = ::vortex::dtype::list(column); }
  SECTION("array inside a fixed-size list")
  {
    column = ::vortex::dtype::fixed_size_list(column, 1);
  }
  auto dtype  = ::vortex::dtype::struct_({{"c", column}});
  auto writer = ::vortex::Writer::open(f.session, f.path, dtype);
  writer.finish();
  auto error = f.con.Prepare("SELECT * FROM " + f.scan());
  REQUIRE(error->HasError());
  INFO(error->GetError());
  CHECK(error->GetErrorObject().Type() == ExceptionType::NOT_IMPLEMENTED);
  CHECK(error->GetError().find("fixed-size list width") != std::string::npos);
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("vortex CPU width-one arrays support GROUP BY", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT [(i % 3)::INTEGER]::INTEGER[1] ar FROM range(12) t(i)");
  auto result = query(f.con, "SELECT * FROM " + f.scan());
  REQUIRE(result->GetTypes()[0] == LogicalType::ARRAY(LogicalType::INTEGER, 1));
  // Parquet stores fixed-size arrays as lists; restore the reference's SQL type.
  f.compare("ar::INTEGER[1]");
  f.compare("ar::INTEGER[1], count(*)", " GROUP BY ar ORDER BY ar");
}

TEST_CASE("vortex CPU filters use DuckDB selectivity and appear in EXPLAIN", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id, i::INTEGER other FROM range(10000) t(i)");
  auto estimate = [&](std::string const& where) {
    auto plan  = f.plan(where);
    auto& get  = get_scan(*plan);
    auto stats = get.function.cardinality(*f.con.context, get.bind_data.get());
    CHECK(stats->max_cardinality == 10000);
    CHECK(stats->estimated_cardinality == 10000);
    return get.estimated_cardinality;
  };
  CHECK(estimate("id > 2") == 2000);
  CHECK(estimate("id = 2") == 1);
  CHECK(estimate("id > 2 AND other < 8") == 2000);
  auto plan = f.plan("id > 2 AND other IN (3, 5, NULL)");
  auto& get = get_scan(*plan);
  TableFunctionToStringInput input(get.function, get.bind_data.get());
  auto details = get.function.to_string(input);
  std::string rendered;
  for (auto const& entry : details) {
    if (entry.first.find("Vortex Filter") == 0) { rendered += entry.second + "\n"; }
  }
  INFO(rendered);
  CHECK(rendered.find("id") != std::string::npos);
  CHECK(rendered.find("other") != std::string::npos);
  CHECK(rendered.find("IN (3, 5, NULL::INTEGER)") != std::string::npos);
  auto explain =
    query(f.con, "EXPLAIN SELECT * FROM " + f.scan() + " WHERE id > 2 AND other IN (3, 5, NULL)");
  auto text = explain->Collection().GetValue(1, 0).ToString();
  CHECK(text.find("Vortex Filter") != std::string::npos);
  CHECK(text.find("other") != std::string::npos);
  f.compare("*", " WHERE id > 2 AND other IN (3, 5, NULL) ORDER BY id");
}

TEST_CASE("vortex CPU type boundaries survive pushdown copy and serialization", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, "
    "CASE i WHEN 0 THEN 0 WHEN 1 THEN 127 WHEN 2 THEN 128 ELSE 255 END::UTINYINT u8, "
    "CASE i WHEN 0 THEN 0 WHEN 1 THEN 32767 WHEN 2 THEN 32768 ELSE 65535 END::USMALLINT u16, "
    "CASE i WHEN 0 THEN 0 WHEN 1 THEN 2147483647 WHEN 2 THEN 2147483648 ELSE 4294967295 "
    "END::UINTEGER u32, "
    "CASE i WHEN 0 THEN 0 WHEN 1 THEN 9223372036854775807 WHEN 2 THEN 9223372036854775808 "
    "ELSE 18446744073709551615 END::UBIGINT u64, "
    "CASE WHEN i = 4 THEN NULL ELSE i % 2 = 0 END flag, "
    "CASE WHEN i = 4 THEN NULL ELSE ['a', 'b', 'z', '', 'é'][i + 1] END word, "
    "CASE i WHEN 0 THEN '-12345678901234567890123456789012345678' "
    "WHEN 1 THEN '-18446744073709551617' WHEN 2 THEN '18446744073709551617' "
    "WHEN 3 THEN '99999999999999999999999999999999999999' ELSE NULL END::DECIMAL(38,0) wide, "
    "CASE WHEN i = 4 THEN NULL ELSE (i - 3)::DECIMAL(15,2) END price, "
    "CASE WHEN i = 4 THEN NULL ELSE DATE '1960-01-01' + i::INTEGER END ship_day, "
    "CASE WHEN i = 4 THEN NULL ELSE TIMESTAMP '1960-01-01' + to_seconds(i) END ts, "
    "CASE WHEN i = 4 THEN NULL ELSE (TIMESTAMP '1960-01-01' + to_seconds(i))::TIMESTAMP_S END "
    "ts_s, "
    "CASE WHEN i = 4 THEN NULL ELSE (TIMESTAMP '1960-01-01' + to_seconds(i))::TIMESTAMP_MS END "
    "ts_ms, "
    "CASE WHEN i = 4 THEN NULL ELSE (TIMESTAMP '1960-01-01' + to_seconds(i))::TIMESTAMP_NS END "
    "ts_ns "
    "FROM range(5) t(i)");
  for (auto const& where :
       {"u8 >= 128::UTINYINT",
        "u8 IN (0::UTINYINT, 255::UTINYINT, NULL)",
        "u16 = 65535::USMALLINT",
        "u16 < 32768::USMALLINT",
        "u32 > 2147483647::UINTEGER",
        "u32 IN (0::UINTEGER, 4294967295::UINTEGER)",
        "u64 = 18446744073709551615::UBIGINT",
        "u64 > 9223372036854775807::UBIGINT",
        "u64 IN (9223372036854775808::UBIGINT, 18446744073709551615::UBIGINT, NULL)",
        "u64 NOT IN (9223372036854775808::UBIGINT, NULL)",
        "flag = true",
        "flag <> false",
        "flag IN (true, NULL)",
        "word >= 'b'",
        "word < 'z'",
        "word BETWEEN 'a' AND 'z'",
        "price < -1::DECIMAL(15,2)",
        "wide = -18446744073709551617::DECIMAL(38,0)",
        "wide > 18446744073709551616::DECIMAL(38,0)",
        "wide IN (-18446744073709551617::DECIMAL(38,0), 18446744073709551617::DECIMAL(38,0), NULL)",
        "wide NOT IN (-18446744073709551617::DECIMAL(38,0), NULL)",
        "ts <> '1960-01-01 00:00:02'::TIMESTAMP",
        "ts_s IN ('1960-01-01 00:00:01'::TIMESTAMP_S, NULL)",
        "ts_ms >= '1960-01-01 00:00:02'::TIMESTAMP_MS",
        "ts_ns NOT IN ('1960-01-01 00:00:01'::TIMESTAMP_NS, NULL)"}) {
    check_roundtrips(f, where);
  }
  for (auto const& where : {"ship_day = 'infinity'::DATE",
                            "ship_day <> '-infinity'::DATE",
                            "ts = 'infinity'::TIMESTAMP",
                            "ts_s <> '-infinity'::TIMESTAMP_S",
                            "ts_ms IN ('infinity'::TIMESTAMP_MS)",
                            "ts_ns = 'infinity'::TIMESTAMP_NS"}) {
    check_roundtrips(f, where, false);
  }
}

TEST_CASE("vortex CPU flat unnamed structs preserve parent and child NULLs", "[vortex][cpu]")
{
  cpu_fixture f;
  f.path = (get_project_root() / "test/cpp/integration/data/vortex/unnamed_struct.vortex").string();
  query(f.con,
        "CREATE VIEW reference AS SELECT * FROM (VALUES "
        "(0, row(10,100)), (1, row(NULL::INTEGER,200)), "
        "(2, NULL), (3, row(40,400))) t(id,s)");
  for (auto const& scan : {f.scan(), sql_literal(f.path)}) {
    auto actual = query(f.con, "SELECT id, s, s IS NULL, s[1], s[2] FROM " + scan + " ORDER BY id");
    auto expected = query(f.con, "SELECT id, s, s IS NULL, s[1], s[2] FROM reference ORDER BY id");
    compare_results(*actual, *expected);
  }
  check_roundtrips(f, "s IS NULL", false);
  check_roundtrips(f, "s IS NOT NULL", false);
}

TEST_CASE("vortex CPU reads flat i128 storage for small decimals", "[vortex][cpu][decimal_i128]")
{
  cpu_fixture f;
  f.path = (get_project_root() / "test/cpp/integration/data/vortex/decimal_i128.vortex").string();
  query(f.con,
        "CREATE VIEW reference AS SELECT id::INTEGER id, d9::DECIMAL(9,2) d9, "
        "d15::DECIMAL(15,2) d15 FROM (VALUES "
        "(0, '0.00', '0.00'), (1, '9999999.99', '9999999999999.99'), "
        "(2, '-9999999.99', '-9999999999999.99'), (3, NULL, NULL), "
        "(4, '123.45', '123.45'), (5, '-67.89', '-67.89')) t(id,d9,d15)");
  for (auto const* where : {"", " WHERE id >= 2"}) {
    auto actual   = query(f.con, "SELECT * FROM " + f.scan() + where + " ORDER BY id");
    auto expected = query(f.con, "SELECT * FROM reference" + std::string(where) + " ORDER BY id");
    compare_results(*actual, *expected);
  }
}

TEST_CASE("vortex CPU encoded pushdown preserves Dict RunEnd Sparse and Constant NULLs",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.path =
    (get_project_root() / "test/cpp/integration/data/vortex/encoded_pushdown.vortex").string();
  query(f.con,
        "CREATE TABLE reference AS SELECT i::INTEGER id, "
        "CASE WHEN i % 7 = 0 OR i % 4 = 2 THEN NULL ELSE (i % 4)::INTEGER END dict, "
        "CASE WHEN (i // 100) % 5 = 0 THEN NULL ELSE ((i // 100) % 9)::INTEGER END runs, "
        "CASE WHEN i % 97 = 0 THEN (i % 13)::INTEGER ELSE NULL END sparse, "
        "42::INTEGER constant, NULL::INTEGER null_constant FROM range(30000) t(i)");
  auto actual   = query(f.con, "SELECT * FROM " + f.scan() + " ORDER BY id");
  auto expected = query(f.con, "SELECT * FROM reference ORDER BY id");
  compare_results(*actual, *expected);
  for (auto const& where : {"dict = 1",
                            "dict IN (1, 3, NULL)",
                            "dict NOT IN (1, NULL)",
                            "dict IS NULL",
                            "runs BETWEEN 2 AND 6",
                            "NOT (runs = 3)",
                            "runs IS NULL",
                            "sparse = 5",
                            "sparse IS NOT NULL",
                            "constant = 42",
                            "null_constant IS NULL",
                            "dict = 1 OR runs = 4",
                            "id > 2048 AND sparse IS NOT NULL"}) {
    check_roundtrips(f, where);
  }
}

TEST_CASE("vortex CPU push_filters keeps validation failures as residuals", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(8) t(i)");
  auto plan = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get = get_scan(*plan);
  auto data = get.bind_data->Copy();
  // The planner still sees INTEGER, while Vortex validation sees UTF8.
  // This exercises the catch without removing the non-nullable IN guard.
  data->Cast<vs::bind_data>().dtype = ::vortex::dtype::struct_({{"id", ::vortex::dtype::utf8()}});
  vector<unique_ptr<Expression>> residuals;
  residuals.push_back(BoundComparisonExpression::Create(
    ExpressionType::COMPARE_EQUAL,
    make_uniq<BoundColumnRefExpression>(LogicalType::INTEGER,
                                        ColumnBinding(get.table_index, ProjectionIndex(0))),
    make_uniq<BoundConstantExpression>(Value::INTEGER(4))));
  REQUIRE(vs::translate_filter(get, data->Cast<vs::bind_data>(), *residuals.front()));
  // Match the optimizer callback's active query transaction.
  f.con.BeginTransaction();
  get.function.pushdown_complex_filter(*f.con.context, get, data.get(), residuals);
  f.con.Commit();
  REQUIRE(residuals.size() == 1);
  CHECK(data->Cast<vs::bind_data>().filters.empty());
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("vortex CPU allowed_paths checks input canonical paths and prepared execution",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT 42::INTEGER id");
  auto denied = f.dir.directory + "/denied.vortex";
  auto alias  = f.dir.directory + "/alias.vortex";
  std::filesystem::copy_file(f.path, denied);
  std::filesystem::create_symlink(f.path, alias);
  query(f.con, "PREPARE allowed AS SELECT * FROM " + f.scan());
  query(f.con, "PREPARE denied AS SELECT * FROM sirius_read_vortex(" + sql_literal(denied) + ")");
  query(f.con, "SET allowed_paths = [" + sql_literal(f.path) + ", " + sql_literal(alias) + "]");
  query(f.con, "SET enable_external_access = false");
  CHECK(query(f.con, "SELECT * FROM " + sql_literal(alias))->Collection().GetValue(0, 0) ==
        Value::INTEGER(42));
  std::filesystem::remove(alias);
  std::filesystem::create_symlink(denied, alias);
  for (auto const& scan : {f.scan(),
                           sql_literal(f.path),
                           "sirius_read_vortex(" + sql_literal("file://" + f.path) + ")"}) {
    CHECK(query(f.con, "SELECT * FROM " + scan)->Collection().GetValue(0, 0) == Value::INTEGER(42));
  }
  CHECK(query(f.con, "EXECUTE allowed")->Collection().GetValue(0, 0) == Value::INTEGER(42));
  for (auto const& sql : {"SELECT * FROM sirius_read_vortex(" + sql_literal(denied) + ")",
                          "SELECT * FROM " + sql_literal(denied),
                          "SELECT * FROM sirius_read_vortex(" + sql_literal(alias) + ")",
                          "SELECT * FROM " + sql_literal(alias),
                          std::string("EXECUTE denied")}) {
    INFO(sql);
    auto result = f.con.Query(sql);
    REQUIRE(result->HasError());
    CHECK(result->GetErrorType() == ExceptionType::PERMISSION);
  }
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("vortex CPU classifies corrupt files and rejects virtual row IDs", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(32) t(i)");
  auto original = f.plan("id > 1");
  auto& get     = get_scan(*original);
  SECTION("bind and deserialize")
  {
    MemoryStream bytes;
    BinarySerializer::Serialize(*original, bytes);
    bytes.Rewind();
    std::ofstream(f.path, std::ios::trunc) << "not a Vortex file";
    auto error = f.con.Query("SELECT * FROM " + f.scan());
    REQUIRE(error->HasError());
    CHECK(error->GetErrorType() == ExceptionType::IO);
    f.con.BeginTransaction();
    bound_parameter_map_t parameters;
    REQUIRE_THROWS_AS(
      BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters),
      IOException);
    f.con.Rollback();
  }
  SECTION("init")
  {
    auto& data                  = get.bind_data->Cast<vs::bind_data>();
    data.dtype                  = ::vortex::dtype::struct_({{"id", ::vortex::dtype::utf8()}});
    data.filters.front().values = {Value::DATE(date_t(0))};
    vector<idx_t> projection;
    TableFunctionInitInput init(get.bind_data.get(), vector<column_t>{0}, projection, nullptr);
    REQUIRE_THROWS_AS(get.function.init_global(*f.con.context, init), IOException);
  }
  SECTION("next chunk")
  {
    std::filesystem::copy_file(
      get_project_root() / "test/cpp/integration/data/vortex/encoded_pushdown.vortex",
      f.path,
      std::filesystem::copy_options::overwrite_existing);
    auto plan  = f.con.ExtractPlan("SELECT * FROM " + f.scan());
    auto& scan = get_scan(*plan);
    vector<idx_t> projection;
    TableFunctionInitInput init(
      scan.bind_data.get(), vector<column_t>{0, 1, 2, 3, 4, 5}, projection, nullptr);
    auto state = scan.function.init_global(*f.con.context, init);
    std::filesystem::resize_file(f.path, 0);
    TableFunctionInput input(scan.bind_data.get(), nullptr, state.get());
    DataChunk result;
    result.Initialize(*f.con.context, scan.returned_types);
    REQUIRE_THROWS_AS(scan.function.function(*f.con.context, input, result), IOException);
  }
  SECTION("virtual row ID")
  {
    vector<idx_t> projection;
    TableFunctionInitInput init(
      get.bind_data.get(), vector<column_t>{COLUMN_IDENTIFIER_ROW_ID}, projection, nullptr);
    REQUIRE_THROWS_AS(get.function.init_global(*f.con.context, init), InternalException);
  }
  CHECK(query(f.con, "SELECT 42")->Collection().GetValue(0, 0) == Value::INTEGER(42));
}

TEST_CASE("Vortex admission and aggregate planning read unfiltered footer statistics",
          "[vortex][cpu][vortex_statistics]")
{
  cpu_fixture f;
  f.write(
    "SELECT (i - 19)::INTEGER k, DATE '2000-01-01' + (i * 2)::INTEGER d, "
    "'constant'::VARCHAR label FROM range(50) t(i)");
  auto plan        = f.plan("k >= 25");
  auto& get        = get_scan(*plan);
  auto const& bind = get.bind_data->Cast<vs::bind_data>();
  auto rows        = sirius::planner::detail::table_function_row_count(
    *f.con.context, get.function, get.bind_data.get());
  CHECK(rows == 50);
  CHECK(vs::integer_value_span(bind, 0) == 50);
  CHECK(vs::integer_value_span(bind, 1) == 99);
  CHECK_FALSE(vs::integer_value_span(bind, 2));
  auto length = sirius::planner::detail::table_function_max_string_bytes(
    *f.con.context, get.function, get.bind_data.get(), 2);
  auto stats = get.function.statistics(*f.con.context, get.bind_data.get(), 2);
  REQUIRE(stats);
  if (StringStats::HasMaxStringLength(*stats)) {
    CHECK(length == 8);
  } else {
    CHECK_FALSE(length);
  }
}

TEST_CASE("vortex GPU column admission is CPU-only and ignores unread CPU-only columns",
          "[integration][vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write("SELECT i::INTEGER id, 'payload'::BLOB bytes FROM range(17) t(i)");
  auto plan     = fixture.plan("TRUE");
  auto& data    = get_scan(*plan).bind_data->Cast<vs::bind_data>();
  auto admitted = sirius::op::scan::vortex_gpu_scan_types(data, {ColumnIndex(0)});
  REQUIRE(admitted.size() == 2);
  CHECK(admitted[0].id() == sirius::type_id::INTEGER);
  CHECK(admitted[1].id() == sirius::type_id::SQLNULL);
  CHECK_THROWS_AS(sirius::op::scan::vortex_gpu_scan_types(data, {ColumnIndex(1)}),
                  NotImplementedException);
  // Host-only pruning columns do not need a cuDF carrier. A retained
  // DuckDB predicate includes its column in column_ids and must still decline.
  data.filters.push_back({ExpressionType::OPERATOR_IS_NOT_NULL, 1, {}, {}});
  CHECK_NOTHROW(sirius::op::scan::vortex_gpu_scan_types(data, {ColumnIndex(0)}));
  CHECK_THROWS_AS(sirius::op::scan::vortex_gpu_scan_types(data, {ColumnIndex(0), ColumnIndex(1)}),
                  NotImplementedException);
}

namespace {
std::unique_ptr<sirius::op::scan::vortex_ingestible_table_info> gpu_scan_info(LogicalGet& get)
{
  auto info = std::make_unique<sirius::op::scan::vortex_ingestible_table_info>();
  auto bind = get.bind_data->Copy();
  info->bind.reset(static_cast<vs::bind_data*>(bind.release()));
  // Metadata sizing tests do not open an I/O context or decode split payloads.
  info->bind->reader_mode = vs::io_mode::native_per_split;
  info->column_ids        = get.GetColumnIds();
  for (auto index : get.projection_ids) {
    info->projection_ids.push_back(index.GetIndex());
  }
  info->output_arity =
    get.projection_ids.empty() ? get.GetColumnIds().size() : get.projection_ids.size();
  info->table_filters = get.table_filters.Copy();
  return info;
}
std::unique_ptr<sirius::op::scan::vortex_ingestible_table_info> gpu_scan_info(
  cpu_fixture& fixture, std::string const& sql)
{
  auto plan     = fixture.con.ExtractPlan(sql);
  auto info     = gpu_scan_info(get_scan(*plan));
  info->context = fixture.con.context.get();
  return info;
}
}  // namespace

TEST_CASE("vortex GPU recursively declines unsafe nested carriers", "[vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write(
    "SELECT i::INTEGER id, ['a','b']::VARCHAR[2] strings, "
    "[1.23,4.56]::DECIMAL(4,2)[2] decimals, "
    "{'a': [1,2]::INTEGER[2]} struct_array, "
    "[1.23::DECIMAL(4,2)] list_decimal, "
    "{'a': 1.23::DECIMAL(4,2), 'b': i::INTEGER} struct_decimal, "
    "{'t': TIMESTAMPTZ '2020-01-01 00:00:00+00'} struct_tz "
    "FROM range(5) t(i)");
  for (auto const* column :
       {"strings", "decimals", "struct_array", "list_decimal", "struct_decimal", "struct_tz"}) {
    INFO(column);
    auto info = gpu_scan_info(fixture, "SELECT " + std::string(column) + " FROM " + fixture.scan());
    CHECK_THROWS_AS(sirius::op::scan::make_ingestible(std::move(info)), NotImplementedException);
  }
  CHECK_NOTHROW(
    sirius::op::scan::make_ingestible(gpu_scan_info(fixture, "SELECT id FROM " + fixture.scan())));
}

TEST_CASE("vortex GPU COUNT skips a TIMESTAMPTZ first column", "[vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write("SELECT TIMESTAMPTZ '2020-01-01 00:00:00+00' tz, i::INTEGER id FROM range(5) t(i)");
  auto info = gpu_scan_info(fixture, "SELECT COUNT(*) FROM " + fixture.scan());
  REQUIRE(info->column_ids.size() == 1);
  CHECK(info->column_ids[0].IsEmptyColumn());
  CHECK(query(fixture.con, "SELECT COUNT(*) FROM " + fixture.scan())->Collection().GetValue(0, 0) ==
        Value::BIGINT(5));
  auto types = sirius::op::scan::vortex_gpu_scan_types(*info->bind, info->column_ids);
  REQUIRE(types.size() == 2);
  CHECK(types[0].id() == sirius::type_id::SQLNULL);
  CHECK(types[1].id() == sirius::type_id::INTEGER);
  CHECK_NOTHROW(sirius::op::scan::make_ingestible(std::move(info)));
}

TEST_CASE("vortex GPU declines pushed predicates on nested columns", "[vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write(
    "SELECT i::INTEGER id, "
    "CASE WHEN i%3=0 THEN NULL ELSE [i::INTEGER, i::INTEGER+1] END li, "
    "(CASE WHEN i%3=0 THEN NULL ELSE [i::INTEGER, i::INTEGER+1] END)::INTEGER[2] ar "
    "FROM range(9) t(i)");
  for (auto const* predicate :
       {"li IS NULL", "li IS NOT NULL", "ar IS NOT NULL", "li IS NOT NULL AND id>2"}) {
    INFO(predicate);
    auto info = gpu_scan_info(fixture, "SELECT id FROM " + fixture.scan() + " WHERE " + predicate);
    REQUIRE_FALSE(info->bind->filters.empty());
    CHECK_THROWS_AS(sirius::op::scan::make_ingestible(std::move(info)), NotImplementedException);
  }
}

TEST_CASE("vortex GPU sessions select sparse device IDs immutably", "[vortex][cpu][vortex_device]")
{
  namespace scan = sirius::op::scan;
  using cucascade::memory::Tier;
  using sirius::vortex_scan::device_sessions;
  using sirius::vortex_scan::select_device_session;
  // CPU sessions are opaque routing tokens only; this test never passes them to CUDA.
  auto three    = std::make_shared<const ::vortex::Session>();
  auto seven    = std::make_shared<const ::vortex::Session>();
  auto sessions = std::make_shared<const device_sessions>(device_sessions{{7, seven}, {3, three}});
  device_sessions reversed{{3, three}, {7, seven}};
  std::array<int, 2> ids{7, 3};
  CHECK_NOTHROW(scan::check_vortex_gpu_devices(*sessions, ids));
  CHECK_NOTHROW(scan::check_vortex_gpu_devices(reversed, ids));
  CHECK(select_device_session(*sessions, Tier::GPU, 3) == three);
  CHECK(select_device_session(*sessions, Tier::GPU, 7) == seven);
  CHECK(three != seven);
  for (auto const id : {0, 1, -1, 8}) {
    CHECK_THROWS_AS(select_device_session(*sessions, Tier::GPU, id), NotImplementedException);
    std::array<int, 2> missing{3, id};
    CHECK_THROWS_AS(scan::check_vortex_gpu_devices(*sessions, missing), NotImplementedException);
  }
  CHECK_THROWS_AS(select_device_session(*sessions, Tier::HOST, 3), NotImplementedException);
  CHECK_THROWS_AS(select_device_session(*sessions, Tier::DISK, 7), NotImplementedException);
  CHECK_THROWS_AS(scan::check_vortex_gpu_devices(*sessions, {}), NotImplementedException);
  CHECK_THROWS_AS(select_device_session(device_sessions{{3, nullptr}}, Tier::GPU, 3),
                  NotImplementedException);
  std::array<std::future<bool>, 4> jobs;
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    jobs[i] = std::async(std::launch::async, [sessions, three, seven, i] {
      auto const id       = i % 2 == 0 ? 3 : 7;
      auto const expected = id == 3 ? three : seven;
      for (int repeat = 0; repeat < 1000; ++repeat) {
        if (select_device_session(*sessions, Tier::GPU, id) != expected) { return false; }
      }
      return sessions->size() == 2;
    });
  }
  for (auto& job : jobs) {
    CHECK(job.get());
  }
  auto retained                                   = select_device_session(*sessions, Tier::GPU, 7);
  std::weak_ptr<const ::vortex::Session> lifetime = seven;
  reversed.clear();
  sessions.reset();
  seven.reset();
  CHECK(lifetime.lock() == retained);
  retained.reset();
  CHECK(lifetime.expired());
}

TEST_CASE("vortex GPU COUNT chooses the narrowest fixed-width carrier", "[vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write(
    "SELECT 'wide-string'::VARCHAR row_label, i::BIGINT big, i::INTEGER id, "
    "(i%2)::UTINYINT tiny FROM range(5) t(i)");
  auto info  = gpu_scan_info(fixture, "SELECT COUNT(*) FROM " + fixture.scan());
  auto types = sirius::op::scan::vortex_gpu_scan_types(*info->bind, info->column_ids);
  REQUIRE(types.size() == 4);
  CHECK(types[0].id() == sirius::type_id::SQLNULL);
  CHECK(types[1].id() == sirius::type_id::SQLNULL);
  CHECK(types[2].id() == sirius::type_id::SQLNULL);
  CHECK(types[3].id() == sirius::type_id::UTINYINT);
  auto ingestible = sirius::op::scan::make_ingestible(std::move(info));
  CHECK(ingestible->materialized_column_order() == std::vector<std::size_t>{3});
  auto provider  = ingestible->next_split_provider({});
  auto coalescer = ingestible->create_batch_coalescer();
  auto splits    = coalescer->push(provider({}));
  REQUIRE(splits.size() == 1);
  CHECK(dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*splits[0]).row_end == 5);
}

TEST_CASE("vortex GPU coalescer bounds task count under tiny byte budgets", "[vortex][cpu]")
{
  cpu_fixture fixture;
  fixture.write("SELECT i::INTEGER id FROM range(513) t(i)");
  auto info                    = gpu_scan_info(fixture, "SELECT id FROM " + fixture.scan());
  info->approximate_batch_size = 1;
  auto ingestible              = sirius::op::scan::make_ingestible(std::move(info));
  auto provider                = ingestible->next_split_provider({});
  auto coalescer               = ingestible->create_batch_coalescer();
  auto splits                  = coalescer->push(provider({}));
  REQUIRE(splits.size() == 3);
  uint64_t next = 0;
  for (auto const& metadata : splits) {
    auto const& split = dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*metadata);
    CHECK(split.row_begin == next);
    CHECK(split.row_end - split.row_begin == std::min<uint64_t>(256, 513 - next));
    next = split.row_end;
  }
  CHECK(next == 513);
  CHECK(coalescer->flush().empty());
}

TEST_CASE("vortex split ends pack layout blocks within the hard capacity",
          "[vortex][cpu][vortex_array_sizing][vortex_device_source]")
{
  using sirius::op::scan::vortex_split_end;
  constexpr uint64_t unlimited = std::numeric_limits<int32_t>::max() - 1;
  std::vector<uint64_t> const blocks{0, 4096, 8192, 10001};
  // Without boundaries the soft budget applies.
  CHECK(vortex_split_end(0, 10001, 5000, unlimited, {}) == 5000);
  // Whole blocks up to the budget; at least one block below it.
  CHECK(vortex_split_end(0, 10001, 5000, unlimited, blocks) == 4096);
  CHECK(vortex_split_end(0, 10001, 1000, unlimited, blocks) == 4096);
  CHECK(vortex_split_end(0, 10001, 9000, unlimited, blocks) == 8192);
  CHECK(vortex_split_end(8192, 10001, 100, unlimited, blocks) == 10001);
  // The exclusive limit always wins.
  CHECK(vortex_split_end(4096, 9000, 100, unlimited, blocks) == 8192);
  CHECK(vortex_split_end(8192, 9000, 100, unlimited, blocks) == 9000);
  // Common boundaries of 4- and 6-row blocks are 0/12: the hard capacity cuts the interval.
  std::vector<uint64_t> const common{0, 12};
  CHECK(vortex_split_end(0, 12, 100, 8, common) == 8);
  CHECK(vortex_split_end(8, 12, 100, 8, common) == 12);

  // A 4,194,304-row block of INTEGER[1024] has 2^32 children: never one split.
  constexpr uint64_t block = uint64_t{1} << 22;
  constexpr uint64_t hard  = std::numeric_limits<int32_t>::max() / 1024;
  std::vector<uint64_t> const huge{0, block, 2 * block};
  uint64_t next      = 0;
  std::size_t splits = 0;
  while (next < 2 * block) {
    auto end = vortex_split_end(next, 2 * block, 1u << 30, hard, huge);
    REQUIRE(end > next);
    CHECK(end - next <= hard);
    CHECK((end - next) * 1024 <= uint64_t(std::numeric_limits<int32_t>::max()));
    next = end;
    ++splits;
  }
  CHECK(next == 2 * block);
  CHECK(splits == 6);  // 2,097,151 + 2,097,151 + 2 per block

  std::vector<uint64_t> const four_and_tail{0, 4096, 8192, 12288, 16384, 16401};
  for (auto count : {1u, 2u, 4u}) {
    CHECK(vortex_split_end(0, 16401, count * 4096, unlimited, four_and_tail) == count * 4096);
    CHECK(vortex_split_end(16384, 16401, count * 4096, unlimited, four_and_tail) == 16401);
  }
  CHECK(vortex_split_end(0, 16401, 16384, 8192, four_and_tail) == 8192);
}

TEST_CASE("vortex unpinned splits isolate large blocks after small blocks",
          "[vortex][cpu][vortex_split_sizing]")
{
  using sirius::op::scan::vortex_split_end;
  std::vector<uint64_t> const mixed{0, 500'000, 16'500'000, 32'500'000};
  for (size_t i = 1; i < mixed.size(); ++i) {
    CHECK(vortex_split_end(mixed[i - 1], mixed.back(), mixed.back(), mixed.back(), mixed) ==
          mixed[i]);
  }

  // Two sub-threshold blocks coalesce, but the million-row block stands alone.
  std::vector<uint64_t> const exact{0, 1, 1'000'000, 2'000'000, 2'000'001};
  auto split_end = [&](uint64_t begin) {
    return vortex_split_end(begin, exact.back(), exact.back(), exact.back(), exact);
  };
  CHECK(split_end(0) == 1'000'000);
  CHECK(split_end(1'000'000) == 2'000'000);
  CHECK(split_end(2'000'000) == exact.back());
}

TEST_CASE("vortex GPU coalescer bounds ARRAY children and estimates their bytes",
          "[vortex][cpu][vortex_array_sizing]")
{
  struct array_case {
    std::string child_type;
    uint64_t array_size;
    std::size_t child_bytes;
  };
  struct sizing_case {
    std::vector<array_case> arrays;
    std::size_t budget;
    uint64_t total_rows;
    std::size_t row_bytes;
    uint64_t rows_per_split;
  };
  constexpr auto budget       = std::size_t{5} << 30;
  constexpr uint64_t size_max = std::numeric_limits<int32_t>::max();
  for (auto const& sizing :
       {sizing_case{{{"FLOAT", 768, 4}}, budget, 100'000'000, 3077, budget / 3077},
        sizing_case{{{"UTINYINT", 1024, 1}}, budget, 100'000'000, 1029, size_max / 1024},
        sizing_case{{{"UTINYINT", 1, 1}}, std::size_t{13} << 30, size_max + 1, 6, size_max - 1},
        sizing_case{
          {{"FLOAT", 768, 4}, {"UTINYINT", 1024, 1}}, budget, 100'000'000, 4106, budget / 4106},
        sizing_case{{{"FLOAT", 768, 4}, {"UTINYINT", 1024, 1}},
                    std::size_t{13} << 30,
                    100'000'000,
                    4106,
                    size_max / 1024},
        sizing_case{{{"UTINYINT", 100'000, 1}}, 1, 513, 100'005, 256}}) {
    INFO(sizing.row_bytes);
    INFO(sizing.budget);
    cpu_fixture fixture;
    std::string columns;
    std::string projection;
    for (std::size_t id = 0; id < sizing.arrays.size(); ++id) {
      auto const& array = sizing.arrays[id];
      auto size         = std::to_string(array.array_size);
      auto name         = "ar" + std::to_string(id);
      if (id) {
        columns += ", ";
        projection += ", ";
      }
      columns += "list_transform(range(" + size + "), lambda x: (x%251)::" + array.child_type +
                 ")::" + array.child_type + "[" + size + "] " + name;
      projection += name;
    }
    fixture.write("SELECT " + columns + " FROM range(3)");
    std::vector<std::string> projections{projection};
    if (sizing.arrays.size() == 2) { projections.push_back("ar1, ar0"); }
    for (auto const& projected : projections) {
      INFO(projected);
      auto info = gpu_scan_info(fixture, "SELECT " + projected + " FROM " + fixture.scan());
      info->approximate_batch_size = sizing.budget;
      auto ingestible              = sirius::op::scan::make_ingestible(std::move(info));
      auto provider                = ingestible->next_split_provider({});
      auto metadata                = provider({});
      auto const& source = dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*metadata);
      CHECK(source.row_bytes == sizing.row_bytes);
      auto coalescer = ingestible->create_batch_coalescer();
      auto splits    = coalescer->push(std::make_unique<sirius::op::scan::vortex_scan_info>(
        fixture.path, 0, sizing.total_rows, source.row_bytes));
      REQUIRE(splits.size() ==
              (sizing.total_rows + sizing.rows_per_split - 1) / sizing.rows_per_split);
      uint64_t next = 0;
      for (auto const& split_metadata : splits) {
        auto const& split =
          dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*split_metadata);
        auto rows = split.row_end - split.row_begin;
        CHECK(split.row_begin == next);
        CHECK(rows > 0);
        CHECK(rows == std::min<uint64_t>(sizing.rows_per_split, sizing.total_rows - next));
        CHECK(rows + 1 <= size_max);
        CHECK(split.estimated_bytes() == rows * sizing.row_bytes);
        for (auto const& array : sizing.arrays) {
          CHECK(rows * array.array_size <= size_max);
          CHECK(split.estimated_bytes() >= rows * array.array_size * array.child_bytes);
        }
        next = split.row_end;
      }
      CHECK(next == sizing.total_rows);
      CHECK(coalescer->flush().empty());
    }
  }
}

TEST_CASE("vortex GPU coalescer reserves a terminal offset for every split",
          "[vortex][cpu][vortex_offset_sizing]")
{
  cpu_fixture fixture;
  fixture.write("SELECT i::INTEGER id, 'row' row_label, [i::INTEGER] li FROM range(3) t(i)");
  constexpr uint64_t size_max   = std::numeric_limits<int32_t>::max();
  constexpr uint64_t total_rows = size_max + 1;
  for (auto const* projection : {"id", "row_label", "li"}) {
    INFO(projection);
    auto info =
      gpu_scan_info(fixture, "SELECT " + std::string(projection) + " FROM " + fixture.scan());
    info->approximate_batch_size = std::size_t{80} << 30;
    auto ingestible              = sirius::op::scan::make_ingestible(std::move(info));
    auto provider                = ingestible->next_split_provider({});
    auto metadata                = provider({});
    auto const& source = dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*metadata);
    auto coalescer     = ingestible->create_batch_coalescer();
    auto splits        = coalescer->push(std::make_unique<sirius::op::scan::vortex_scan_info>(
      fixture.path, 0, total_rows, source.row_bytes));
    REQUIRE(splits.size() == 2);
    uint64_t next = 0;
    for (auto const& split_metadata : splits) {
      auto const& split = dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*split_metadata);
      auto rows         = split.row_end - split.row_begin;
      CHECK(split.row_begin == next);
      CHECK(rows == std::min<uint64_t>(size_max - 1, total_rows - next));
      CHECK(rows + 1 <= size_max);
      next = split.row_end;
    }
    CHECK(next == total_rows);
    CHECK(coalescer->flush().empty());
  }
}

TEST_CASE("vortex GPU coalescer preserves TPC-H split sizing", "[vortex][cpu][vortex_split_sizing]")
{
  cpu_fixture fixture;
  fixture.write(
    "SELECT i::INTEGER l_orderkey, i::BIGINT l_partkey, "
    "i::DECIMAL(15,2) l_quantity, i::DECIMAL(15,2) l_discount, "
    "DATE '1995-01-01' l_shipdate, 'R' l_returnflag FROM range(3) t(i)");
  // Per-row estimates and split boundaries from the original scalar/string sizer.
  for (auto const& [projection, row_bytes] : {std::pair{"l_orderkey", 5},
                                              std::pair{"l_quantity, l_discount", 18},
                                              std::pair{"l_shipdate, l_returnflag", 38},
                                              std::pair{"l_returnflag", 33},
                                              std::pair{"*", 70}}) {
    INFO(projection);
    for (std::size_t budget : {std::size_t{512} << 20,
                               std::size_t{576} << 20,
                               std::size_t{800} << 20,
                               std::size_t{5} << 30}) {
      INFO(budget);
      auto info =
        gpu_scan_info(fixture, "SELECT " + std::string(projection) + " FROM " + fixture.scan());
      info->approximate_batch_size = budget;
      auto ingestible              = sirius::op::scan::make_ingestible(std::move(info));
      auto provider                = ingestible->next_split_provider({});
      auto metadata                = provider({});
      auto const& source = dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*metadata);
      CHECK(source.row_bytes == row_bytes);
      auto coalescer                = ingestible->create_batch_coalescer();
      constexpr uint64_t total_rows = 100'000'000;
      auto splits = coalescer->push(std::make_unique<sirius::op::scan::vortex_scan_info>(
        fixture.path, 0, total_rows, source.row_bytes));
      auto const rows_per_split = budget / row_bytes;
      REQUIRE(splits.size() == (total_rows + rows_per_split - 1) / rows_per_split);
      uint64_t next = 0;
      for (auto const& split_metadata : splits) {
        auto const& split =
          dynamic_cast<sirius::op::scan::vortex_scan_info const&>(*split_metadata);
        auto const end = next + std::min<uint64_t>(rows_per_split, total_rows - next);
        CHECK(split.row_begin == next);
        CHECK(split.row_end == end);
        CHECK(split.estimated_bytes() == (end - next) * row_bytes);
        next = end;
      }
      CHECK(next == total_rows);
    }
  }
}

TEST_CASE("vortex LIST concatenation capacity checks use only host metadata",
          "[vortex][cpu][vortex_list_capacity]")
{
  using sirius::op::scan::check_vortex_concat_capacity;
  auto const max = std::numeric_limits<cudf::size_type>::max();
  // Metadata-only views: this sentinel is never read as a buffer. No CUDA
  // allocation is needed to exercise billion-element concatenation shapes.
  static int32_t sentinel = 0;
  auto values             = [](cudf::size_type count) {
    return cudf::column_view{cudf::data_type{cudf::type_id::INT32}, count, &sentinel, nullptr, 0};
  };
  auto list = [&](cudf::size_type rows, cudf::column_view child) {
    return cudf::column_view{cudf::data_type{cudf::type_id::LIST},
                             rows,
                             nullptr,
                             nullptr,
                             0,
                             0,
                             {values(rows + 1), child}};
  };
  auto check = [&](cudf::column_view a, cudf::column_view b) {
    std::array batches{cudf::table_view{{a}}, cudf::table_view{{b}}};
    check_vortex_concat_capacity(batches);
  };
  auto rejects = [&](cudf::column_view a, cudf::column_view b, std::string const& reason) {
    REQUIRE_THROWS_AS(check(a, b), NotImplementedException);
    CHECK_THROWS_WITH(check(a, b),
                      Catch::Matchers::ContainsSubstring(reason) &&
                        Catch::Matchers::ContainsSubstring("requires CPU execution"));
  };
  SECTION("LIST child counts include every batch, with the exact limit admitted")
  {
    CHECK_NOTHROW(check(list(1, values(max - 1)), list(1, values(1))));
    rejects(list(1, values(max - 1)), list(1, values(2)), "child element count");
  }
  SECTION("LIST offsets reserve exactly one terminal entry per output")
  {
    CHECK_NOTHROW(check(list(max - 2, values(0)), list(1, values(0))));
    rejects(list(max - 2, values(0)), list(2, values(0)), "offsets (rows + 1)");
  }
  SECTION("nested LIST offsets and grandchildren are checked independently")
  {
    CHECK_NOTHROW(check(list(1, list(max - 2, values(0))), list(1, list(1, values(0)))));
    rejects(list(1, list(max - 2, values(0))),
            list(1, list(2, values(0))),
            "0.elements: concatenated offsets");
    CHECK_NOTHROW(check(list(1, list(1, values(max - 1))), list(1, list(1, values(1)))));
    rejects(list(1, list(1, values(max - 1))),
            list(1, list(1, values(2))),
            "0.elements: concatenated child element count");
  }
  SECTION("LISTs under STRUCT and LIST-of-STRUCT are traversed")
  {
    auto structure = [](cudf::column_view child) {
      return cudf::column_view{
        cudf::data_type{cudf::type_id::STRUCT}, child.size(), nullptr, nullptr, 0, 0, {child}};
    };
    auto a = structure(list(1, values(max - 1)));
    auto b = structure(list(1, values(2)));
    rejects(a, b, "0.field[0]");
    rejects(list(1, a), list(1, b), "0.elements.field[0]");
  }
  SECTION("STRING children reserve a terminal offset through LIST and STRUCT")
  {
    auto strings = [&](cudf::size_type count) {
      // Reuse a small offsets child: the guard only reads column sizes.
      return cudf::column_view{
        cudf::data_type{cudf::type_id::STRING}, count, nullptr, nullptr, 0, 0, {values(1)}};
    };
    auto structure = [](cudf::column_view child) {
      return cudf::column_view{
        cudf::data_type{cudf::type_id::STRUCT}, child.size(), nullptr, nullptr, 0, 0, {child}};
    };
    CHECK_NOTHROW(check(list(1, strings(max - 2)), list(1, strings(1))));
    rejects(list(1, strings(max - 2)), list(1, strings(2)), "0.elements: concatenated offsets");
    CHECK_NOTHROW(check(list(1, structure(strings(max - 2))), list(1, structure(strings(1)))));
    rejects(list(1, structure(strings(max - 2))),
            list(1, structure(strings(2))),
            "0.elements.field[0]: concatenated offsets");
    CHECK_NOTHROW(check(list(1, list(1, strings(max - 2))), list(1, list(1, strings(1)))));
    rejects(list(1, list(1, strings(max - 2))),
            list(1, list(1, strings(2))),
            "0.elements.elements: concatenated offsets");
  }
  SECTION("empty batches, childless empty columns and scalar columns are admitted")
  {
    CHECK_NOTHROW(check_vortex_concat_capacity({}));
    cudf::column_view empty{cudf::data_type{cudf::type_id::LIST}, 0, nullptr, nullptr, 0};
    CHECK_NOTHROW(check(empty, empty));
    CHECK_NOTHROW(check(empty, list(1, values(max))));
    CHECK_NOTHROW(check(list(0, values(0)), list(0, values(0))));
    CHECK_NOTHROW(check(values(1), values(2)));
  }
  SECTION("one batch still checks its terminal LIST offset")
  {
    // An empty view with max rows cannot reserve a size_type-sized offsets child.
    // Reuse a valid small offsets child: the check reads shape metadata only.
    cudf::column_view oversized{
      cudf::data_type{cudf::type_id::LIST}, max, nullptr, nullptr, 0, 0, {values(1), values(0)}};
    std::array batches{cudf::table_view{{oversized}}};
    CHECK_THROWS_AS(check_vortex_concat_capacity(batches), NotImplementedException);
  }
  SECTION("the bounded test seam has one owner and restores capacity after leaving scope")
  {
    using sirius::op::scan::testing::scoped_vortex_concat_capacity_limit;
    CHECK_THROWS_AS(scoped_vortex_concat_capacity_limit{1}, InvalidInputException);
    auto const a = list(1, values(7));
    auto const b = list(1, values(2));
    {
      scoped_vortex_concat_capacity_limit capacity{8};
      CHECK_THROWS_AS(scoped_vortex_concat_capacity_limit{4}, InvalidInputException);
      rejects(a, b, "child element count");
      CHECK_NOTHROW(check(list(1, values(6)), b));
    }
    CHECK_NOTHROW(check(a, b));
    CHECK_NOTHROW(check(list(1, values(max - 1)), list(1, values(1))));
    {
      scoped_vortex_concat_capacity_limit capacity{8};
      CHECK_NOTHROW(check(list(1, values(6)), b));
    }
  }
}

namespace {
std::string join_order(LogicalOperator const& plan)
{
  if (plan.type == LogicalOperatorType::LOGICAL_GET) {
    auto const& get = plan.Cast<LogicalGet>();
    return get.names.front() + "@" + std::to_string(get.table_index.index);
  }
  vector<std::string> children;
  for (auto const& child : plan.children) {
    children.push_back(join_order(*child));
  }
  if (children.size() == 1) { return children.front(); }
  std::string result = LogicalOperatorToString(plan.type) + "(";
  if (plan.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
      plan.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
    result += JoinTypeToString(plan.Cast<LogicalComparisonJoin>().join_type);
  }
  for (auto const& child : children) {
    result += child + ",";
  }
  return result + ")";
}
}  // namespace

TEST_CASE("vortex and parquet choose the same join order for TPC-H join shapes",
          "[vortex][cpu][vortex_join_order]")
{
  cpu_fixture database;
  vector<std::pair<std::string, std::string>> tables{
    {"region", "SELECT i::INTEGER r_regionkey, 'EUROPE' r_name FROM range(5) t(i)"},
    {"nation",
     "SELECT i::INTEGER n_nationkey, (i%5)::INTEGER n_regionkey, "
     "CASE WHEN i=1 THEN 'BRAZIL' ELSE 'GERMANY' END n_name FROM range(25) t(i)"},
    {"supplier", "SELECT i::INTEGER s_suppkey, (i%25)::INTEGER s_nationkey FROM range(100) t(i)"},
    {"customer", "SELECT i::INTEGER c_custkey, (i%25)::INTEGER c_nationkey FROM range(1500) t(i)"},
    {"orders",
     "SELECT i::INTEGER o_orderkey, (i%1499)::INTEGER o_custkey, "
     "DATE '1993-01-01' + (i%2500)::INTEGER o_orderdate, "
     "CASE WHEN i%3=0 THEN 'F' ELSE 'O' END o_orderstatus FROM range(15000) t(i)"},
    {"part",
     "SELECT i::INTEGER p_partkey, CASE WHEN i%5=0 THEN 'PROMO' ELSE 'STANDARD' END "
     "p_type FROM range(2000) t(i)"},
    {"lineitem",
     "SELECT (i%15000)::INTEGER l_orderkey, (i%100)::INTEGER l_suppkey, "
     "(i%2000)::INTEGER l_partkey, DATE '1993-01-01' + (i%2500)::INTEGER "
     "l_commitdate, DATE '1993-01-01' + (i%2500+1)::INTEGER l_receiptdate "
     "FROM range(60000) t(i)"}};
  vector<unique_ptr<cpu_fixture>> files;
  for (auto const& table : tables) {
    auto file = make_uniq<cpu_fixture>();
    file->write(table.second);
    files.push_back(std::move(file));
  }
  vector<std::string> queries{
    "SELECT n_name, count(*) FROM customer JOIN orders ON c_custkey=o_custkey "
    "JOIN lineitem ON l_orderkey=o_orderkey JOIN supplier ON l_suppkey=s_suppkey "
    "AND c_nationkey=s_nationkey JOIN nation ON s_nationkey=n_nationkey "
    "JOIN region ON n_regionkey=r_regionkey WHERE r_name='EUROPE' "
    "AND o_orderdate>=DATE '1997-01-01' AND o_orderdate<DATE '1998-01-01' GROUP BY n_name",
    "SELECT n2.n_name, count(*) FROM part JOIN lineitem ON p_partkey=l_partkey "
    "JOIN supplier ON s_suppkey=l_suppkey JOIN orders ON o_orderkey=l_orderkey "
    "JOIN customer ON c_custkey=o_custkey JOIN nation n1 ON c_nationkey=n1.n_nationkey "
    "JOIN region ON n1.n_regionkey=r_regionkey JOIN nation n2 ON s_nationkey=n2.n_nationkey "
    "WHERE r_name='EUROPE' AND p_type='PROMO' AND o_orderdate BETWEEN "
    "DATE '1995-01-01' AND DATE '1996-12-31' GROUP BY n2.n_name",
    "SELECT s_suppkey, count(*) FROM supplier JOIN lineitem l1 ON s_suppkey=l1.l_suppkey "
    "JOIN orders ON o_orderkey=l1.l_orderkey JOIN nation ON s_nationkey=n_nationkey "
    "WHERE o_orderstatus='F' AND n_name='BRAZIL' AND l1.l_receiptdate>l1.l_commitdate "
    "AND EXISTS (SELECT * FROM lineitem l2 WHERE l2.l_orderkey=l1.l_orderkey "
    "AND l2.l_suppkey<>l1.l_suppkey) AND NOT EXISTS (SELECT * FROM lineitem l3 "
    "WHERE l3.l_orderkey=l1.l_orderkey AND l3.l_suppkey<>l1.l_suppkey "
    "AND l3.l_receiptdate>l3.l_commitdate) GROUP BY s_suppkey"};
  vector<std::string> parquet_orders;
  vector<unique_ptr<QueryResult>> parquet_results;
  for (bool vortex : {false, true}) {
    for (idx_t i = 0; i < tables.size(); ++i) {
      auto scan =
        vortex ? files[i]->scan() : "read_parquet(" + sql_literal(files[i]->parquet) + ")";
      query(database.con,
            "CREATE OR REPLACE VIEW " + tables[i].first + " AS SELECT * FROM " + scan);
    }
    for (idx_t i = 0; i < queries.size(); ++i) {
      INFO(i);
      auto rows  = query(database.con, "SELECT * FROM (" + queries[i] + ") actual ORDER BY ALL");
      auto plan  = database.con.ExtractPlan(queries[i]);
      auto order = join_order(*plan);
      if (vortex) {
        INFO(parquet_orders[i]);
        INFO(order);
        CHECK(order == parquet_orders[i]);
        compare_results(*rows, *parquet_results[i]);
      } else {
        parquet_orders.push_back(std::move(order));
        parquet_results.push_back(std::move(rows));
      }
    }
  }
}

TEST_CASE("vortex footer statistics preserve bounds and null validity through plan copies",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, (i-3)::DECIMAL(15,2) price, "
    "DATE '1995-01-01'+i::INTEGER ship_date, 'name'||i item_name, "
    "CASE WHEN i%2=0 THEN NULL ELSE i::INTEGER END nullable FROM range(10) t(i)");
  auto plan = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get = get_scan(*plan);
  REQUIRE(get.function.statistics);
  auto* data = get.bind_data.get();
  auto id    = get.function.statistics(*f.con.context, data, 0);
  REQUIRE(id);
  CHECK(NumericStats::Min(*id) == Value::INTEGER(0));
  CHECK(NumericStats::Max(*id) == Value::INTEGER(9));
  CHECK_FALSE(id->CanHaveNull());
  CHECK(id->GetDistinctCount() == 0);
  auto price = get.function.statistics(*f.con.context, data, 1);
  REQUIRE(price);
  CHECK(NumericStats::Min(*price) == Value::DECIMAL(int64_t{-300}, 15, 2));
  CHECK(NumericStats::Max(*price) == Value::DECIMAL(int64_t{600}, 15, 2));
  auto date = get.function.statistics(*f.con.context, data, 2);
  REQUIRE(date);
  CHECK(NumericStats::Max(*date) ==
        query(f.con, "SELECT DATE '1995-01-10'")->Collection().GetValue(0, 0));
  auto nullable = get.function.statistics(*f.con.context, data, 4);
  REQUIRE(nullable);
  CHECK(nullable->CanHaveNull());
  CHECK(nullable->CanHaveNoNull());

  auto copy  = get.bind_data->Copy();
  auto stats = get.function.statistics(*f.con.context, copy.get(), 0);
  REQUIRE(stats);
  CHECK(NumericStats::Max(*stats) == Value::INTEGER(9));
}

TEST_CASE("vortex CPU table filters continue after rejected chunks", "[vortex][cpu]")
{
  cpu_fixture f;
  // Each 8192-row period starts with two rejected vectors. End on a rejected
  // half-period too, so exhaustion must pass through the same continuation.
  constexpr idx_t periods = 64;
  constexpr idx_t rows    = periods * 8192 + 4096;
  f.write("SELECT i::INTEGER id, (i+1)::INTEGER payload FROM range(" + std::to_string(rows) +
          ") t(i)");
  std::string const suffix = " WHERE id%8192>=4096 ORDER BY payload";
  auto const sql           = "SELECT payload FROM " + f.scan() + suffix;
  auto plan                = f.con.ExtractPlan(sql);
  auto& get                = get_scan(*plan);
  CHECK(get.function.GetName() == "sirius_read_vortex");
  CHECK(get.bind_data->Cast<vs::bind_data>().filters.empty());
  REQUIRE(get.table_filters.FilterCount() == 1);
  REQUIRE(get.table_filters.HasFilter(ProjectionIndex(0)));
  CHECK(get.table_filters.GetFilterByColumnIndex(ProjectionIndex(0)).filter_type ==
        TableFilterType::EXPRESSION_FILTER);
  CHECK_FALSE(has_residual(*plan));
  REQUIRE(get.projection_ids.size() == 1);
  CHECK(get.GetColumnIds().at(get.projection_ids[0]).GetPrimaryIndex() == 1);

  auto raw_scan      = get.bind_data->Cast<vs::bind_data>().source.scan({.ordered = true});
  idx_t batches      = 0;
  idx_t scanned_rows = 0;
  for (auto& partition : raw_scan.partitions()) {
    for (auto& batch : partition.batches()) {
      scanned_rows += batch.size();
      ++batches;
    }
  }
  REQUIRE(batches > 1);
  REQUIRE(scanned_rows == rows);

  auto actual   = query(f.con, sql);
  auto expected = query(f.con, "SELECT payload FROM reference" + suffix);
  compare_results(*actual, *expected);
  REQUIRE(actual->ColumnCount() == 1);
  REQUIRE(actual->RowCount() == periods * 4096);
  auto const actual_rows = actual->Collection().GetRows();
  CHECK(actual_rows.GetValue(0, 0) == Value::INTEGER(4097));
  for (idx_t period = 1; period < periods; ++period) {
    // Rows after each fully rejected middle span must still be returned.
    CHECK(actual_rows.GetValue(0, period * 4096) == Value::INTEGER(period * 8192 + 4097));
  }
  CHECK(actual_rows.GetValue(0, actual->RowCount() - 1) == Value::INTEGER(periods * 8192));
}

TEST_CASE("vortex MATERIALIZED CTE pushdown does not duplicate predicates", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, (i%7)::INTEGER k, 'x'||(i%11)::VARCHAR item_label "
    "FROM range(10001) t(i)");
  auto const sql_for = [](std::string const& source) {
    return "WITH c AS MATERIALIZED (SELECT * FROM " + source +
           " WHERE k=3 OR item_label='x4') "
           "SELECT count(*) FROM c WHERE id<100 UNION ALL "
           "SELECT count(*) FROM c WHERE id>1000";
  };
  auto plan = f.con.ExtractPlan(sql_for(f.scan()));
  CHECK(plan->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE);
  auto& get           = get_scan(*plan);
  auto const& filters = get.bind_data->Cast<vs::bind_data>().filters;
  REQUIRE_FALSE(filters.empty());
  bool saw_or = false;
  for (idx_t i = 0; i < filters.size(); ++i) {
    saw_or |= filters[i].type == ExpressionType::CONJUNCTION_OR;
    for (idx_t j = i + 1; j < filters.size(); ++j) {
      CHECK_FALSE(filters[i] == filters[j]);
    }
  }
  CHECK(saw_or);
  auto actual   = query(f.con, sql_for(f.scan()));
  auto expected = query(f.con, sql_for("reference"));
  compare_results(*actual, *expected);
}

TEST_CASE("vortex numeric footer bounds and pruning match parquet across carriers",
          "[vortex][cpu][vortex_statistics]")
{
  vector<std::pair<std::string, std::string>> cases{
    {"DECIMAL(4,2)", "(i-4)/100.0"},
    {"DECIMAL(9,2)", "(i-4)*1234.56"},
    {"DECIMAL(38,4)", "(i::HUGEINT-4)*123456789012345678901234567890"},
    {"DECIMAL(38,0)",
     "CASE WHEN i%2=0 THEN 99999999999999999999999999999999999999 "
     "ELSE -99999999999999999999999999999999999999 END"},
    {"TIMESTAMP", "TIMESTAMP '1960-01-01'+to_microseconds(i*1234567)"},
    {"TIMESTAMP_S", "TIMESTAMP '1960-01-01'+to_seconds(i)"},
    {"TIMESTAMP_MS", "TIMESTAMP '1960-01-01'+to_milliseconds(i*17)"},
    {"TIMESTAMP_NS", "TIMESTAMP_NS '1960-01-01 00:00:00.123456789'"},
    {"FLOAT", "(i-4)*0.5"},
    {"DOUBLE", "(i-4)*0.5"},
    {"FLOAT", "CASE WHEN i%2=0 THEN '-0.0'::FLOAT ELSE 0.0 END"},
    {"DOUBLE", "CASE WHEN i%2=0 THEN '-0.0'::DOUBLE ELSE 0.0 END"},
    {"DOUBLE", "CASE WHEN i%2=0 THEN 'inf'::DOUBLE ELSE '-inf'::DOUBLE END"}};
  for (auto const& [type, expression] : cases) {
    INFO(type);
    INFO(expression);
    cpu_fixture f;
    f.write("SELECT i::INTEGER id, (" + expression + ")::" + type + " c FROM range(9) t(i)");
    auto plan  = f.con.ExtractPlan("SELECT * FROM " + f.scan());
    auto& get  = get_scan(*plan);
    auto stats = get.function.statistics(*f.con.context, get.bind_data.get(), 1);
    REQUIRE(stats);
    REQUIRE(NumericStats::HasMin(*stats));
    REQUIRE(NumericStats::HasMax(*stats));
    auto bounds =
      query(f.con, "SELECT min(c), max(c) FROM read_parquet(" + sql_literal(f.parquet) + ")");
    auto min = bounds->Collection().GetValue(0, 0), max = bounds->Collection().GetValue(1, 0);
    CHECK(Value::NotDistinctFrom(NumericStats::Min(*stats), min));
    CHECK(Value::NotDistinctFrom(NumericStats::Max(*stats), max));
    CHECK_FALSE(stats->CanHaveNull());
    auto min_sql = "(" + min.ToSQLString() + ")::" + type;
    auto max_sql = "(" + max.ToSQLString() + ")::" + type;
    for (auto const& where : {"c>" + max_sql,
                              "c>=" + max_sql,
                              "c<" + min_sql,
                              "c<=" + min_sql,
                              std::string("c IS NULL"),
                              std::string("c IS NOT NULL")}) {
      f.compare("id", " WHERE " + where + " ORDER BY id");
      f.compare("count(*)", " WHERE " + where);
    }
    auto empty = f.plan("c>" + max_sql);
    CHECK_FALSE(find_scan(*empty));
  }
}

TEST_CASE("vortex omits float bounds unless the footer proves zero NaNs",
          "[vortex][cpu][vortex_statistics]")
{
  for (auto const* type : {"FLOAT", "DOUBLE"}) {
    cpu_fixture f;
    f.write("SELECT i::INTEGER id, CASE WHEN i%3=0 THEN NULL WHEN i%3=1 THEN 'nan'::" +
            std::string(type) + " ELSE 2::" + type + " END c FROM range(9) t(i)");
    auto plan  = f.plan("TRUE");
    auto& get  = get_scan(*plan);
    auto stats = get.function.statistics(*f.con.context, get.bind_data.get(), 1);
    REQUIRE(stats);
    CHECK_FALSE(NumericStats::HasMin(*stats));
    CHECK_FALSE(NumericStats::HasMax(*stats));
    CHECK(stats->CanHaveNull());
    CHECK(stats->CanHaveNoNull());
    auto& data = get.bind_data->Cast<vs::bind_data>();
    REQUIRE(data.statistics->get(1, VX_FILE_STAT_NAN_COUNT));
    CHECK(data.statistics->get(1, VX_FILE_STAT_NAN_COUNT)->get<uint64_t>() == 3);
    for (auto const* where : {"c>2", "c>=2", "c<2", "c IS NULL", "c IS NOT NULL", "c='nan'"}) {
      f.compare("id", " WHERE " + std::string(where) + " ORDER BY id");
    }
    // Missing or inexact NaN counts must not accidentally authorize bounds.
    // A non-floating column has no NaN count, even when its bounds are exact.
    data.types[0] = LogicalType::DOUBLE;
    auto missing  = get.function.statistics(*f.con.context, get.bind_data.get(), 0);
    REQUIRE(missing);
    CHECK_FALSE(NumericStats::HasMin(*missing));
    CHECK_FALSE(NumericStats::HasMax(*missing));
  }
}

TEST_CASE("vortex string footer bounds are sound with truncation UTF8 and null chunks",
          "[vortex][cpu][vortex_statistics]")
{
  for (auto const* expression :
       {"CASE WHEN i%2=0 THEN repeat('p',100)||i::VARCHAR ELSE 'q'||i::VARCHAR END",
        "repeat('é',40)||(i%3)::VARCHAR",
        "CASE WHEN i%2=0 THEN 'abcdefgh' ELSE 'abcdefghZ'||(i%3)::VARCHAR END",
        "CASE WHEN i>=4096 THEN NULL ELSE 'h'||(i%50)::VARCHAR END",
        "CASE WHEN i%2=0 THEN NULL ELSE 'EUROPE' END"}) {
    INFO(expression);
    cpu_fixture f;
    f.write("SELECT i::INTEGER id, " + std::string(expression) + " c FROM range(8192) t(i)");
    auto plan  = f.plan("TRUE");
    auto& get  = get_scan(*plan);
    auto stats = get.function.statistics(*f.con.context, get.bind_data.get(), 1);
    REQUIRE(stats);
    auto bounds = query(f.con, "SELECT min(c), max(c), count(*)-count(c) FROM reference");
    auto min = bounds->Collection().GetValue(0, 0), max = bounds->Collection().GetValue(1, 0);
    auto expected        = StringStats::CreateEmpty(LogicalType::VARCHAR);
    auto const& min_text = StringValue::Get(min);
    auto const& max_text = StringValue::Get(max);
    StringStats::Update(expected, string_t(min_text.data(), min_text.size()));
    StringStats::Update(expected, string_t(max_text.data(), max_text.size()));
    CHECK(stats->CanHaveNull() == (bounds->Collection().GetValue(2, 0).GetValue<int64_t>() > 0));
    auto const& footer = get.bind_data->Cast<vs::bind_data>().statistics;
    if (auto lower = footer->get_bound(1, VX_FILE_STAT_MIN)) {
      auto text = lower->get<std::string_view>();
      CHECK(text <= std::string_view(min_text.data(), min_text.size()));
      REQUIRE(StringStats::GetMinType(*stats) != StringStatsType::NO_STATS);
      CHECK(StringStats::Min(*stats) <= StringStats::Min(expected));
    } else {
      CHECK(StringStats::GetMinType(*stats) == StringStatsType::NO_STATS);
    }
    if (auto upper = footer->get_bound(1, VX_FILE_STAT_MAX)) {
      auto text = upper->get<std::string_view>();
      CHECK(text >= std::string_view(max_text.data(), max_text.size()));
      REQUIRE(StringStats::GetMaxType(*stats) != StringStatsType::NO_STATS);
      CHECK(StringStats::Max(*stats) >= StringStats::Max(expected));
    } else {
      CHECK(StringStats::GetMaxType(*stats) == StringStatsType::NO_STATS);
    }
    for (auto const& where : {"c=" + min.ToSQLString(),
                              "c>" + max.ToSQLString(),
                              "c>=" + max.ToSQLString(),
                              "c<" + min.ToSQLString(),
                              std::string("c IS NULL"),
                              std::string("c IS NOT NULL")}) {
      f.compare("id", " WHERE " + where + " ORDER BY id");
    }
  }
}

TEST_CASE("vortex all-null and empty footer statistics preserve validity",
          "[vortex][cpu][vortex_statistics]")
{
  for (auto rows : {0, 8192}) {
    cpu_fixture f;
    f.write(
      "SELECT i::INTEGER id, NULL::VARCHAR s, NULL::DOUBLE f, NULL::DECIMAL(38,4) d, "
      "NULL::TIMESTAMP_NS t FROM range(" +
      std::to_string(rows) + ") t(i)");
    auto plan = f.plan("TRUE");
    auto& get = get_scan(*plan);
    for (column_t column = 1; column < get.names.size(); ++column) {
      auto stats = get.function.statistics(*f.con.context, get.bind_data.get(), column);
      REQUIRE(stats);
      if (rows) {
        CHECK(stats->CanHaveNull());
        CHECK_FALSE(stats->CanHaveNoNull());
      } else {
        auto nulls =
          get.bind_data->Cast<vs::bind_data>().statistics->get(column, VX_FILE_STAT_NULL_COUNT);
        if (nulls) { CHECK(nulls->get<uint64_t>() == 0); }
        CHECK(stats->CanHaveNull());
        CHECK(stats->CanHaveNoNull());
      }
      if (stats->GetStatsType() == StatisticsType::NUMERIC_STATS) {
        CHECK_FALSE(NumericStats::HasMin(*stats));
        CHECK_FALSE(NumericStats::HasMax(*stats));
      }
      auto name = get.names[column];
      for (auto const& where : {name + " IS NULL", name + " IS NOT NULL"}) {
        f.compare("id", " WHERE " + where + " ORDER BY id");
      }
    }
    f.compare("count(*)");
  }
}

TEST_CASE("vortex GPU rejects nested table filters without bind predicates", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id, [i::INTEGER] li FROM range(9) t(i)");
  auto info = gpu_scan_info(f, "SELECT li FROM " + f.scan());
  REQUIRE(info->bind->filters.empty());
  info->table_filters->SetFilterByColumnIndex(
    ProjectionIndex(0), sirius::test::null_filter(LogicalType::INTEGER, true));
  CHECK_THROWS_AS(sirius::op::scan::make_ingestible(std::move(info)), NotImplementedException);
}

TEST_CASE("vortex GPU rejects array null predicates before planning the scan", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, "
    "(CASE WHEN i%3=0 THEN NULL ELSE [i::INTEGER, i::INTEGER+1] END)::INTEGER[2] ar "
    "FROM range(9) t(i)");
  f.compare("id", " WHERE ar IS NULL OR id=1 ORDER BY id");
  auto plan = f.con.ExtractPlan("SELECT id FROM " + f.scan() + " WHERE ar IS NULL OR id=1");
  REQUIRE(get_scan(*plan).returned_types[1].id() == LogicalTypeId::ARRAY);
  REQUIRE(has_residual(*plan));
  f.con.context->RunFunctionInTransaction([&] {
    sirius::planner::sirius_physical_plan_generator generator(*f.con.context);
    CHECK_THROWS_WITH(
      generator.create_plan(std::move(plan)),
      Catch::Matchers::ContainsSubstring("nested column operation on column 'ar' (INTEGER[2]) is "
                                         "unsupported in a filter predicate"));
  });
}

TEST_CASE("join-order fingerprint distinguishes aliases of the same table", "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(9) t(i)");
  auto plan =
    f.con.ExtractPlan("SELECT a.id FROM " + f.scan() + " a JOIN " + f.scan() + " b ON a.id=b.id+1");
  auto before                                     = join_order(*plan);
  std::function<bool(LogicalOperator&)> swap_join = [&](LogicalOperator& op) {
    if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN && op.children.size() == 2) {
      auto* left  = find_scan(*op.children[0]);
      auto* right = find_scan(*op.children[1]);
      REQUIRE(left);
      REQUIRE(right);
      CHECK(left->names.front() == right->names.front());
      CHECK(left->table_index != right->table_index);
      std::swap(op.children[0], op.children[1]);
      return true;
    }
    for (auto& child : op.children) {
      if (swap_join(*child)) { return true; }
    }
    return false;
  };
  REQUIRE(swap_join(*plan));
  CHECK(join_order(*plan) != before);
}

namespace {
namespace retention_probe {
table_function_pushdown_complex_filter_t original_push;
table_function_init_global_t original_init;
idx_t pushed, optional;
idx_t pushed_strings;
bool drop_retained;

void push(ClientContext& context,
          LogicalGet& get,
          FunctionData* data,
          vector<unique_ptr<Expression>>& filters)
{
  auto before = filters.size();
  original_push(context, get, data, filters);
  CHECK(filters.size() == before);
  auto& bind = data->Cast<vs::bind_data>();
  pushed += bind.filters.size();
  pushed_strings += string_predicate_count(bind.filters);
  if (drop_retained && !bind.filters.empty()) { filters.clear(); }
  bind.filters.clear();
}

unique_ptr<GlobalTableFunctionState> init(ClientContext& context, TableFunctionInitInput& input)
{
  auto filters = input.filters ? input.filters->Copy() : make_uniq<TableFilterSet>();
  vector<ProjectionIndex> remove;
  for (auto const& entry : *filters) {
    if (ExpressionFilter::IsOptionalFilter(entry.Filter())) {
      ++optional;
      remove.push_back(entry.GetIndex());
    }
  }
  for (auto index : remove) {
    filters->RemoveFilterByColumnIndex(index);
  }
  TableFunctionInitInput copy(input.bind_data,
                              input.column_indexes,
                              input.projection_ids,
                              filters.get(),
                              input.sample_options,
                              input.op);
  return original_init(context, copy);
}

void install(cpu_fixture& f)
{
  pushed = optional = 0;
  pushed_strings    = 0;
  drop_retained     = false;
  f.con.context->RunFunctionInTransaction([&] {
    auto& entry = Catalog::GetEntry<TableFunctionCatalogEntry>(
      *f.con.context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "sirius_read_vortex");
    auto function = *entry.functions.functions.at(0);
    original_push = function.pushdown_complex_filter;
    original_init = function.init_global;
    function.SetName("vortex_retention_probe");
    function.pushdown_complex_filter = push;
    function.init_global             = init;
    CreateTableFunctionInfo info(function);
    Catalog::GetSystemCatalog(*f.con.context).CreateTableFunction(*f.con.context, info);
  });
}
}  // namespace retention_probe
}  // namespace

TEST_CASE("vortex predicates remain exact without host pruning or optional filters",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i%7=0 THEN NULL ELSE (i%13)::INTEGER END k, "
    "'v'||(i%17)::VARCHAR s FROM range(1001) t(i)");
  retention_probe::install(f);
  auto probe   = "vortex_retention_probe(" + sql_literal(f.path) + ")";
  auto compare = [&](std::string const& sql) {
    auto actual   = query(f.con, StringUtil::Replace(sql, "{src}", probe));
    auto expected = query(f.con, StringUtil::Replace(sql, "{src}", "reference"));
    compare_results(*actual, *expected);
  };
  for (auto const* where : {"k=3",
                            "k IN (1,3,5)",
                            "k IN (2,NULL)",
                            "k NOT IN (1,NULL)",
                            "k IS NULL",
                            "NOT (k=3)",
                            "k=3 OR s='v4'",
                            "id%7=3 AND k>2",
                            "prefix(s,'v1')",
                            "contains(s,'4')",
                            "NOT contains(s,'4')",
                            "s LIKE 'v1%'",
                            "prefix(s,'v1') OR k IS NULL"}) {
    INFO(where);
    compare("SELECT id FROM {src} WHERE " + std::string(where) + " ORDER BY id");
    compare("SELECT count(*) FROM {src} WHERE " + std::string(where));
  }
  compare(
    "SELECT a.id FROM {src} a JOIN {src} b ON a.id=b.id+13 AND a.k=b.k "
    "WHERE a.k>2 AND b.s<>'v1' ORDER BY a.id");
  compare(
    "WITH c AS MATERIALIZED (SELECT * FROM {src} WHERE k=3 OR s='v4') "
    "SELECT (SELECT count(*) FROM c WHERE id<100), (SELECT count(*) FROM c WHERE id>500)");
  auto prepared = f.con.Prepare("SELECT id FROM " + probe + " WHERE k>$1 AND s<>$2 ORDER BY id");
  auto expected = f.con.Prepare("SELECT id FROM reference WHERE k>$1 AND s<>$2 ORDER BY id");
  REQUIRE_FALSE(prepared->HasError());
  REQUIRE_FALSE(expected->HasError());
  for (auto value : {2, 9, 4}) {
    vector<Value> parameters{Value::INTEGER(value), Value("v4")};
    auto reference_parameters = parameters;
    auto actual               = prepared->Execute(parameters);
    auto reference            = expected->Execute(reference_parameters);
    compare_results(*actual, *reference);
  }
  CHECK(retention_probe::pushed > 0);
  CHECK(retention_probe::pushed_strings > 0);
  CHECK(retention_probe::optional > 0);
  // Prove the emulation notices a predicate lost by DuckDB.
  retention_probe::drop_retained = true;
  auto lost                      = query(f.con, "SELECT count(*) FROM " + probe + " WHERE k=3");
  auto correct                   = query(f.con, "SELECT count(*) FROM reference WHERE k=3");
  CHECK(lost->Collection().GetValue(0, 0) != correct->Collection().GetValue(0, 0));
  retention_probe::drop_retained = false;
}

TEST_CASE("vortex CPU table-filter execution matches parquet with pruned projections",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i%5=0 THEN NULL ELSE (i%17)::INTEGER END c, "
    "{'x': (i%13)::INTEGER} s FROM range(10001) t(i)");
  for (std::string where : {"c>4", "id%7=3", "c IN (1,3,7)", "c=4 OR c IS NULL", "s.x=4"}) {
    INFO(where);
    auto plan = f.con.ExtractPlan("SELECT id FROM " + f.scan() + " WHERE " + where);
    auto& get = get_scan(*plan);
    REQUIRE(get.table_filters.HasFilters());
    if (where == "c IN (1,3,7)") {
      bool optional = false;
      for (auto const& entry : get.table_filters) {
        optional |= ExpressionFilter::IsOptionalFilter(entry.Filter());
      }
      CHECK(optional);
      // The retained LogicalFilter still needs c; the advisory IN list does not prune it.
      CHECK(has_residual(*plan));
      REQUIRE(get.projection_ids.size() == 2);
      CHECK(retains_filter(*plan, get, 1));
    } else if (where != "id%7=3") {
      REQUIRE(get.projection_ids.size() == 1);
      CHECK(get.GetColumnIds().at(get.projection_ids[0]).GetPrimaryIndex() == 0);
    }
    f.compare("id", " WHERE " + where + " ORDER BY id");
    f.compare("count(*)", " WHERE " + where);
  }
  f.compare("id", " ORDER BY c NULLS LAST, id LIMIT 11");
  auto sql = [](std::string const& scan) {
    return "SELECT a.id FROM " + scan + " a JOIN (SELECT id FROM " + scan +
           " WHERE c IN (1,3,7)) b ON a.id=b.id ORDER BY a.id";
  };
  auto actual   = query(f.con, sql(f.scan()));
  auto expected = query(f.con, sql("read_parquet(" + sql_literal(f.parquet) + ")"));
  compare_results(*actual, *expected);
}

TEST_CASE("vortex CPU skips advisory filters and honors initialized dynamic filters",
          "[vortex][cpu]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id, (i+100)::INTEGER payload FROM range(32) t(i)");
  auto plan = f.plan("TRUE");
  auto& get = get_scan(*plan);
  TableFilterSet filters;
  auto optional = sirius::test::optional_filter(
    sirius::test::constant_filter(ExpressionType::COMPARE_EQUAL, Value::INTEGER(-1)),
    LogicalType::INTEGER);
  filters.SetFilterByColumnIndex(ProjectionIndex(0), std::move(optional));
  auto dynamic = make_shared_ptr<DynamicFilterData>(ExpressionType::COMPARE_GREATERTHANOREQUALTO,
                                                    Value(LogicalType::INTEGER));
  dynamic->SetValue(Value::INTEGER(12));
  filters.SetFilterByColumnIndex(
    ProjectionIndex(1),
    make_uniq<ExpressionFilter>(CreateDynamicFilterExpression(dynamic, LogicalType::INTEGER)));
  // Init positions differ from physical schema positions; only payload is output.
  vector<column_t> columns{1, 0};
  vector<idx_t> projection{0};
  TableFunctionInitInput init(get.bind_data.get(), columns, projection, &filters);
  auto state = get.function.init_global(*f.con.context, init);
  TableFunctionInput input(get.bind_data.get(), nullptr, state.get());
  auto expected = query(f.con,
                        "SELECT payload FROM read_parquet(" + sql_literal(f.parquet) +
                          ") WHERE id>=12 ORDER BY payload");
  DataChunk output;
  output.Initialize(*f.con.context, {LogicalType::INTEGER});
  idx_t rows = 0;
  while (true) {
    output.Reset();
    get.function.function(*f.con.context, input, output);
    if (!output.size()) { break; }
    for (idx_t row = 0; row < output.size(); ++row) {
      REQUIRE(rows < expected->RowCount());
      CHECK(output.GetValue(0, row) == expected->Collection().GetValue(0, rows++));
    }
  }
  CHECK(rows == expected->RowCount());
  CHECK(rows == 20);
}

namespace {
vs::string_filter_functions host_string_functions(Connection& con)
{
  vs::string_filter_functions functions;
  con.context->RunFunctionInTransaction(
    [&] { functions = vs::pristine_string_functions(*con.context); });
  return functions;
}

vs::string_filter_functions host_string_functions(cpu_fixture& f)
{
  return host_string_functions(f.con);
}

void check_string_pushdown(cpu_fixture& f, std::string const& where, idx_t count)
{
  INFO(where);
  auto plan = f.plan(where);
  auto* get = find_scan(*plan);
  if (get) {
    auto const& data = get->bind_data->Cast<vs::bind_data>();
    CHECK(string_predicate_count(data.filters) == count);
    for (auto column : predicate_columns(f, where)) {
      CHECK(retains_filter(*plan, *get, column));
    }
    check_roundtrips(f, where, !data.filters.empty(), count);
  } else {
    CHECK(count == 0);
    check_roundtrips(f, where, false, count);
  }
  f.compare("id, word", " WHERE " + where + " ORDER BY id");
}

unique_ptr<BoundFunctionExpression> bound_string_call(LogicalGet const& get,
                                                      ScalarFunction function,
                                                      Value needle)
{
  vector<unique_ptr<Expression>> children;
  children.push_back(make_uniq<BoundColumnRefExpression>(
    LogicalType::VARCHAR, ColumnBinding(get.table_index, ProjectionIndex(1))));
  children.push_back(make_uniq<BoundConstantExpression>(std::move(needle)));
  return make_uniq<BoundFunctionExpression>(
    BoundScalarFunction(function), std::move(children), nullptr);
}

void different_string_callback(DataChunk& chunk, ExpressionState&, Vector& result)
{
  result.Reference(Value::BOOLEAN(true), count_t(chunk.size()));
}

ScalarFunction different_builtin(std::string const& name)
{
  auto function = name == "prefix" ? PrefixFun::GetFunction() : GetStringContains();
  function.SetFunctionCallback(different_string_callback);
  function.SetFilterPruneCallback(nullptr);
  return function;
}

void replace_string_function(cpu_fixture& f, std::string const& name, bool system = false)
{
  CreateScalarFunctionInfo info(different_builtin(name));
  info.SetSchema(DEFAULT_SCHEMA);
  info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
  auto& catalog    = Catalog::GetSystemCatalog(*f.con.context);
  if (system) {
    catalog.CreateFunction(CatalogTransaction::GetSystemTransaction(*f.db.instance), info);
  } else {
    catalog.CreateFunction(*f.con.context, info);
  }
}

namespace restore_probe {
table_function_deserialize_t original_deserialize;
bool replace_after_scan;
idx_t replacements;

unique_ptr<FunctionData> deserialize(Deserializer& deserializer, BoundTableFunction& function)
{
  auto data = original_deserialize(deserializer, function);
  if (replace_after_scan) {
    replace_after_scan = false;
    auto& context      = deserializer.Get<ClientContext&>();
    REQUIRE(vs::pristine_string_functions(context).prefix);
    auto& catalog = Catalog::GetSystemCatalog(context);
    CreateScalarFunctionInfo info(different_builtin("prefix"));
    info.SetSchema(DEFAULT_SCHEMA);
    info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
    catalog.CreateFunction(CatalogTransaction::GetSystemTransaction(catalog.GetDatabase()), info);
    ++replacements;
  }
  return data;
}

void install(cpu_fixture& f)
{
  replace_after_scan = false;
  replacements       = 0;
  f.con.context->RunFunctionInTransaction([&] {
    auto& entry = Catalog::GetEntry<TableFunctionCatalogEntry>(
      *f.con.context, SYSTEM_CATALOG, DEFAULT_SCHEMA, "sirius_read_vortex");
    auto function        = *entry.functions.functions.at(0);
    original_deserialize = function.GetDeserializeCallback();
    REQUIRE(original_deserialize);
    function.SetName("vortex_restore_probe");
    function.SetDeserializeCallback(deserialize);
    CreateTableFunctionInfo info(function);
    Catalog::GetSystemCatalog(*f.con.context).CreateTableFunction(*f.con.context, info);
  });
}
}  // namespace restore_probe
}  // namespace

TEST_CASE("vortex string predicates preserve literal bytes, nulls and optimizer rewrites",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i%13=0 THEN NULL ELSE "
    "['abc','Abc','a%b','a_b','a\\b','a\\\\b','a''b','éclair',chr(0)||'tail',"
    "chr(10)||'tail',''][i%11+1] END word, 'a'::VARCHAR needle, "
    "coalesce(word,'?') nn FROM range(6001) t(i)",
    [](ArrowSchema& schema) { schema.children[3]->flags &= ~ARROW_FLAG_NULLABLE; });
  auto functions = host_string_functions(f);
  REQUIRE(functions.prefix);
  REQUIRE(functions.contains);
  for (std::string const& needle : {std::string("%"),
                                    std::string("_"),
                                    std::string("\\"),
                                    std::string("\\\\"),
                                    std::string("'"),
                                    std::string("é"),
                                    std::string(1, '\0'),
                                    std::string("\n"),
                                    std::string("")}) {
    auto literal = needle == std::string(1, '\0') ? "chr(0)" : sql_literal(needle);
    for (auto const* function : {"prefix", "contains"}) {
      check_string_pushdown(f, std::string(function) + "(word," + literal + ")", !needle.empty());
    }
  }
  for (auto const* where : {"prefix(word,'abc')",
                            "contains(word,'bc')",
                            "word LIKE 'abc%'",
                            "word LIKE '%bc%'",
                            "word NOT LIKE 'abc%'",
                            "word NOT LIKE '%bc%'",
                            "prefix(nn,'a')",
                            "NOT contains(word,'bc')",
                            "contains(word,'absent')",
                            "prefix(word,'a') OR word IS NULL"}) {
    check_string_pushdown(f, where, 1);
  }
  for (auto const* where : {"prefix(word,'a') AND contains(word,'b')",
                            "prefix(word,'a') OR contains(word,'é')",
                            "NOT (prefix(word,'a') AND contains(word,'b'))"}) {
    check_string_pushdown(f, where, 2);
  }
  for (auto const* where : {"word LIKE 'a_c%'",
                            "word NOT LIKE '%a%b%'",
                            "suffix(word,'bc')",
                            "ends_with(word,'bc')",
                            "word ILIKE 'abc%'",
                            "word LIKE 'abc%' ESCAPE '\\'",
                            "contains(word,NULL)",
                            "contains(word,needle)",
                            "contains(lower(word),'a')",
                            "prefix(CAST(id AS VARCHAR),'1')",
                            "contains(word COLLATE nocase,'A')",
                            "contains(word,'A' COLLATE nocase)",
                            "prefix(word,'a') OR length(word)>2"}) {
    check_string_pushdown(f, where, 0);
  }
  for (auto const& [function, size, admitted] : {std::tuple{"prefix", 253, true},
                                                 std::tuple{"prefix", 254, false},
                                                 std::tuple{"contains", 254, true},
                                                 std::tuple{"contains", 255, false}}) {
    check_string_pushdown(
      f, std::string(function) + "(word," + sql_literal(std::string(size, 'a')) + ")", admitted);
  }
  auto projection = f.con.ExtractPlan("SELECT id FROM " + f.scan() + " WHERE contains(word,'bc')");
  auto const& pruned = get_scan(*projection).bind_data->Cast<vs::bind_data>();
  REQUIRE(string_predicate_count(pruned.filters) == 1);
  CHECK(pruned.filters.front().column == 1);
  auto explain = query(f.con, "EXPLAIN SELECT id FROM " + f.scan() + " WHERE contains(word,'%')");
  CHECK(explain->ToString().find("contains") != std::string::npos);
  auto prepared =
    f.con.Prepare("SELECT id,word FROM " + f.scan() + " WHERE contains(word,$1) ORDER BY id");
  auto reference =
    f.con.Prepare("SELECT id,word FROM reference WHERE contains(word,$1) ORDER BY id");
  REQUIRE_FALSE(prepared->HasError());
  REQUIRE_FALSE(reference->HasError());
  for (auto const& needle : {Value("a"), Value("%"), Value("é"), Value(LogicalType::VARCHAR)}) {
    vector<Value> parameters{needle};
    auto reference_parameters = parameters;
    auto actual               = prepared->Execute(parameters);
    auto expected             = reference->Execute(reference_parameters);
    compare_results(*actual, *expected);
  }
  query(f.con, "CHECKPOINT");
  CHECK(host_string_functions(f).prefix);
  CHECK(host_string_functions(f).contains);
}

TEST_CASE("vortex string translator rejects altered callbacks and malformed bound calls",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i=0 THEN NULL WHEN i=1 THEN '' ELSE 'abc' END word "
    "FROM range(4) t(i)");
  auto plan        = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto& get        = get_scan(*plan);
  auto const& data = get.bind_data->Cast<vs::bind_data>();
  auto functions   = host_string_functions(f);
  REQUIRE(functions.prefix);
  REQUIRE(functions.contains);
  for (auto const* function : {&*functions.prefix, &*functions.contains}) {
    auto empty =
      vs::translate_filter(get, data, *bound_string_call(get, *function, Value("")), &functions);
    REQUIRE(empty);
    REQUIRE(empty->string_function != vs::string_predicate::none);
    auto scan  = data.source.scan({.filter = vs::make_filter(*empty, data)});
    idx_t rows = 0;
    for (auto& partition : scan.partitions()) {
      for (auto& batch : partition.batches()) {
        rows += batch.size();
      }
    }
    CHECK(rows ==
          3);  // Empty needles match all three non-null strings, including the empty string.
  }
  auto accepts = [&](BoundFunctionExpression const& expr) {
    return vs::translate_filter(get, data, expr, &functions).has_value();
  };
  auto call = bound_string_call(get, *functions.prefix, Value("a"));
  REQUIRE(accepts(*call));
  CHECK_FALSE(vs::translate_filter(get, data, *call));
  call->FunctionMutable().SetFunctionCallback(different_string_callback);
  CHECK(call->Function() == BoundScalarFunction(*functions.prefix));
  CHECK_FALSE(accepts(*call));
  for (auto const* name : {"~~", "!~~"}) {
    auto raw = *functions.prefix;
    f.con.context->RunFunctionInTransaction([&] {
      raw = *Catalog::GetEntry<ScalarFunctionCatalogEntry>(
               *f.con.context, SYSTEM_CATALOG, DEFAULT_SCHEMA, name)
               .functions.GetFunctionByArguments(*f.con.context,
                                                 {LogicalType::VARCHAR, LogicalType::VARCHAR});
    });
    CHECK_FALSE(accepts(*bound_string_call(get, raw, Value("abc%"))));
  }
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->FunctionMutable().SetFunctionCallback(
    [](DataChunk& chunk, ExpressionState&, Vector& result) {
      result.Reference(Value::BOOLEAN(true), count_t(chunk.size()));
    });
  CHECK_FALSE(accepts(*call));
  for (auto const& needle :
       {Value(LogicalType::VARCHAR), Value::INTEGER(1), Value(std::string(254, 'a'))}) {
    CHECK_FALSE(accepts(*bound_string_call(get, *functions.prefix, needle)));
  }
  auto collated = Value("a").WithType(LogicalType::VARCHAR_COLLATION("nocase"));
  CHECK_FALSE(accepts(*bound_string_call(get, *functions.prefix, collated)));
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->GetChildrenMutable().pop_back();
  CHECK_FALSE(accepts(*call));
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->SetReturnType(LogicalType::INTEGER);
  CHECK_FALSE(accepts(*call));
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->FunctionMutable().SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
  CHECK_FALSE(accepts(*call));
  call                    = bound_string_call(get, *functions.prefix, Value("a"));
  call->BindInfoMutable() = data.Copy();
  CHECK_FALSE(accepts(*call));
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->GetChildrenMutable()[0] =
    BoundCastExpression::Create(std::move(call->GetChildrenMutable()[0]),
                                LogicalType::VARCHAR,
                                BoundCastInfo(DefaultCasts::NopCast));
  CHECK_FALSE(accepts(*call));
  call                          = bound_string_call(get, *functions.prefix, Value("a"));
  call->GetChildrenMutable()[1] = make_uniq<BoundColumnRefExpression>(
    LogicalType::VARCHAR, ColumnBinding(get.table_index, ProjectionIndex(1)));
  CHECK_FALSE(accepts(*call));
  call = bound_string_call(get, *functions.prefix, Value("a"));
  call->GetChildrenMutable()[0]->Cast<BoundColumnRefExpression>().DepthMutable() = 1;
  CHECK_FALSE(accepts(*call));
  auto ids = get.GetColumnIds();
  get.SetColumnIds({ColumnIndex(0), ColumnIndex(1, {ColumnIndex(0)})});
  call = bound_string_call(get, *functions.prefix, Value("a"));
  CHECK_FALSE(accepts(*call));
  get.SetColumnIds(std::move(ids));
  auto copy                            = data.Copy();
  copy->Cast<vs::bind_data>().types[1] = LogicalType::VARCHAR_COLLATION("nocase");
  CHECK_FALSE(vs::translate_filter(get, copy->Cast<vs::bind_data>(), *call, &functions));
}

TEST_CASE("vortex string length admission includes matching boundary rows",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write(
    "SELECT * FROM (VALUES (0,repeat('a',254)), (1,repeat('a',253)||'b'), "
    "(2,'b'||repeat('a',254)), (3,NULL), (4,'')) t(id,word)");
  for (auto const& [function, size, admitted] : {std::tuple{"prefix", 253, true},
                                                 std::tuple{"prefix", 254, false},
                                                 std::tuple{"contains", 254, true},
                                                 std::tuple{"contains", 255, false}}) {
    check_string_pushdown(
      f, std::string(function) + "(word," + sql_literal(std::string(size, 'a')) + ")", admitted);
  }
}

TEST_CASE("vortex string records validate tags and preserve old serialization defaults",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write("SELECT 0::INTEGER id, 'abc'::VARCHAR word");
  auto plan        = f.con.ExtractPlan("SELECT * FROM " + f.scan());
  auto const& data = get_scan(*plan).bind_data->Cast<vs::bind_data>();
  vs::predicate valid{ExpressionType::FUNCTION, 1, {Value("a")}, {}, vs::string_predicate::prefix};
  auto restore = [](vs::predicate const& filter) {
    MemoryStream bytes;
    BinarySerializer::Serialize(filter, bytes);
    bytes.Rewind();
    BinaryDeserializer deserializer(bytes);
    deserializer.Begin();
    auto result = vs::predicate::Deserialize(deserializer);
    deserializer.End();
    return result;
  };
  CHECK(restore(valid) == valid);
  auto contains            = valid;
  contains.string_function = vs::string_predicate::contains;
  CHECK_FALSE(contains == valid);
  auto malformed            = valid;
  malformed.string_function = static_cast<vs::string_predicate>(255);
  CHECK_THROWS_AS(restore(malformed), InvalidInputException);
  malformed      = valid;
  malformed.type = ExpressionType::COMPARE_EQUAL;
  CHECK_THROWS_AS(restore(malformed), InvalidInputException);
  malformed                 = valid;
  malformed.string_function = vs::string_predicate::none;
  CHECK_THROWS_AS(restore(malformed), InvalidInputException);
  malformed = valid;
  malformed.children.push_back(valid);
  CHECK_THROWS_AS(restore(malformed), InvalidInputException);
  for (auto const& needle :
       {Value(LogicalType::VARCHAR), Value::INTEGER(1), Value(std::string(254, 'a'))}) {
    malformed        = valid;
    malformed.values = {needle};
    CHECK_THROWS_AS(restore(malformed), InvalidInputException);
    CHECK_THROWS_AS(vs::make_filter(malformed, data), InvalidInputException);
  }
  malformed        = valid;
  malformed.column = 99;
  CHECK_THROWS_AS(vs::make_filter(malformed, data), InvalidInputException);
  get_scan(*plan).bind_data->Cast<vs::bind_data>().filters = {malformed};
  f.con.BeginTransaction();
  CHECK_THROWS_AS(plan->Copy(*f.con.context), InvalidInputException);
  f.con.Rollback();
  vs::predicate old{ExpressionType::COMPARE_EQUAL, 0, {Value::INTEGER(0)}, {}};
  MemoryStream bytes;
  BinarySerializer serializer(bytes);
  serializer.Begin();
  serializer.WriteProperty(100, "type", old.type);
  serializer.WriteProperty(101, "column", old.column);
  serializer.WriteProperty(102, "values", old.values);
  serializer.WriteProperty(103, "children", old.children);
  serializer.End();
  bytes.Rewind();
  BinaryDeserializer deserializer(bytes);
  deserializer.Begin();
  CHECK(vs::predicate::Deserialize(deserializer) == old);
  deserializer.End();
}

TEST_CASE(
  "vortex string identity declines native system replacements before and after registration",
  "[vortex][cpu][vortex_string_predicate]")
{
  for (bool before_registration : {true, false}) {
    for (auto const* name : {"prefix", "contains"}) {
      sirius::util::env_guard disabled{"SIRIUS_DISABLE", std::string("1")};
      DuckDB db;
      Connection con(db);
      REQUIRE(host_string_functions(con).prefix);
      REQUIRE(host_string_functions(con).contains);
      if (!before_registration) { vs::register_table_function(*db.instance); }
      CreateScalarFunctionInfo info(different_builtin(name));
      info.SetSchema(DEFAULT_SCHEMA);
      info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
      auto& catalog    = Catalog::GetSystemCatalog(*con.context);
      auto transaction = CatalogTransaction::GetSystemTransaction(*db.instance);
      catalog.CreateFunction(transaction, info);
      con.context->RunFunctionInTransaction([&] {
        auto& schema = catalog.GetSchema(*con.context, DEFAULT_SCHEMA);
        schema.Scan(*con.context, CatalogType::SCALAR_FUNCTION_ENTRY, [&](CatalogEntry& entry) {
          if (entry.name != name) { return; }
          CHECK(entry.timestamp.load() == transaction.GetTransactionId());
          CHECK(entry.internal);
          CHECK_FALSE(entry.HasChild());
        });
      });
      if (before_registration) { vs::register_table_function(*db.instance); }
      auto allowed = host_string_functions(con);
      CHECK_FALSE((name == std::string("prefix") ? allowed.prefix.has_value()
                                                 : allowed.contains.has_value()));
      CHECK(query(con, "SELECT " + std::string(name) + "('abc','absent')")
              ->Collection()
              .GetValue(0, 0) == Value::BOOLEAN(true));
    }
  }
}

TEST_CASE("vortex string identity rejects transactional replacement and restores rollback",
          "[vortex][cpu][vortex_string_predicate]")
{
  for (auto const* name : {"prefix", "contains"}) {
    cpu_fixture f;
    f.write("SELECT * FROM (VALUES (0,'abc'),(1,'xyz'),(2,NULL),(3,'')) t(id,word)");
    std::string where = std::string(name) + "(word,'absent')";
    REQUIRE(host_string_functions(f).prefix);
    REQUIRE(host_string_functions(f).contains);
    f.con.BeginTransaction();
    replace_string_function(f, name);
    auto active = host_string_functions(f);
    CHECK_FALSE(
      (name == std::string("prefix") ? active.prefix.has_value() : active.contains.has_value()));
    CHECK(string_predicate_count(
            get_scan(*f.plan(where)).bind_data->Cast<vs::bind_data>().filters) == 0);
    f.compare("id,word", " WHERE " + where + " ORDER BY id");
    f.con.Rollback();
    auto rolled_back = host_string_functions(f);
    CHECK((name == std::string("prefix") ? rolled_back.prefix.has_value()
                                         : rolled_back.contains.has_value()));
    Connection snapshot(f.db);
    snapshot.BeginTransaction();
    query(snapshot, "SELECT " + std::string(name) + "('abc','a')");
    f.con.BeginTransaction();
    replace_string_function(f, name);
    f.con.Commit();
    auto old_snapshot = host_string_functions(snapshot);
    CHECK_FALSE((name == std::string("prefix") ? old_snapshot.prefix.has_value()
                                               : old_snapshot.contains.has_value()));
    snapshot.Rollback();
    query(f.con, "SELECT 1");
    auto committed = host_string_functions(f);
    CHECK_FALSE((name == std::string("prefix") ? committed.prefix.has_value()
                                               : committed.contains.has_value()));
    check_string_pushdown(f, where, 0);
  }
}

TEST_CASE("vortex string plan copy and restore discard stale prefilters after replacement",
          "[vortex][cpu][vortex_string_predicate]")
{
  cpu_fixture f;
  f.write("SELECT * FROM (VALUES (0,'abc'),(1,'xyz'),(2,''),(3,NULL)) t(id,word)");
  std::string where = "id<3 AND (contains(word,'a') OR id=0)";
  auto prepared     = f.con.Prepare("SELECT id,word FROM " + f.scan() +
                                " WHERE id<3 AND (contains(word,$1) OR id=0) ORDER BY id");
  REQUIRE_FALSE(prepared->HasError());
  f.con.BeginTransaction();
  Parser parser = Parser::GetBuiltinParser();
  parser.ParseQuery("SELECT id,word FROM " + f.scan() + " WHERE " + where + " ORDER BY id");
  Planner planner(*f.con.context);
  planner.CreatePlan(std::move(parser.statements[0]));
  Optimizer optimizer(*planner.binder, *f.con.context);
  auto original = optimizer.Optimize(std::move(planner.plan));
  original->ResolveOperatorTypes();
  auto expected_bind = get_scan(*original).bind_data->Copy();
  auto& remaining    = expected_bind->Cast<vs::bind_data>().filters;
  REQUIRE(string_predicate_count(remaining) == 1);
  remaining.erase(std::remove_if(remaining.begin(), remaining.end(), contains_string_predicate),
                  remaining.end());
  REQUIRE_FALSE(remaining.empty());
  REQUIRE(has_residual(*original));
  MemoryStream bytes;
  BinarySerializer::Serialize(*original, bytes);
  f.con.Commit();
  f.con.BeginTransaction();
  replace_string_function(f, "contains");
  f.con.Commit();
  f.con.BeginTransaction();
  auto copy = original->Copy(*f.con.context);
  bytes.Rewind();
  bound_parameter_map_t parameters;
  auto restored =
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
  f.con.Commit();
  auto expected = query(f.con, "SELECT id,word FROM reference WHERE " + where + " ORDER BY id");
  REQUIRE(expected->RowCount() == 3);
  for (auto* plan : {&copy, &restored}) {
    auto const& data = get_scan(**plan).bind_data->Cast<vs::bind_data>();
    CHECK(string_predicate_count(data.filters) == 0);
    CHECK(expected_bind->Equals(data));
    CHECK(retains_filter(**plan, get_scan(**plan), 1));
    (*plan)->ResolveOperatorTypes();
    auto actual = f.con.Query(make_uniq<LogicalPlanStatement>(std::move(*plan)));
    compare_results(*actual, *expected);
  }
  vector<Value> values{Value("a")};
  auto rebound = prepared->Execute(values);
  compare_results(*rebound, *expected);
  check_string_pushdown(f, "contains(word,'absent')", 0);
}

TEST_CASE("vortex string plan copy and restore tolerate replacement between deserializers",
          "[vortex][cpu][vortex_string_predicate]")
{
  for (bool logical_copy : {false, true}) {
    INFO(logical_copy);
    cpu_fixture f;
    f.write("SELECT * FROM (VALUES (0,'abc'),(1,'xyz'),(2,''),(3,NULL)) t(id,word)");
    restore_probe::install(f);
    auto source       = "vortex_restore_probe(" + sql_literal(f.path) + ")";
    std::string where = "id<3 AND (prefix(word,'a') OR id=0)";
    f.con.BeginTransaction();
    Parser parser = Parser::GetBuiltinParser();
    parser.ParseQuery("SELECT id,word FROM " + source + " WHERE " + where + " ORDER BY id");
    Planner planner(*f.con.context);
    planner.CreatePlan(std::move(parser.statements[0]));
    Optimizer optimizer(*planner.binder, *f.con.context);
    auto original = optimizer.Optimize(std::move(planner.plan));
    original->ResolveOperatorTypes();
    REQUIRE(has_residual(*original));
    auto expected_bind = get_scan(*original).bind_data->Copy();
    auto& remaining    = expected_bind->Cast<vs::bind_data>().filters;
    REQUIRE(string_predicate_count(remaining) == 1);
    remaining.erase(std::remove_if(remaining.begin(), remaining.end(), contains_string_predicate),
                    remaining.end());
    REQUIRE_FALSE(remaining.empty());
    MemoryStream bytes;
    BinarySerializer::Serialize(*original, bytes);
    restore_probe::replace_after_scan = true;
    unique_ptr<LogicalOperator> restored;
    if (logical_copy) {
      restored = original->Copy(*f.con.context);
    } else {
      bytes.Rewind();
      bound_parameter_map_t parameters;
      restored =
        BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *f.con.context, parameters);
    }
    CHECK(restore_probe::replacements == 1);
    auto const& data = get_scan(*restored).bind_data->Cast<vs::bind_data>();
    CHECK(string_predicate_count(data.filters) == 0);
    CHECK(expected_bind->Equals(data));
    CHECK(retains_filter(*restored, get_scan(*restored), 1));
    f.con.Commit();
    auto expected = query(f.con, "SELECT id,word FROM reference WHERE " + where + " ORDER BY id");
    REQUIRE(expected->RowCount() == 3);
    restored->ResolveOperatorTypes();
    auto actual = f.con.Query(make_uniq<LogicalPlanStatement>(std::move(restored)));
    compare_results(*actual, *expected);
  }
}

namespace {
void c_string_callback(duckdb_function_info, duckdb_data_chunk input, duckdb_vector output)
{
  auto values = static_cast<bool*>(duckdb_vector_get_data(output));
  for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); ++row) {
    values[row] = true;
  }
}
void register_c_string_replacement(Connection& con, char const* name)
{
  auto function = duckdb_create_scalar_function();
  auto varchar  = duckdb_create_logical_type(DUCKDB_TYPE_VARCHAR);
  auto boolean  = duckdb_create_logical_type(DUCKDB_TYPE_BOOLEAN);
  duckdb_scalar_function_set_name(function, name);
  duckdb_scalar_function_add_parameter(function, varchar);
  duckdb_scalar_function_add_parameter(function, varchar);
  duckdb_scalar_function_set_return_type(function, boolean);
  duckdb_scalar_function_set_function(function, c_string_callback);
  // At this pin the C API connection handle is the Connection pointer itself.
  auto status =
    duckdb_register_scalar_function(reinterpret_cast<duckdb_connection>(&con), function);
  duckdb_destroy_scalar_function(&function);
  duckdb_destroy_logical_type(&varchar);
  duckdb_destroy_logical_type(&boolean);
  REQUIRE(status == DuckDBSuccess);
}
}  // namespace

TEST_CASE("vortex string identity declines C API replacement and unrelated overload changes",
          "[vortex][cpu][vortex_string_predicate]")
{
  for (bool before_registration : {true, false}) {
    for (auto const* name : {"prefix", "contains"}) {
      sirius::util::env_guard disabled{"SIRIUS_DISABLE", std::string("1")};
      DuckDB db;
      Connection con(db);
      if (!before_registration) { vs::register_table_function(*db.instance); }
      register_c_string_replacement(con, name);
      if (before_registration) { vs::register_table_function(*db.instance); }
      auto allowed = host_string_functions(con);
      CHECK_FALSE((name == std::string("prefix") ? allowed.prefix.has_value()
                                                 : allowed.contains.has_value()));
      CHECK(query(con, "SELECT " + std::string(name) + "('abc','absent')")
              ->Collection()
              .GetValue(0, 0) == Value::BOOLEAN(true));
    }
  }
  cpu_fixture f;
  f.write(
    "SELECT i::INTEGER id, CASE WHEN i%2=0 THEN 'abc' ELSE 'xyz' END word FROM range(4) t(i)");
  register_c_string_replacement(f.con, "contains");
  check_string_pushdown(f, "contains(word,'absent')", 0);
  f.con.context->RunFunctionInTransaction([&] {
    ScalarFunction overload("prefix",
                            {LogicalType::INTEGER, LogicalType::INTEGER},
                            LogicalType::BOOLEAN,
                            different_string_callback);
    CreateScalarFunctionInfo info(overload);
    info.SetSchema(DEFAULT_SCHEMA);
    info.on_conflict = OnCreateConflict::ALTER_ON_CONFLICT;
    Catalog::GetSystemCatalog(*f.con.context).CreateFunction(*f.con.context, info);
  });
  CHECK_FALSE(host_string_functions(f).prefix);
  check_string_pushdown(f, "prefix(word,'a')", 0);
  query(f.con, "CREATE SCHEMA custom");
  f.con.BeginTransaction();
  // Native registration in a user catalog requires the database marked modified.
  query(f.con, "CREATE TABLE custom.registration_marker(i INTEGER)");
  f.con.context->RunFunctionInTransaction([&] {
    CreateScalarFunctionInfo info(different_builtin("contains"));
    info.SetSchema("custom");
    info.internal = false;
    Catalog::GetCatalog(*f.con.context, INVALID_CATALOG).CreateFunction(*f.con.context, info);
  });
  f.con.Commit();
  check_string_pushdown(f, "custom.contains(word,'absent')", 0);
  check_string_pushdown(f, "array_contains([word],'abc')", 0);
}

TEST_CASE("Vortex bridge binds metadata and data to one retained generation",
          "[vortex][cpu][vortex_io_adapter]")
{
  cpu_fixture old_file, replacement;
  old_file.write("SELECT i::INTEGER id FROM range(4) t(i)");
  replacement.write("SELECT (i+100)::INTEGER id FROM range(4) t(i)");
  auto plan         = old_file.con.ExtractPlan("SELECT * FROM " + old_file.scan());
  auto& get         = get_scan(*plan);
  auto const& bound = get.bind_data->Cast<vs::bind_data>();
  REQUIRE(bound.reader_mode == vs::io_mode::uring_cached);
  REQUIRE(bound.retained_source);
  REQUIRE_FALSE(bound.source_generation().empty());
  CHECK(bound.source_generation() == bound.retained_source->generation());
  auto old_min = bound.statistics->get(0, VX_FILE_STAT_MIN);
  REQUIRE(old_min);
  CHECK(old_min->get<int32_t>() == 0);
  auto copy = get.bind_data->Copy();
  CHECK(copy->Cast<vs::bind_data>().retained_source == bound.retained_source);
  MemoryStream bytes;
  BinarySerializer::Serialize(*plan, bytes);
  std::filesystem::rename(replacement.path, old_file.path);
  CHECK_NOTHROW(bound.validate_source());
  auto old_stats = get.function.statistics(*old_file.con.context, get.bind_data.get(), 0);
  REQUIRE(old_stats);
  CHECK(NumericStats::Min(*old_stats) == Value::INTEGER(0));
  // Execute the already bound source directly: a new SQL bind would correctly
  // see the replacement, which would not prove metadata/data consistency.
  vector<idx_t> projection;
  TableFunctionInitInput init(get.bind_data.get(), vector<column_t>{0}, projection, nullptr);
  auto state = get.function.init_global(*old_file.con.context, init);
  TableFunctionInput input(get.bind_data.get(), nullptr, state.get());
  DataChunk result;
  result.Initialize(*old_file.con.context, get.returned_types);
  get.function.function(*old_file.con.context, input, result);
  REQUIRE(result.size() == 4);
  CHECK(result.GetValue(0, 0) == Value::INTEGER(0));
  CHECK(result.GetValue(0, 3) == Value::INTEGER(3));
  auto fresh_plan   = old_file.con.ExtractPlan("SELECT * FROM " + old_file.scan());
  auto const& fresh = get_scan(*fresh_plan).bind_data->Cast<vs::bind_data>();
  CHECK(fresh.source_generation() != bound.source_generation());
  CHECK(fresh.statistics->get(0, VX_FILE_STAT_MIN)->get<int32_t>() == 100);
  CHECK_FALSE(bound.Equals(fresh));
  old_file.con.BeginTransaction();
  bytes.Rewind();
  bound_parameter_map_t parameters;
  CHECK_THROWS_WITH(
    BinaryDeserializer::Deserialize<LogicalOperator>(bytes, *old_file.con.context, parameters),
    Catch::Matchers::ContainsSubstring("source generation changed"));
  old_file.con.Rollback();
}

TEST_CASE("Vortex shared source initializes once per device and closes independently",
          "[vortex][cpu][vortex_io_adapter]")
{
  cpu_fixture f;
  f.write("SELECT i::INTEGER id FROM range(4) t(i)");
  vs::query_sources sources(vs::io_mode::native_shared, f.path, nullptr);
  vs::query_sources other(vs::io_mode::native_shared, f.path, nullptr);
  std::promise<void> start;
  auto ready   = start.get_future().share();
  auto request = [&] {
    ready.wait();
    return sources.source(f.session, 0).row_count().value();
  };
  auto a = std::async(std::launch::async, request);
  auto b = std::async(std::launch::async, request);
  start.set_value();
  CHECK(a.get() == 4);
  CHECK(b.get() == 4);
  CHECK(sources.observations()->source_opens == 1);
  CHECK(sources.source(f.session, 1).row_count().value() == 4);
  CHECK(sources.observations()->source_opens == 2);
  auto cleanup = sources.cleanup();
  cleanup();
  CHECK_THROWS(sources.source(f.session, 0));
  CHECK_NOTHROW(cleanup());
  CHECK(other.source(f.session, 0).row_count().value() == 4);
  other.cleanup()();
  vs::query_sources missing(vs::io_mode::native_shared, f.path + ".missing", nullptr);
  CHECK_THROWS(missing.source(f.session, 0));
  CHECK_THROWS(
    missing.source(f.session, 0));  // failed initializer never leaves an unresolved promise
  missing.cleanup()();
}

TEST_CASE("Vortex bind cache preserves live raw footers under pressure",
          "[vortex][cpu][vortex_bind_cache]")
{
  cpu_fixture f;
  f.write("SELECT 1::INTEGER id");
  vs::testing::pin_scope scope;
  scope.integration_options.emplace();
  scope.integration_options->prepared_scans = false;

  auto bind = [&](std::string const& path) {
    auto plan = f.con.ExtractPlan("SELECT * FROM sirius_read_vortex(" + sql_literal(path) + ")");
    return get_scan(*plan).bind_data->Cast<vs::bind_data>().retained_source;
  };

  REQUIRE_FALSE(vs::current_pin_integration_options().prepared_scans);
  std::vector<std::shared_ptr<vs::retained_host_source>> retained{bind(f.path)};
  for (int i = 1; i < 128; ++i) {
    auto path = f.dir.directory + "/" + std::to_string(i) + ".vortex";
    std::filesystem::copy_file(f.path, path);
    retained.push_back(bind(path));
  }
  REQUIRE(retained.front());
  scope.integration_options->prepared_scans = true;
  REQUIRE(vs::current_pin_integration_options().prepared_scans);
  CHECK(bind(f.path) != bind(f.path));
  scope.integration_options->prepared_scans = false;
  CHECK(bind(f.path) == retained.front());

  auto overflow = f.dir.directory + "/overflow.vortex";
  std::filesystem::copy_file(f.path, overflow);
  retained.push_back(bind(overflow));
  scope.integration_options->prepared_scans = true;
  CHECK(bind(overflow) != bind(overflow));
  retained.clear();
  auto cached = bind(overflow);
  CHECK(bind(overflow) == cached);
}

TEST_CASE("Vortex metadata reopen does no I/O and unpinned scans reread segments",
          "[vortex][cpu][vortex_bind_cache]")
{
  auto const assembly = GENERATE(false, true);
  class counting_reader final : public ::vortex::HostReadSource {
   public:
    explicit counting_reader(std::shared_ptr<vs::retained_host_source> source)
      : source(std::move(source))
    {
    }
    uint64_t size() const override { return source->size(); }
    ::vortex::HostReadLimits limits() const override { return source->limits(); }
    void read_ranges(std::span<::vortex::HostReadRange> ranges) override
    {
      ++calls;
      source->read_ranges(ranges);
    }
    std::shared_ptr<vs::retained_host_source> source;
    std::atomic<size_t> calls{0};
  };
  cpu_fixture f;
  f.write("SELECT (i*17+3)::INTEGER id FROM range(17) t(i)");
  auto reader   = std::make_shared<counting_reader>(vs::retained_host_source::open(f.path));
  auto metadata = [&] {
    auto source = ::vortex::DataSource::from_read_source(f.session, reader);
    REQUIRE(reader->calls.load() > 0);
    return source.file_metadata();
  }();
  std::optional<::vortex::HostReadAssemblyLimits> limits;
  if (assembly) limits = ::vortex::HostReadAssemblyLimits{16 * 1024 * 1024, 64 * 1024 * 1024};
  // The small file's initial read covered its data as well as the footer. Even this
  // case must read segments again after the original source has gone away.
  for (int iteration = 0; iteration < 2; ++iteration) {
    auto const before = reader->calls.load();
    auto source       = ::vortex::DataSource::from_read_source(f.session, reader, metadata, limits);
    CHECK(reader->calls.load() == before);
    idx_t rows = 0;
    auto scan  = source.scan({.ordered = true});
    for (auto& partition : scan.partitions()) {
      auto stream = std::move(partition).into_arrow_stream();
      ArrowSchemaWrapper schema;
      REQUIRE(stream.raw()->get_schema(stream.raw(), &schema.arrow_schema) == 0);
      while (true) {
        ArrowArrayWrapper batch;
        REQUIRE(stream.raw()->get_next(stream.raw(), &batch.arrow_array) == 0);
        if (!batch.arrow_array.release) break;
        REQUIRE(batch.arrow_array.n_children == 1);
        auto const& column = *batch.arrow_array.children[0];
        auto const* values = static_cast<int32_t const*>(column.buffers[1]);
        for (int64_t row = 0; row < batch.arrow_array.length; ++row) {
          CHECK(values[column.offset + row] == rows * 17 + 3);
          ++rows;
        }
      }
    }
    CHECK(rows == 17);
    CHECK(reader->calls.load() > before);
  }
}
