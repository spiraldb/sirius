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

#include "data/encoded_pin_representation.hpp"
#include "op/scan/vortex_gpu_ingestible.hpp"
#include "planner/dynamic_filter/build_key_domain.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "vortex_scan/encoded_pin.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <duckdb/common/arrow/arrow_converter.hpp>
#include <duckdb/common/arrow/arrow_wrapper.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/planner.hpp>

#include <filesystem>
#include <functional>
#include <string>

namespace {
using namespace duckdb;
using sirius::test::sql_literal;

LogicalGet* find_vortex_scan(LogicalOperator& plan)
{
  if (plan.type == LogicalOperatorType::LOGICAL_GET) {
    auto& get = plan.Cast<LogicalGet>();
    if (get.function.GetName() == "sirius_read_vortex") { return &get; }
  }
  for (auto& child : plan.children) {
    if (auto* get = find_vortex_scan(*child)) { return get; }
  }
  return nullptr;
}

class VortexGpuFixture : public sirius::test::GpuExecutionFixture {
 public:
  sirius::test::scoped_temp_directory dir;
  std::string path = dir.directory + "/fixture.vortex";
  ::vortex::Session writer_session;

  std::string source() const { return "sirius_read_vortex(" + sql_literal(path) + ")"; }

  void compare_empty_scan(std::string const& sql, bool count_only = false)
  {
    auto plan = con->ExtractPlan(sql);
    REQUIRE(find_vortex_scan(*plan));
    run_ok("SET gpu_execution = false");
    auto expected = con->Query(sql);
    REQUIRE_FALSE(expected->HasError());
    REQUIRE(expected->RowCount() == (count_only ? 1 : 0));
    if (expected->RowCount()) {
      REQUIRE(expected->Collection().GetValue(0, 0) == Value::BIGINT(0));
    }
    run_ok("SET gpu_execution = true");
    compare_gpu_vs_cpu(sql);
  }

  void write(std::string const& sql, std::function<void(ArrowSchema&)> const& adjust_schema = {})
  {
    run_ok("SET gpu_execution = false");
    run_ok("CREATE TABLE reference AS " + sql);
    auto result = con->Query("SELECT * FROM reference");
    REQUIRE_FALSE(result->HasError());
    auto schema_for = [&](ArrowSchemaWrapper& schema) {
      ArrowConverter::ToArrowSchema(&schema.arrow_schema,
                                    result->GetTypes(),
                                    IdentifiersToStrings(result->GetNames()),
                                    result->client_properties);
      if (adjust_schema) { adjust_schema(schema.arrow_schema); }
    };
    ArrowSchemaWrapper schema;
    schema_for(schema);
    auto dtype = ::vortex::DataType::from_arrow(writer_session, &schema.arrow_schema);
    // Fixtures are written at test runtime through the Vortex C++ writer.
    auto writer = ::vortex::Writer::open(writer_session, path, dtype);
    while (auto chunk = result->Fetch()) {
      if (chunk->size() == 0) { break; }
      ArrowArrayWrapper array;
      ArrowSchemaWrapper batch_schema;
      schema_for(batch_schema);
      ArrowConverter::ToArrowArray(*chunk, &array.arrow_array, result->client_properties, {});
      auto batch = ::vortex::Array::from_arrow(
        writer_session, &array.arrow_array, &batch_schema.arrow_schema, false);
      writer.push(batch);
    }
    writer.finish();
    run_ok("SET gpu_execution = true");
  }

  // CUDA-flat fixture with fixed layout blocks, written through the Vortex CUDA writer.
  void write_cuda_flat(std::string const& sql,
                       std::size_t rows_per_block,
                       bool uncompressed = false)
  {
    run_ok("SET gpu_execution = false");
    run_ok("CREATE TABLE reference AS " + sql);
    auto result = con->Query("SELECT * FROM reference");
    REQUIRE_FALSE(result->HasError());
    ArrowSchemaWrapper schema;
    ArrowConverter::ToArrowSchema(&schema.arrow_schema,
                                  result->GetTypes(),
                                  IdentifiersToStrings(result->GetNames()),
                                  result->client_properties);
    auto session = ::vortex::cudf::make_session();
    auto dtype   = ::vortex::DataType::from_arrow(session, &schema.arrow_schema);
    auto writer =
      ::vortex::cudf::open_writer(session,
                                  path,
                                  dtype,
                                  {rows_per_block,
                                   uncompressed ? ::vortex::cudf::CompressionProfile::None
                                                : ::vortex::cudf::CompressionProfile::Cuda});
    while (auto chunk = result->Fetch()) {
      if (chunk->size() == 0) { break; }
      ArrowArrayWrapper array;
      ArrowSchemaWrapper batch_schema;
      ArrowConverter::ToArrowSchema(&batch_schema.arrow_schema,
                                    result->GetTypes(),
                                    IdentifiersToStrings(result->GetNames()),
                                    result->client_properties);
      ArrowConverter::ToArrowArray(*chunk, &array.arrow_array, result->client_properties, {});
      auto batch =
        ::vortex::Array::from_arrow(session, &array.arrow_array, &batch_schema.arrow_schema, false);
      writer.push(batch);
    }
    writer.finish();
    run_ok("SET gpu_execution = true");
  }
};
}  // namespace

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU scans TPC-H types, nulls and reordered projections",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write(
    "SELECT i::INTEGER id, (i*13)::BIGINT big, "
    "CASE WHEN i%7=0 THEN NULL ELSE (i%99)::DECIMAL(10,1) END small_dec, "
    "(i*1.25)::DECIMAL(15,2) price, (i*1.25)::DECIMAL(18,2) wide_dec, "
    "(i*1.25)::DECIMAL(30,2) huge_dec, "
    "CASE WHEN i%5=0 THEN NULL ELSE DATE '1992-01-01'+(i%730)::INTEGER END ship_day, "
    "CASE WHEN i%3=0 THEN NULL ELSE 'ship-'||(i%17)::VARCHAR END ship_label, "
    "CASE WHEN i%11=0 THEN NULL ELSE (i%2=0) END flag, "
    "(i*0.5)::FLOAT f, (i*0.25)::DOUBLE d, "
    "CASE WHEN i%13=0 THEN NULL ELSE TIMESTAMP '2020-01-01'+i*INTERVAL '1 second' END ts "
    "FROM range(10001) t(i)");
  compare_gpu_vs_cpu("SELECT * FROM " + source());
  compare_gpu_vs_cpu("SELECT ship_label, ship_day, id, price, id FROM " + source());
  compare_gpu_vs_cpu(
    "SELECT COUNT(*), COUNT(ship_label), SUM(big), MIN(ship_day), MAX(price) FROM " + source());
  // Ordinary extension registration and replacement scan, with GPU on.
  compare_gpu_vs_cpu("SELECT id, ship_label FROM " + sql_literal(path) + " WHERE id > 9900");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU projections use file names behind deduplicated SQL names",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  SECTION("case-insensitively equal root names")
  {
    write("SELECT i::INTEGER X, (i*2)::INTEGER y, (i*3)::INTEGER z FROM range(17) t(i)",
          [](ArrowSchema& schema) { schema.children[2]->name = "x"; });
    compare_gpu_vs_cpu("SELECT x_1, X FROM " + source());
    compare_gpu_vs_cpu("SELECT X FROM " + source() + " WHERE x_1>21");
  }
  SECTION("empty root field name")
  {
    write("SELECT i::INTEGER id, (i*2)::INTEGER item_value FROM range(17) t(i)",
          [](ArrowSchema& schema) { schema.children[0]->name = ""; });
    compare_gpu_vs_cpu("SELECT item_value, v0 FROM " + source());
    compare_gpu_vs_cpu("SELECT item_value FROM " + source() + " WHERE v0>7");
  }
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU declines only unsupported read columns at plan time",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write(
    "SELECT i::INTEGER id, CASE WHEN i%3=0 THEN NULL ELSE '\\x0102'::BLOB END bytes "
    "FROM range(17) t(i)");
  expect_plan_fallback_matches_cpu("SELECT bytes FROM " + source());
  expect_plan_fallback_matches_cpu("SELECT id FROM " + source() + " WHERE bytes IS NOT NULL");
  compare_gpu_vs_cpu("SELECT id FROM " + source());
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + source());
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU declines unsafe nested carriers before execution",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write(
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
    expect_plan_fallback_matches_cpu("SELECT " + std::string(column) + " FROM " + source());
  }
  compare_gpu_vs_cpu("SELECT id FROM " + source());
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU scans admitted nested columns including empty results",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  bool const empty = GENERATE(false, true);
  CAPTURE(empty);
  write(
    "SELECT i::INTEGER id, CASE WHEN i%2=0 THEN 'present' ELSE 'presenz' END marker, "
    "{'a': i::INTEGER, 's': 'row-'||i} nested_col, "
    "[i::INTEGER, NULL::INTEGER] li, "
    "[i::INTEGER, NULL::INTEGER]::INTEGER[2] ar, "
    "[1.23::DECIMAL(9,2)] list_decimal, "
    "{'a': 1.23::DECIMAL(9,2), 'b': i::INTEGER} struct_decimal, "
    "CASE WHEN i%3=0 THEN []::VARCHAR[] ELSE ['row-'||i, NULL, ''] END list_string, "
    "[{'a': i::INTEGER, 's': 'row-'||i}] list_struct, "
    "{'a': i::INTEGER, 's': ['row-'||i, NULL, '']} struct_list, "
    "[['row-'||i, NULL, ''], []::VARCHAR[]] nested_list, "
    "[]::VARCHAR[] empty_list_string "
    "FROM range(" +
    std::string(empty ? "0" : "17") + ") t(i)");
  std::string const projection =
    "nested_col, li, ar, list_decimal, struct_decimal, list_string, list_struct, "
    "struct_list, nested_list, empty_list_string";
  compare_gpu_vs_cpu("SELECT " + projection + " FROM " + source());
  // A scalar pushed predicate empties a real split; nested output still needs
  // correctly typed empty children in the ingestible's no-batch path.
  compare_empty_scan("SELECT " + projection + " FROM " + source() + " WHERE marker='presenu'");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU narrows flat i128 decimals with and without pushed filters",
                 "[integration][gpu_execution][vortex][vortex_gpu][decimal_i128]")
{
  path =
    (std::filesystem::path(__FILE__).parent_path() / "data/vortex/decimal_i128.vortex").string();
  REQUIRE(std::filesystem::exists(path));
  for (auto const* where : {"", " WHERE id >= 2"}) {
    auto const sql = "SELECT id, d9, d15 FROM " + source() + where;
    auto plan      = con->ExtractPlan(sql);
    auto* get      = find_vortex_scan(*plan);
    REQUIRE(get);
    if (std::string(where).size()) {
      // Prove the WHERE reaches Vortex as a nontrivial mask, including a NULL
      // decimal row, rather than only filtering the uploaded table in Sirius.
      REQUIRE_FALSE(get->bind_data->Cast<sirius::vortex_scan::bind_data>().filters.empty());
    }
    // Includes exact CPU equality and execution counters requiring no fallback.
    compare_gpu_vs_cpu(sql);
  }
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU declines nested null predicates at plan time",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write(
    "SELECT i::INTEGER id, "
    "CASE WHEN i%3=0 THEN NULL ELSE [i::INTEGER, i::INTEGER+1] END li, "
    "(CASE WHEN i%3=0 THEN NULL ELSE [i::INTEGER, i::INTEGER+1] END)::INTEGER[2] ar "
    "FROM range(9) t(i)");
  SECTION("list null predicate")
  {
    expect_plan_fallback_matches_cpu("SELECT id FROM " + source() + " WHERE li IS NOT NULL");
  }
  SECTION("array null predicate in a disjunction")
  {
    expect_plan_fallback_matches_cpu("SELECT id FROM " + source() + " WHERE ar IS NULL OR id=1");
  }
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU string predicates preserve residuals and filter-only projections",
                 "[integration][gpu_execution][vortex][vortex_string_predicate_gpu]")
{
  write(
    "SELECT i::INTEGER id, CASE WHEN i%7=0 THEN NULL "
    "WHEN i%3=0 THEN 'Abc' WHEN i%3=1 THEN 'abc-tail' ELSE 'xabc' END word "
    "FROM range(6001) t(i)");
  for (auto const* where : {"prefix(word,'abc')",
                            "contains(word,'bc')",
                            "word LIKE 'abc%'",
                            "word NOT LIKE '%bc%'",
                            "NOT contains(word,'bc') OR word IS NULL",
                            "word LIKE 'a_c%'"}) {
    INFO(where);
    auto plan = con->ExtractPlan("SELECT id FROM " + source() + " WHERE " + where);
    auto* get = find_vortex_scan(*plan);
    REQUIRE(get);
    idx_t strings                                                    = 0;
    std::function<void(sirius::vortex_scan::predicate const&)> count = [&](auto const& filter) {
      strings += filter.string_function != sirius::vortex_scan::string_predicate::none;
      for (auto const& child : filter.children) {
        count(child);
      }
    };
    for (auto const& filter : get->bind_data->Cast<sirius::vortex_scan::bind_data>().filters) {
      count(filter);
    }
    CHECK(strings == (std::string(where) == "word LIKE 'a_c%'" ? 0 : 1));
    compare_gpu_vs_cpu("SELECT id FROM " + source() + " WHERE " + where);
  }
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU dynamic join filters keep exact join results",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write("SELECT i::INTEGER id, (i*3)::INTEGER payload, (i%11)::INTEGER k FROM range(10001) t(i)");
  run_ok("SET gpu_execution=false");
  // Select on a separate column so static transitive key filters cannot do
  // the dynamic consumer's work before publication.
  run_ok("CREATE TABLE keys AS SELECT i::INTEGER k, i<2 keep_key FROM range(11) t(i)");
  run_ok("CHECKPOINT");
  sirius::test::scoped_sirius_setting dynamic_filters(*con, "enable_dynamic_filter", true);
  sirius::test::scoped_sirius_setting zone_map_setting(
    *con, "enable_dynamic_zone_map_filter", false);
  auto ctx    = sirius::test::get_registered_sirius_context(*con);
  auto before = ctx->get_dynamic_filter_stats_snapshot();
  // The target's key ordinal differs from its file column index (k is third).
  compare_gpu_vs_cpu("SELECT v.k, v.id FROM " + source() +
                     " v JOIN (SELECT k FROM keys WHERE keep_key) b USING(k)");
  auto after = ctx->get_dynamic_filter_stats_snapshot();
  CHECK(after.producers_enabled > before.producers_enabled);
  CHECK(after.filters_pushed > before.filters_pushed);
  CHECK(after.membership_filters_built > before.membership_filters_built);
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU default writer preserves patched ALP float lists",
                 "[integration][gpu_execution][vortex][vortex_gpu][alp_lists]")
{
  write(
    "SELECT i::INTEGER id, "
    "[(CASE WHEN i%7=0 THEN NULL ELSE (i-4000)*0.25 END)::FLOAT, "
    "NULL::FLOAT, ((i-4000)*0.25)::FLOAT] floats FROM range(8193) t(i)");
  compare_gpu_vs_cpu("SELECT * FROM " + source());
  sirius::test::scoped_sirius_setting tiny_batches(
    *con, "scan_task_batch_size", std::uint64_t{128});
  compare_gpu_vs_cpu("SELECT id, floats FROM " + source() + " WHERE id>=17 AND id%3=0");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU unpushed NULL membership residuals preserve matches",
                 "[integration][gpu_execution][vortex][vortex_gpu][in_list][pr14_cleanup_gpu]")
{
  write(
    "SELECT i::INTEGER id, CASE WHEN i%7=0 THEN NULL ELSE i%11 END n, "
    "CASE WHEN i%7=0 THEN NULL ELSE 'row-'||(i%11) END row_label FROM range(2100) t(i)");
  for (auto const* where : {"(n+1) IN (3,5,NULL)",
                            "(n+1) NOT IN (3,5,NULL)",
                            "(n+1) NOT IN (3,5)",
                            "(n+1) IN (3,NULL) OR id=9",
                            "row_label IN ('row-5',NULL)",
                            "row_label NOT IN ('row-5',NULL)",
                            "(n+1) IN (NULL)",
                            "(n+1) NOT IN (NULL)"}) {
    INFO(where);
    compare_gpu_vs_cpu("SELECT id, n FROM " + source() + " WHERE " + where);
  }
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex bounded GPU scans preserve range and membership residuals",
                 "[integration][gpu_execution][vortex][vortex_gpu]")
{
  write(
    "SELECT i::INTEGER id, (i % 23)::INTEGER k, (i * 0.01)::DECIMAL(14,2) price "
    "FROM range(10001) t(i)");
  sirius::test::scoped_sirius_setting small_batches(
    *con, "scan_task_batch_size", std::uint64_t{128});
  compare_gpu_vs_cpu("SELECT price, id, price FROM " + source() +
                     " WHERE id>=4096 AND id<4300 AND k IN (3,7,19)");
  compare_empty_scan("SELECT price FROM " + source() + " WHERE id%10001=10000 AND k=0");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex host and GPU pins honor session compression and per-call overrides",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  auto const* tier            = GENERATE("gpu", "host");
  bool const session_encoded  = GENERATE(true, false);
  bool const override_setting = GENERATE(false, true);
  bool const encoded          = override_setting ? !session_encoded : session_encoded;
  write_cuda_flat(
    "SELECT i::INTEGER id, (i % 5)::INTEGER k, "
    "CASE WHEN i%7=0 THEN NULL ELSE 'row-'||(i%37) END row_label "
    "FROM range(8192) t(i)",
    2048);
  sirius::test::scoped_sirius_setting compression(*con, "pin_table_compression", session_encoded);
  run_ok("SET pin_table_compression_min_table_device_fraction = 0");
  run_ok("SET pin_table_prove_unique_keys = true");
  run_ok("SET enable_pinned_zone_map_pruning = true");
  run_ok("SET enable_compressed_materialization = true");
  std::string const override_sql =
    override_setting ? std::string(", compression => ") + (encoded ? "true" : "false") : "";
  run_ok("CALL pin_table(" + sql_literal(path) + ", format => 'vortex', tier => '" + tier +
         "', name => 'vortex_options', cols => ['row_label','id']" + override_sql + ")");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  bool found    = false;
  manager.visit_pinned_entries([&](std::string_view name, auto const& entry) {
    if (name != "vortex_options") return true;
    found = true;
    if (std::string_view(tier) == "gpu") {
      CHECK(entry.device_chunks.empty() == !encoded);
      CHECK(entry.data_batches_by_column.empty() == encoded);
    } else {
      REQUIRE_FALSE(entry.host_chunks.empty());
      CHECK((dynamic_cast<sirius::encoded_pin_representation const*>(
               entry.host_chunks.front().get()) != nullptr) == encoded);
    }
    if (!encoded) {
      REQUIRE(entry.proven_unique_columns.size() == 2);
      CHECK_FALSE(entry.proven_unique_columns[0]);
      CHECK(entry.proven_unique_columns[1]);
      REQUIRE_FALSE(entry.column_storage.empty());
      for (std::size_t chunk = 0; chunk < entry.column_storage.size(); ++chunk) {
        REQUIRE(entry.column_storage[chunk].size() == 2);
        CHECK(entry.column_storage[chunk][1].narrowed);
        CHECK(entry.zone_maps.cell(1, chunk) != nullptr);
      }
    }
    return false;
  });
  REQUIRE(found);
  compare_gpu_vs_cpu("SELECT id,row_label,id FROM " + source() +
                     " WHERE id>500 AND row_label IN ('row-3','row-8',NULL)");
  run_ok("CALL unpin_table('vortex_options')");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex decoded host subset retains COUNT(*) input across carrier OOM",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  write_cuda_flat("SELECT i::INTEGER id, (i*7)::INTEGER payload FROM range(1024) t(i)", 1024);
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'host', compression => false, "
         "name => 'count_subset', cols => ['payload'])");
  sirius::vortex_scan::testing::pin_scope fault;
  fault.reject_file_scans             = true;
  fault.fail_count_carrier_allocation = true;
  compare_gpu_vs_cpu("SELECT COUNT(*) FROM " + source());
  CHECK(fault.count_carrier_attempts == 2);
  CHECK(fault.file_scan_attempts == 0);
  run_ok("CALL unpin_table('count_subset')");
}

TEST_CASE("Vortex automatic compression sizes whole-file validity masks without narrowing",
          "[vortex_pin]")
{
  using sirius::vortex_scan::padded_validity_bytes;
  CHECK(padded_validity_bytes(0) == 0);
  CHECK(padded_validity_bytes(512) == 64);
  CHECK(padded_validity_bytes(513) == 128);
  CHECK(padded_validity_bytes(1ULL << 31) == (1ULL << 28));
  CHECK(padded_validity_bytes((1ULL << 32) + 1) == (1ULL << 29) + 64);
  CHECK(padded_validity_bytes(UINT64_MAX) == (1ULL << 61));
}

TEST_CASE_METHOD(
  VortexGpuFixture,
  "Vortex GPU pins honor pin_table_compression_min_table_device_fraction like Simpatico",
  "[integration][gpu_execution][vortex][vortex_pin]")
{
  write_cuda_flat(
    "SELECT i::INTEGER id, CASE WHEN i%5=0 THEN NULL ELSE 'v-'||(i%19) END label "
    "FROM range(4096) t(i)",
    2048);
  run_ok("SET pin_table_compression = true");
  run_ok("SET pin_table_compression_min_table_device_fraction = 0.05");
  run_ok("SET pin_table_prove_unique_keys = true");

  // Automatic GPU pin below 5% of GPU memory pins decoded and proves unique keys.
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'gpu', name => 'small_gpu_auto')");
  auto& manager  = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  bool found_gpu = false;
  manager.visit_pinned_entries([&](std::string_view name, auto const& entry) {
    if (name != "small_gpu_auto") return true;
    found_gpu = true;
    CHECK(entry.device_chunks.empty());
    CHECK_FALSE(entry.data_batches_by_column.empty());
    REQUIRE(entry.proven_unique_columns.size() == 2);
    CHECK(entry.proven_unique_columns[0]);
    return false;
  });
  REQUIRE(found_gpu);
  compare_gpu_vs_cpu("SELECT id, label FROM " + source() + " WHERE id < 20");
  run_ok("CALL unpin_table('small_gpu_auto')");

  // Explicit compression => true overrides the size gate on GPU, and host pins are not gated.
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'gpu', compression => true, name => 'small_gpu_forced')");
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'host', name => 'small_host_auto')");
  bool found_forced = false, found_host = false;
  manager.visit_pinned_entries([&](std::string_view name, auto const& entry) {
    if (name == "small_gpu_forced") {
      found_forced = true;
      CHECK_FALSE(entry.device_chunks.empty());
      CHECK(entry.data_batches_by_column.empty());
    } else if (name == "small_host_auto") {
      found_host = true;
      REQUIRE_FALSE(entry.host_chunks.empty());
      CHECK(dynamic_cast<sirius::encoded_pin_representation const*>(
              entry.host_chunks.front().get()) != nullptr);
    }
    return true;
  });
  REQUIRE(found_forced);
  REQUIRE(found_host);
  run_ok("CALL unpin_table('small_gpu_forced')");
  run_ok("CALL unpin_table('small_host_auto')");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex batch fixtures preserve the row range across GPU and CPU",
                 "[integration][gpu_execution][vortex][vortex_batch_gpu][.qualification]")
{
  auto const* fixture = GENERATE("batch_transport.vortex", "batch_policy.vortex");
  path = (std::filesystem::path(__FILE__).parent_path() / "data/vortex" / fixture).string();
  if (!std::filesystem::exists(path)) { SKIP("Missing optional Vortex fixture: " << path); }
  sirius::test::scoped_sirius_setting small_batches(
    *con, "scan_task_batch_size", std::uint64_t{1} << 20);
  compare_gpu_vs_cpu("SELECT count(*), sum(id), min(payload), max(payload) FROM " + source() +
                     " WHERE id>=25000 AND id<195000");
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex encoded pins defer distinct membership keys behind a selective range",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  write_cuda_flat(
    "SELECT (i%43)::INTEGER source_key, (i%61)::INTEGER group_key, "
    "i::INTEGER sample_at FROM range(1024) t(i)",
    1024);
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'gpu', compression => true, name => 'range_pin')");
  auto& manager = sirius::test::get_registered_sirius_context(*con)->get_scan_manager();
  std::unique_ptr<sirius::encoded_pin_representation> projected;
  manager.visit_pinned_entries([&](std::string_view name, auto const& entry) {
    if (name != "range_pin") return true;
    REQUIRE_FALSE(entry.device_chunks.empty());
    REQUIRE(entry.device_chunks.front().encoded);
    std::size_t const slots[]{0, 1, 2};
    projected = entry.device_chunks.front().encoded->select_columns(slots);
    return false;
  });
  REQUIRE(projected);

  // Only probe placement is tested here. No callback is invoked until a decode.
  std::vector<std::vector<sirius::membership_probe>> probes(3);
  probes[0].emplace_back();
  probes[1].emplace_back();
  CHECK(projected->set_membership_probes(probes, 1));
  sirius::pushdown_request request;
  request.columns.resize(3);
  request.columns[2].range = sirius::decode_range{13, 17};
  projected->set_decode_request(request);
  CHECK_FALSE(projected->set_membership_probes(probes, 2));
  probes[1].clear();
  CHECK(projected->set_membership_probes(probes, 3));
  probes[1].emplace_back();
  CHECK_FALSE(projected->set_membership_probes(probes, 4));
  // Two probes targeting the same decoded key still require only one column.
  probes[1].clear();
  probes[0].emplace_back();
  CHECK(projected->set_membership_probes(probes, 5));
  projected.reset();
  run_ok("CALL unpin_table('range_pin')");
}

TEST_CASE("Vortex callback failures retain their own exception", "[vortex_pin_pool]")
{
  sirius::vortex_scan::testing::pin_scope witness;
  witness.before_pool_allocate = [](std::size_t bytes) {
    throw std::runtime_error("callback failure " + std::to_string(bytes));
  };
  auto const messages = sirius::vortex_scan::testing::pool_callback_failure_messages();
  REQUIRE(messages.size() == 2);
  CHECK(messages[0] == "callback failure 17");
  CHECK(messages[1] == "callback failure 29");
}

TEST_CASE("Vortex callback failure registration cannot escape noexcept", "[vortex_pin_pool]")
{
  sirius::vortex_scan::testing::pin_scope witness;
  witness.before_pool_allocate = [](std::size_t) { throw std::runtime_error("allocation failed"); };
  witness.fail_pool_failure_registration = true;
  auto const messages = sirius::vortex_scan::testing::pool_callback_failure_messages();
  REQUIRE(messages.size() == 2);
  CHECK(messages[0] == "failure-token registration failed");
  CHECK(messages[1] == "failure-token registration failed");
}

TEST_CASE("Vortex discarded callback failures preserve other splits", "[vortex_pin_pool]")
{
  sirius::vortex_scan::testing::pin_scope witness;
  witness.before_pool_allocate = [](std::size_t bytes) {
    throw std::runtime_error("callback failure " + std::to_string(bytes));
  };
  CHECK(sirius::vortex_scan::testing::pool_callback_discarded_failures());
}

TEST_CASE("Vortex pin coverage ignores allocation alignment and rejects holes and overlaps",
          "[vortex_pin][vortex_pin_read_once][vortex_pin_coverage]")
{
  using sirius::vortex_scan::testing::validate_pin_coverage;
  // A/B merge globally, B/C merge per split. B/C spans two resident allocations.
  CHECK(sirius::vortex_scan::testing::mixed_alignment_pin_upload());
  CHECK_NOTHROW(validate_pin_coverage({{72, 440}, {512, 256}}, {{72, 184}, {256, 512}}));
  CHECK_THROWS(validate_pin_coverage({{72, 696}}, {{72, 184}, {257, 511}}));
  CHECK_THROWS(validate_pin_coverage({{72, 696}}, {{72, 185}, {256, 512}}));
  CHECK_THROWS(validate_pin_coverage({{72, 696}}, {{72, 696}, {72, 696}}));
  CHECK_THROWS(validate_pin_coverage({{72, 696}}, {{72, 697}}));
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex pin cleanup quarantines storage on synchronization failure",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  auto const* tier = GENERATE("gpu", "host");
  write_cuda_flat("SELECT (i*7+i%3)::INTEGER id FROM range(8192) t(i)", 4096);
  auto ctx               = sirius::test::get_registered_sirius_context(*con);
  auto& memory           = ctx->get_memory_manager();
  auto const host_before = sirius::vortex_scan::testing::live_host_allocations();
  auto const reserved_before =
    memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST);
  auto* gpu       = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU).front();
  auto* allocator = gpu->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  auto const device_before     = allocator->get_total_allocated_bytes();
  auto const quarantine_before = sirius::vortex_scan::testing::quarantined_resident_sets();
  auto released                = std::make_shared<std::promise<void>>();
  auto release_done            = released->get_future();
  sirius::vortex_scan::testing::pin_scope fault;
  fault.after_resident_release = released;
  fault.cleanup_sync_failures  = 2;
  fault.before_resident_open   = [] { throw std::runtime_error("injected resident open failure"); };
  duckdb::PinTableArgs args;
  args.path = path;
  args.tier = tier;
  args.name = "cleanup_pin";
  REQUIRE_THROWS_AS(sirius::vortex_scan::pin_encoded_table(*con->context, *ctx, args),
                    std::runtime_error);
  CHECK(release_done.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
  CHECK(sirius::vortex_scan::testing::quarantined_resident_sets() == quarantine_before + 1);
  if (std::string_view(tier) == "gpu") {
    CHECK(allocator->get_total_allocated_bytes() > device_before);
  } else {
    CHECK(sirius::vortex_scan::testing::live_host_allocations() > host_before);
    CHECK(memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST) >
          reserved_before);
  }
  // Each pin attempts retirement once. The first retry is still uncertain,
  // and the next succeeds. New residents must not signal the original promise.
  fault.after_resident_release.reset();
  fault.cleanup_sync_failures = 0;
  REQUIRE_THROWS_AS(sirius::vortex_scan::pin_encoded_table(*con->context, *ctx, args),
                    std::runtime_error);
  CHECK(release_done.wait_for(std::chrono::seconds(0)) == std::future_status::timeout);
  CHECK(sirius::vortex_scan::testing::quarantined_resident_sets() == quarantine_before + 1);
  REQUIRE_THROWS_AS(sirius::vortex_scan::pin_encoded_table(*con->context, *ctx, args),
                    std::runtime_error);
  REQUIRE(release_done.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
  release_done.get();
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(allocator->get_total_allocated_bytes() == device_before);
  CHECK(sirius::vortex_scan::testing::quarantined_resident_sets() == quarantine_before);
  CHECK(sirius::vortex_scan::testing::live_host_allocations() == host_before);
  CHECK(memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST) ==
        reserved_before);
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex host cleanup retains failed frees and their reservation during unwinding",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  write_cuda_flat("SELECT (i*7+i%3)::INTEGER id FROM range(8192) t(i)", 4096);
  auto ctx               = sirius::test::get_registered_sirius_context(*con);
  auto& memory           = ctx->get_memory_manager();
  auto const host_before = sirius::vortex_scan::testing::live_host_allocations();
  auto const reserved_before =
    memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST);
  sirius::vortex_scan::testing::pin_scope fault;
  auto const quarantine_before  = sirius::vortex_scan::testing::quarantined_resident_sets();
  fault.fail_host_buffer_insert = true;
  fault.fail_host_free          = GENERATE(false, true);
  duckdb::PinTableArgs args;
  args.path = path;
  args.tier = "host";
  args.name = "allocation_pin";
  REQUIRE_THROWS_AS(sirius::vortex_scan::pin_encoded_table(*con->context, *ctx, args),
                    std::bad_alloc);
  if (fault.fail_host_free) {
    CHECK(sirius::vortex_scan::testing::quarantined_resident_sets() == quarantine_before + 1);
    CHECK(sirius::vortex_scan::testing::live_host_allocations() == host_before + 1);
    CHECK(memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST) >
          reserved_before);
    fault.fail_host_free = false;
    REQUIRE_THROWS_AS(sirius::vortex_scan::pin_encoded_table(*con->context, *ctx, args),
                      std::bad_alloc);
  }
  CHECK(sirius::vortex_scan::testing::quarantined_resident_sets() == quarantine_before);
  CHECK(sirius::vortex_scan::testing::live_host_allocations() == host_before);
  CHECK(memory.get_total_reserved_memory_for_tier(cucascade::memory::Tier::HOST) ==
        reserved_before);
}

TEST_CASE_METHOD(VortexGpuFixture,
                 "Vortex GPU pins wire exists rewrite, build-key domain evidence, and delim CTEs",
                 "[integration][gpu_execution][vortex][vortex_pin]")
{
  write_cuda_flat(
    "SELECT (i%43)::BIGINT k, (i%17)::INTEGER v, (i%11)::INTEGER w, (i%3=0) late "
    "FROM range(1024) t(i)",
    512);
  auto const tbl              = source();
  std::string const q21_shape = "SELECT f.k, count(*) FROM " + tbl +
                                " f WHERE f.late "
                                "AND EXISTS (SELECT 1 FROM " +
                                tbl +
                                " g WHERE g.k = f.k AND g.v <> f.v) "
                                "AND NOT EXISTS (SELECT 1 FROM " +
                                tbl +
                                " g WHERE g.k = f.k AND g.v <> f.v AND g.w > g.v) GROUP BY f.k";

  auto count_exists_rewrites = [&](std::uint64_t budget) {
    sirius::test::scoped_sirius_setting no_rewrite(*con, "enable_exists_minmax_rewrite", false);
    auto& context          = *con->context;
    auto original_disabled = DBConfig::GetConfig(context).options.disabled_optimizers;
    auto& disabled         = DBConfig::GetConfig(context).options.disabled_optimizers;
    disabled.insert(OptimizerType::IN_CLAUSE);
    disabled.insert(OptimizerType::COMPRESSED_MATERIALIZATION);
    run_ok("BEGIN TRANSACTION");
    Parser parser(context);
    parser.ParseQuery(q21_shape);
    REQUIRE(!parser.statements.empty());
    Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    auto plan = Optimizer(*planner.binder, context).Optimize(std::move(planner.plan));
    auto const n =
      sirius::planner::rewrite_correlated_inequality_exists(context, *planner.binder, plan, budget);
    run_ok("COMMIT");
    DBConfig::GetConfig(context).options.disabled_optimizers = original_disabled;
    return n;
  };

  CHECK(count_exists_rewrites(1 << 20) == 2);
  run_ok("CALL pin_table(" + sql_literal(path) +
         ", format => 'vortex', tier => 'gpu', compression => true, name => 'q21_pin')");
  CHECK(count_exists_rewrites(1 << 20) == 0);
  CHECK(count_exists_rewrites(1 << 10) == 2);

  // Verify build_key_domain_evidence_for sees the pinned Vortex table's exact row count.
  {
    sirius::test::scoped_sirius_setting cpu(*con, "gpu_execution", false);
    run_ok("BEGIN TRANSACTION");
    auto plan =
      con->ExtractPlan("SELECT count(*) FROM " + tbl + " a JOIN " + tbl + " b ON a.k = b.k");
    REQUIRE(plan != nullptr);
    std::function<LogicalComparisonJoin*(LogicalOperator&)> find_join =
      [&](LogicalOperator& op) -> LogicalComparisonJoin* {
      if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
        return &op.Cast<LogicalComparisonJoin>();
      }
      for (auto& ch : op.children) {
        if (auto* j = find_join(*ch)) { return j; }
      }
      return nullptr;
    };
    auto* join = find_join(*plan);
    REQUIRE(join != nullptr);
    auto sirius_ctx = sirius::test::get_registered_sirius_context(*con);
    duckdb::SiriusContext::SlotGuard stable_registry(
      *sirius_ctx, *con->context, sirius::exec::query_admission::access::planning);
    auto const ev = sirius::planner::build_key_domain_evidence_for(
      *join, *con->context, sirius_ctx->get_scan_manager());
    REQUIRE(ev.size() == 1);
    CHECK(ev[0].cardinality == 1024);
    run_ok("COMMIT");
  }

  compare_gpu_vs_cpu(q21_shape + " ORDER BY f.k");
  compare_gpu_vs_cpu("WITH o AS MATERIALIZED (SELECT * FROM " + tbl +
                     " WHERE late) SELECT count(*), sum(q.m) FROM o JOIN (SELECT p.k, "
                     "(SELECT max(x.v) FROM " +
                     tbl + " x WHERE x.v <= p.v + 1 AND x.k = p.k) AS m FROM " + tbl +
                     " p) q ON o.k = q.k");
  run_ok("CALL unpin_table('q21_pin')");
}
