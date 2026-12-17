/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "op/scan/vortex_gpu_ingestible.hpp"
#include "op/sirius_physical_operator.hpp"
#include "pipeline/pipeline_build_context.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/query.hpp"
#include "query_id.hpp"
#include "scan_manager/readahead_scan_manager.hpp"
#include "util/env_guard.hpp"
#include "utils/telemetry_utils.hpp"
#include "vortex_scan/io_test_fixture.hpp"
#include "vortex_scan/lookahead.hpp"

#include <catch2/matchers/catch_matchers_string.hpp>
#include <duckdb.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>

using namespace sirius::test::vortex_io;
namespace scan = sirius::op::scan;
namespace sm   = sirius::scan_manager;
namespace {
std::string fixture_path()
{
#ifdef SIRIUS_PROJECT_ROOT
  return std::string(SIRIUS_PROJECT_ROOT) +
         "/test/cpp/integration/data/vortex/lookahead_chunks.vortex";
#else
  return (std::filesystem::path(__FILE__).parent_path().parent_path() /
          "integration/data/vortex/lookahead_chunks.vortex")
    .string();
#endif
}
class counting_reader : public ::vortex::HostReadSource {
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
struct metadata_fixture : fixture {
  sirius::util::env_guard disabled{"SIRIUS_DISABLE", std::string("1")};
  duckdb::DuckDB db;
  duckdb::Connection connection{db};
  ::vortex::Session session;
  std::shared_ptr<counting_reader> metadata_reader = std::make_shared<counting_reader>(retained);
  ::vortex::DataSource source = ::vortex::DataSource::from_read_source(session, metadata_reader);
  std::shared_ptr<vs::query_sources> sources =
    std::make_shared<vs::query_sources>(vs::io_mode::uring_cached, file.path, retained);
  metadata_fixture() : fixture(fixture_path()) { sources->prepare(ctx); }
  ~metadata_fixture() { sources->cleanup()(); }
  std::shared_ptr<vs::split_lookahead> planner(vs::lookahead_limits limits = {},
                                               bool enabled                = true,
                                               vs::io_mode mode = vs::io_mode::uring_cached,
                                               std::vector<std::string> fields = {"a.b"})
  {
    return std::make_shared<vs::split_lookahead>(
      enabled,
      mode,
      source,
      retained,
      sources,
      vs::lookahead_fields{"ordinary", std::move(fields), false},
      limits);
  }
  std::unique_ptr<scan::vortex_ingestible_table_info> info(size_t column = 0)
  {
    auto result                   = std::make_unique<scan::vortex_ingestible_table_info>();
    result->bind                  = duckdb::make_uniq<vs::bind_data>(file.path, session, source);
    result->bind->reader_mode     = vs::io_mode::uring_cached;
    result->bind->retained_source = retained;
    result->context               = connection.context.get();
    // bind_data's constructor captures native metadata; the real table-function
    // binder separately fills DuckDB's schema. Mirror this fixture's known schema.
    result->bind->names = {"a.b", "payload"};
    result->bind->types = {duckdb::LogicalType::UTINYINT, duckdb::LogicalType::UBIGINT};
    result->column_ids.emplace_back(column);
    result->output_arity           = 1;
    result->approximate_batch_size = 512;
    return result;
  }
  std::shared_ptr<scan::vortex_gpu_ingestible> ingestible(bool enabled, size_t column = 0)
  {
    auto input             = info(column);
    input->local_lookahead = enabled;
    return scan::make_ingestible(std::move(input));
  }
};
struct test_scan : sirius::op::sirius_physical_operator {
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  test_scan()
    : sirius::op::sirius_physical_operator(sirius::op::SiriusPhysicalOperatorType::GPU_SCAN, {}, 0)
  {
    operator_id = 1;
  }
};
struct single_scan_query {
  std::shared_ptr<const sirius::telemetry::telemetry_context> telemetry =
    sirius::test::make_test_telemetry_context();
  sirius::pipeline::pipeline_build_context ctx{nullptr, true};
  sirius::pipeline::sirius_pipeline_build_state build;
  std::unique_ptr<test_scan> scan = std::make_unique<test_scan>();
  std::unique_ptr<sirius::planner::query> query;
  single_scan_query()
  {
    auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(ctx);
    build.set_pipeline_source(*pipeline, *scan);
    auto id = sirius::make_query_id(1);
    query   = std::make_unique<sirius::planner::query>(
      std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>>{pipeline},
      telemetry->context(),
      id,
      sirius::telemetry::query_telemetry_info{quent::now_v7(), telemetry->worker_id().raw(), id});
  }
};
template <class Predicate>
bool eventually(Predicate condition)
{
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!condition()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::yield();
  }
  return true;
}
}  // namespace

TEST_CASE("Vortex lookahead fields preserve literal names and predicate staging",
          "[vortex_lookahead]")
{
  std::array<std::string, 3> names{"a.b", "*", "payload"};
  auto original = [&](size_t id) -> std::string_view { return names.at(id); };
  std::vector<scan::scan_plan::data_column> columns{{2, "alias"}, {0, "alias"}, {0, "alias"}};
  auto plain = vs::select_lookahead_fields(columns, {}, original);
  CHECK(plain.names == std::vector<std::string>{"payload", "a.b"});
  using E = duckdb::ExpressionType;
  vs::predicate leaf{E::COMPARE_EQUAL, 0};
  vs::predicate other{E::OPERATOR_IS_NULL, 1};
  vs::predicate not_leaf{E::OPERATOR_NOT, 0, {}, {leaf}};
  std::vector<vs::predicate> predicates{{E::CONJUNCTION_OR, 0, {}, {leaf, other, not_leaf}}};
  auto pushed = vs::select_lookahead_fields(columns, predicates, original);
  CHECK(pushed.names == std::vector<std::string>{"a.b", "*"});
  CHECK(pushed.stage == "native-predicate");
  vs::lookahead_limits limits;
  limits.native.max_field_name_bytes = 2;
  CHECK(vs::select_lookahead_fields(columns, {}, original, limits).refused);
  limits                   = {};
  limits.native.max_fields = 1;
  CHECK(vs::select_lookahead_fields(columns, predicates, original, limits).refused);
  predicates[0].type = E::INVALID;
  CHECK(vs::select_lookahead_fields(columns, predicates, original).refused);
  predicates.assign(4097, leaf);
  CHECK(vs::select_lookahead_fields(columns, predicates, original).refused);
  vs::predicate deep = leaf;
  for (int i = 0; i < 65; ++i)
    deep = {E::OPERATOR_NOT, 0, {}, {std::move(deep)}};
  predicates = {std::move(deep)};
  CHECK(vs::select_lookahead_fields(columns, predicates, original).refused);
}

TEST_CASE("Vortex final coalesced splits receive exact retained metadata without IO",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  for (bool enabled : {false, true}) {
    auto ingestible = f.ingestible(enabled);
    auto coalescer  = ingestible->create_batch_coalescer();  // deliberately before preparation
    auto provider   = ingestible->next_split_provider([&](auto const&) { return f.ctx; });
    auto root       = provider({});
    CHECK(root->fadvise_hints().empty());
    auto calls  = f.metadata_reader->calls.load();
    auto splits = coalescer->push(std::move(root));
    REQUIRE(splits.size() > 2);
    uint64_t expected_begin = 0;
    for (auto const& split : splits) {
      auto const& rows = dynamic_cast<scan::vortex_scan_info const&>(*split);
      CHECK(rows.row_begin == expected_begin);
      CHECK(rows.row_end > rows.row_begin);
      CHECK(rows.row_end - rows.row_begin <= 256);
      expected_begin = rows.row_end;
      if (!enabled)
        CHECK(split->fadvise_hints().empty());
      else {
        REQUIRE(split->fadvise_hints().size() == 1);
        auto const& ranges = split->fadvise_hints()[0].ranges;
        // lookahead_chunks.rs reads the expected offsets directly from the footer.
        CHECK(ranges.size() == (rows.row_begin < 10000 && rows.row_end > 10000 ? 2 : 1));
        CHECK(ranges.front().offset() == (rows.row_begin < 10000 ? 8 : 90368));
        CHECK(ranges.front().size() == 10172);
      }
    }
    CHECK(expected_begin == 20000);
    CHECK(coalescer->flush().empty());
    CHECK(f.metadata_reader->calls == calls);
    CHECK(f.ctx->physical_requests == 0);
    CHECK(ingestible->io_statistics()->source_opens == 0);
    CHECK(ingestible->lookahead_statistics()->attempted == (enabled ? splits.size() : 0));
    ingestible->query_io_cleanup()();
  }
}

TEST_CASE("Vortex lookahead ledgers refuse without partial hints and remain bounded",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  vs::lookahead_limits limits;
  limits.calls = 2;
  auto p       = f.planner(limits);
  REQUIRE(p->plan(0, 1).size() == 1);
  REQUIRE(p->plan(1, 2).size() == 1);
  for (int i = 0; i < 5000; ++i)
    CHECK(p->plan(2, 3).empty());
  CHECK(p->observations()->attempted == 2);
  CHECK(p->observations()->calls_exhausted == 5000);
  CHECK(p->observations()->range_capacity == 2);
  limits               = {};
  limits.range_records = 1;
  p                    = f.planner(limits);
  REQUIRE(p->plan(0, 1).size() == 1);
  CHECK(p->plan(1, 2).empty());
  CHECK(p->observations()->ranges_exhausted == 1);
  limits                  = {};
  limits.calls            = 1;
  limits.native.max_bytes = 1;
  p                       = f.planner(limits);
  CHECK(p->plan(0, 1).empty());
  CHECK(p->observations()->native_budget == 1);
  CHECK(p->plan(1, 2).empty());
  CHECK(p->observations()->attempted == 1);
  for (auto mode :
       {vs::io_mode::native_per_split, vs::io_mode::native_shared, vs::io_mode::uring_uncached}) {
    p = f.planner({}, true, mode);
    CHECK(p->plan(0, 1).empty());
    CHECK(p->observations()->attempted == 0);
  }
  p = f.planner({}, false);
  CHECK(p->plan(0, 1).empty());
  CHECK(p->observations()->disabled == 1);
  p = f.planner();
  CHECK(p->plan(0, 0).empty());
  CHECK_THROWS(p->plan(0, 20001));
  CHECK_THROWS(p->plan(5, 1));
  CHECK(f.ctx->physical_requests == 0);
}

TEST_CASE("Vortex retained hints survive path replacement and reject mutation",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  auto p        = f.planner();
  auto original = p->plan(0, 1);
  temporary_file replacement(fixture_path());
  std::filesystem::rename(replacement.path, f.file.path);
  auto retained = p->plan(0, 1);
  REQUIRE(retained.size() == 1);
  CHECK(retained[0].ranges[0].offset() == original[0].ranges[0].offset());
  auto fresh = vs::retained_host_source::open(f.file.path);
  CHECK(fresh->generation() != f.retained->generation());
  std::filesystem::remove(f.file.path);
  CHECK_NOTHROW(p->plan(0, 1));
  // Mutating the still-retained FD via /proc exercises the same generation boundary.
  auto fd =
    ::open(("/proc/self/fd/" + std::to_string(f.retained->object()->fd())).c_str(), O_WRONLY);
  REQUIRE(fd >= 0);
  char value = 'z';
  REQUIRE(::pwrite(fd, &value, 1, 8) == 1);
  timespec times[2]{{123, 456}, {123, 456}};
  REQUIRE(::futimens(fd, times) == 0);
  ::close(fd);
  CHECK_THROWS(p->plan(0, 1));
}

TEST_CASE("Vortex split publication lets real readahead finish before demand", "[vortex_lookahead]")
{
  uint64_t baseline_demand = 0;
  {
    metadata_fixture f;
    auto reader = f.reader(true);
    std::vector<uint8_t> bytes(10172);
    ::vortex::HostReadRange range{8, bytes.data(), bytes.size(), 0};
    reader.read_ranges({&range, 1});
    baseline_demand = f.ctx->physical_bytes;
    REQUIRE(baseline_demand > 0);
  }
  metadata_fixture f;
  auto ingestible = f.ingestible(true);
  auto provider   = ingestible->next_split_provider([&](auto const&) { return f.ctx; });
  auto coalescer  = ingestible->create_batch_coalescer();
  auto splits     = coalescer->push(provider({}));
  REQUIRE(splits.size() > 2);
  std::shared_ptr<scan::scan_info> first(std::move(splits[0]));
  std::shared_ptr<scan::scan_info> second(std::move(splits[1]));
  REQUIRE(first->fadvise_hints().size() == 1);
  CHECK(first->datasources()[0] != second->datasources()[0]);
  CHECK(first->datasources()[0] != f.base);
  CHECK(first->datasources()[0]->get_io_object().raw_file_cache_id() ==
        f.base->get_io_object().raw_file_cache_id());
  single_scan_query query;
  auto publisher = std::make_shared<sirius::event::query_event_publisher>();
  auto manager   = std::make_shared<sm::readahead_scan_manager>(*publisher, 1);
  manager->prepare_for_query(*query.query);
  scan::scan_operator_input input(first, manager, 1, 0);
  // Constructor ran fadvise + prepare before registration. No data IO yet.
  CHECK(first->prepare_for_prefetching(false).ready());
  CHECK(f.ctx->physical_bytes == 0);
  release_blocked_backend release_prefetch{f.ctx};
  f.ctx->block = true;
  manager->start(sm::prefetch_strategy::opportunistic);
  manager->on_task_queue_empty(0, {});
  REQUIRE(eventually([&] { return f.ctx->entered.try_wait(); }));
  CHECK(f.stats->batches == 0);  // consumer deliberately has not entered
  CHECK(f.ctx->physical_bytes == 0);
  f.ctx->block = false;
  f.ctx->release();
  REQUIRE(eventually(
    [&] { return manager->counters().outcome(sm::prefetch_outcome_kind::prefetched) == 1; }));
  auto prefetch_bytes = f.ctx->physical_bytes.load();
  REQUIRE(prefetch_bytes > 0);
  std::vector<uint8_t> actual(10172), expected(10172);
  ::vortex::HostReadRange expected_range{8, expected.data(), expected.size(), 0};
  f.retained->read_ranges({&expected_range, 1});
  auto reader = f.reader(true);
  ::vortex::HostReadRange range{8, actual.data(), actual.size(), 0};
  reader.read_ranges({&range, 1});
  auto demand_bytes = f.ctx->physical_bytes.load() - prefetch_bytes;
  CHECK(actual == expected);
  CHECK(demand_bytes == 0);
  CHECK(demand_bytes < baseline_demand);
  CHECK(prefetch_bytes + demand_bytes == baseline_demand);
  scan::scan_operator_input neighbor(second, manager, 1, 0);
  REQUIRE(eventually([&] {
    return manager->counters().outcome(sm::prefetch_outcome_kind::prefetched) +
             manager->counters().outcome(sm::prefetch_outcome_kind::nothing_to_issue) >=
           2;
  }));
  CHECK(f.ctx->physical_bytes == prefetch_bytes);
  manager->stop();
  ingestible->query_io_cleanup()();
  INFO("prefetch bytes=" << prefetch_bytes << " demand bytes=" << demand_bytes
                         << " off demand=" << baseline_demand);
}

TEST_CASE("Vortex metadata admission closes before late planning and cache teardown drains IO",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  auto admitted = f.sources->duplicate_for_lookahead();
  REQUIRE(admitted);
  std::promise<void> closing;
  auto close = std::async(std::launch::async, [&] {
    closing.set_value();
    f.sources->cleanup()();
  });
  closing.get_future().wait();
  CHECK(eventually([&] { return admitted->domain->closed(); }));
  // Existing admission is deliberately retained across a blocked metadata worker.
  CHECK(close.wait_for(20ms) == std::future_status::timeout);
  admitted.reset();
  REQUIRE(close.wait_for(2s) == std::future_status::ready);
  close.get();
  CHECK_THROWS(f.planner()->plan(0, 1));
  CHECK(f.ctx->physical_requests == 0);
  CHECK_NOTHROW(f.sources->cleanup()());

  // Another query remains independent and admitted.
  metadata_fixture other;
  auto hints = other.planner()->plan(0, 1);
  auto split = std::make_shared<scan::vortex_scan_info>(other.file.path, 0, 1, 2, std::move(hints));
  single_scan_query query;
  auto publisher = std::make_shared<sirius::event::query_event_publisher>();
  auto manager   = std::make_shared<sm::readahead_scan_manager>(*publisher, 1);
  manager->prepare_for_query(*query.query);
  auto input = std::make_unique<scan::scan_operator_input>(split, manager, 1, 0);
  release_blocked_backend release_prefetch{other.ctx};
  other.ctx->block = true;
  manager->start();
  REQUIRE(eventually([&] { return other.ctx->entered.try_wait(); }));
  manager->stop();  // bounded ticket grace expires, but backend is still blocked
  CHECK(other.ctx->physical_bytes == 0);
  other.sources->cleanup()();
  input.reset();
  split.reset();
  auto shutdown = std::async(std::launch::async, [&] { other.ctx->shutdown_cache(); });
  CHECK(shutdown.wait_for(50ms) == std::future_status::timeout);
  other.ctx->release();
  REQUIRE(shutdown.wait_for(2s) == std::future_status::ready);
  shutdown.get();
  CHECK(other.ctx->physical_bytes > 0);
}

TEST_CASE("Vortex production coalescer hints predicate fields before selection",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  {
    auto info             = f.info(1);
    info->local_lookahead = true;
    info->bind->filters.push_back(
      {duckdb::ExpressionType::COMPARE_LESSTHAN, 0, {duckdb::Value::UTINYINT(7)}});
    auto ingestible = scan::make_ingestible(std::move(info));
    auto provider   = ingestible->next_split_provider([&](auto const&) { return f.ctx; });
    auto coalescer  = ingestible->create_batch_coalescer();
    auto splits     = coalescer->push(provider({}));
    REQUIRE_FALSE(splits.empty());
    CHECK(ingestible->lookahead_statistics()->stage == "native-predicate");
    REQUIRE(splits.front()->fadvise_hints().size() == 1);
    auto const& hints = splits.front()->fadvise_hints()[0].ranges;
    REQUIRE(hints.size() == 1);
    CHECK(hints.front().offset() == 8);
    CHECK(hints.front().size() == 10172);
    CHECK(f.ctx->physical_requests == 0);
    ingestible->query_io_cleanup()();
  }
}

TEST_CASE("Vortex empty splits and unavailable hints preserve demand", "[vortex_lookahead]")
{
  metadata_fixture f;
  auto ingestible = f.ingestible(true);
  auto coalescer  = ingestible->create_batch_coalescer();
  auto empty      = coalescer->flush();
  REQUIRE(empty.size() == 1);
  CHECK(empty[0]->fadvise_hints().empty());
  CHECK(ingestible->lookahead_statistics()->attempted == 0);
  CHECK(coalescer->flush().empty());
  auto path_source = ::vortex::DataSource::open(f.session, {f.file.path});
  vs::split_lookahead unsupported(true,
                                  vs::io_mode::uring_cached,
                                  path_source,
                                  f.retained,
                                  f.sources,
                                  {"ordinary", {"a.b"}, false});
  CHECK(unsupported.plan(0, 1).empty());
  CHECK(unsupported.observations()->unsupported_source == 1);
  auto uncached_context = std::make_shared<cpu_context>();
  auto uncached_sources =
    std::make_shared<vs::query_sources>(vs::io_mode::uring_cached, f.file.path, f.retained);
  uncached_sources->prepare(uncached_context);
  vs::split_lookahead no_cache(true,
                               vs::io_mode::uring_cached,
                               f.source,
                               f.retained,
                               uncached_sources,
                               {"ordinary", {"a.b"}, false});
  CHECK(no_cache.plan(0, 1).empty());
  CHECK(no_cache.observations()->attempted == 0);
  auto reader = f.reader(true);
  std::array<uint8_t, 64> actual{}, expected{};
  ::vortex::HostReadRange a{8, actual.data(), actual.size(), 0},
    b{8, expected.data(), expected.size(), 0};
  reader.read_ranges({&a, 1});
  f.retained->read_ranges({&b, 1});
  CHECK(actual == expected);
}

TEST_CASE("Vortex row-count carriers and residual inputs retain their ordinary fields",
          "[vortex_lookahead]")
{
  metadata_fixture f;
  for (bool count : {true, false}) {
    auto info             = f.info(1);
    info->local_lookahead = true;
    if (count) {
      info->column_ids.clear();
      info->output_arity = 0;
    } else {
      info->column_ids.emplace_back(0);
      info->projection_ids = {0};
      info->table_filters  = duckdb::make_uniq<duckdb::TableFilterSet>();
      info->table_filters->PushFilter(
        duckdb::ProjectionIndex(1),
        duckdb::ExpressionFilter::CreateComparisonFilter(duckdb::ExpressionType::COMPARE_LESSTHAN,
                                                         duckdb::Value::UTINYINT(7)));
    }
    auto ingestible = scan::make_ingestible(std::move(info));
    auto provider   = ingestible->next_split_provider([&](auto const&) { return f.ctx; });
    auto coalescer  = ingestible->create_batch_coalescer();
    auto splits     = coalescer->push(provider({}));
    REQUIRE_FALSE(splits.empty());
    CHECK(ingestible->lookahead_statistics()->stage == "ordinary");
    REQUIRE(splits.front()->fadvise_hints().size() == 1);
    auto const& ranges = splits.front()->fadvise_hints()[0].ranges;
    REQUIRE(ranges.size() == (count ? 1 : 2));
    CHECK(ranges[0].offset() == 8);
    if (!count) CHECK(ranges[1].offset() == 10184);
    ingestible->query_io_cleanup()();
  }
}

TEST_CASE("Vortex metadata authorization precedes resolver and hint publication",
          "[vortex_lookahead][vortex_prefetch_authorization]")
{
  auto const* policy         = GENERATE("external", "filesystem", "allowed-paths");
  auto revoke_after_provider = GENERATE(false, true);
  CAPTURE(policy, revoke_after_provider);
  metadata_fixture f;
  auto ingestible    = f.ingestible(true);
  auto coalescer     = ingestible->create_batch_coalescer();
  size_t resolutions = 0;
  auto resolve       = [&](auto const&) {
    ++resolutions;
    return f.ctx;
  };
  scan::gpu_ingestible::metadata_scan_task_t provider;
  if (revoke_after_provider) provider = ingestible->next_split_provider(resolve);
  auto set = [&](std::string const& sql) {
    auto result = f.connection.Query(sql);
    REQUIRE_FALSE(result->HasError());
  };
  if (std::string_view(policy) == "filesystem") {
    set("SET disabled_filesystems='LocalFileSystem'");
  } else {
    if (std::string_view(policy) == "allowed-paths")
      set("SET allowed_paths=['/not-the-retained-vortex-source']");
    set("SET enable_external_access=false");
  }
  auto metadata_reads = f.metadata_reader->calls.load();
  std::vector<std::unique_ptr<scan::scan_info>> splits;
  bool denied = false;
  try {
    if (!provider) provider = ingestible->next_split_provider(resolve);
    if (provider) splits = coalescer->push(provider({}));
  } catch (duckdb::PermissionException const&) {
    denied = true;
  }
  CHECK(denied);
  CHECK(resolutions == (revoke_after_provider ? 1 : 0));
  CHECK(ingestible->has_processed_all_metadata() == revoke_after_provider);
  CHECK(splits.empty());
  CHECK(ingestible->lookahead_statistics()->attempted == 0);
  CHECK(f.ctx->physical_requests == 0);
  CHECK(f.metadata_reader->calls == metadata_reads);
  CHECK(ingestible->io_statistics()->source_opens == 0);
  ingestible->query_io_cleanup()();
}

TEST_CASE("Vortex metadata authorization uses the retained canonical path after unlink",
          "[vortex_lookahead][vortex_prefetch_authorization]")
{
  metadata_fixture f;
  auto ingestible = f.ingestible(true);
  REQUIRE(std::filesystem::remove(f.file.path));
  auto allowed = f.connection.Query("SET allowed_paths=['" + f.file.path + "']");
  REQUIRE_FALSE(allowed->HasError());
  auto disabled = f.connection.Query("SET enable_external_access=false");
  REQUIRE_FALSE(disabled->HasError());
  size_t resolutions = 0;
  auto provider      = ingestible->next_split_provider([&](auto const&) {
    ++resolutions;
    return f.ctx;
  });
  REQUIRE(provider);
  auto coalescer = ingestible->create_batch_coalescer();
  auto splits    = coalescer->push(provider({}));
  CHECK(resolutions == 1);
  REQUIRE_FALSE(splits.empty());
  CHECK(ingestible->lookahead_statistics()->ready > 0);
  CHECK(f.ctx->physical_requests == 0);
  ingestible->query_io_cleanup()();
}

TEST_CASE("Remote Vortex lookahead permits 256 MiB of segment hints", "[vortex_lookahead]")
{
  CHECK(vs::configured_lookahead_limits(true).native.max_bytes == 256ull << 20);
  CHECK(vs::configured_lookahead_limits(false).native.max_bytes == 64ull << 20);
}
