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

#include "vortex_scan/io_test_fixture.hpp"

#include <cucascade/io/rest/rest_reactor.hpp>

using namespace sirius::test::vortex_io;

TEST_CASE("Vortex IO controls are explicit and bounded", "[vortex_io_adapter]")
{
  CHECK(vs::parse_io_mode("") == vs::io_mode::uring_cached);
  CHECK(vs::default_io_mode_for_path("/tmp/table.vortex") == vs::io_mode::uring_cached);
  CHECK(vs::default_io_mode_for_path("s3://bucket/table.vortex") == vs::io_mode::cuda_device);
  CHECK(vs::default_io_mode_for_path("S3://bucket/table.vortex") == vs::io_mode::cuda_device);
  for (auto mode : {vs::io_mode::native_per_split,
                    vs::io_mode::native_shared,
                    vs::io_mode::uring_uncached,
                    vs::io_mode::uring_cached,
                    vs::io_mode::cuda_device,
                    vs::io_mode::cuda_mmap,
                    vs::io_mode::cuda_device_cached})
    CHECK(vs::parse_io_mode(vs::io_mode_name(mode)) == mode);
  CHECK(vs::device_reads(vs::io_mode::cuda_mmap));
  CHECK_FALSE(vs::bridges_io(vs::io_mode::cuda_mmap));
  CHECK_THROWS(vs::parse_io_mode("bogus"));
  temporary_file file;
  auto retained = vs::retained_host_source::open(file.path);
  auto limits   = retained->limits();
  CHECK(uint64_t(limits.max_batch_ranges) * limits.max_read_bytes <= limits.max_inflight_bytes);
  CHECK(limits.max_concurrent_reads == 1);
}

TEST_CASE("Vortex retained reader is exact across overlap EOF and replacement",
          "[vortex_io_adapter]")
{
  temporary_file file;
  auto source = vs::retained_host_source::open(file.path);
  std::array<uint8_t, 8> a{}, b{};
  std::array<::vortex::HostReadRange, 2> ranges{{{4, a.data(), 8, 0}, {7, b.data(), 8, 0}}};
  source->read_ranges(ranges);
  CHECK(ranges[0].bytes_read == 8);
  CHECK(a[3] == b[0]);
  ranges[1].offset = source->size() - 2;
  CHECK_THROWS(source->read_ranges(ranges));
  temporary_file replacement;
  std::filesystem::rename(replacement.path, file.path);
  source->validate();
  auto fresh = vs::retained_host_source::open(file.path);
  CHECK(source->generation() != fresh->generation());
  ranges[1].offset = 7;
  CHECK_NOTHROW(source->read_ranges(ranges));
  auto fd = ::open(file.path.c_str(), O_WRONLY);
  REQUIRE(fd >= 0);
  char value = 'z';
  REQUIRE(::pwrite(fd, &value, 1, 0) == 1);
  timespec times[2]{{123, 456}, {123, 456}};
  REQUIRE(::futimens(fd, times) == 0);
  ::close(fd);
  CHECK_THROWS(fresh->validate());
  CHECK_NOTHROW(source->validate());
}

TEST_CASE("Vortex cache reuse reduces physical reads and uncached mode bypasses warm cache",
          "[vortex_io_adapter]")
{
  fixture f;
  auto cached = f.reader(true), uncached = f.reader(false);
  std::array<uint8_t, 64> a{}, b{};
  ::vortex::HostReadRange range{0, a.data(), a.size(), 0};
  cached.read_ranges({&range, 1});
  auto first = f.ctx->physical_bytes.load();
  REQUIRE(first > 0);
  range.destination = b.data();
  cached.read_ranges({&range, 1});
  CHECK(a == b);
  CHECK(f.ctx->physical_bytes == first);
  uncached.read_ranges({&range, 1});
  CHECK(f.ctx->physical_bytes == first + b.size());
  CHECK(f.stats->batches == 3);
  CHECK(f.stats->logical_bytes == 192);
  CHECK(f.stats->peak_bytes <= 64ULL * 1024 * 1024);
}

TEST_CASE("Vortex closed callback domain drains admitted writes and rejects late work",
          "[vortex_io_adapter]")
{
  fixture f;
  auto reader  = f.reader(false);
  f.ctx->block = true;
  std::array<uint8_t, 8> bytes{};
  ::vortex::HostReadRange range{0, bytes.data(), bytes.size(), 0};
  auto read = std::async(std::launch::async, [&] { reader.read_ranges({&range, 1}); });
  release_blocked_backend release_read{f.ctx};
  REQUIRE(wait_until([&] { return f.ctx->entered.try_wait(); }));
  std::latch release_late{1};
  std::array<uint8_t, 8> late_bytes{};
  ::vortex::HostReadRange late_range{0, late_bytes.data(), late_bytes.size(), 0};
  auto late  = std::async(std::launch::async, [&] {
    release_late.wait();
    reader.read_ranges({&late_range, 1});
  });
  auto close = std::async(std::launch::async, [&] { f.domain->close_and_drain(); });
  release_blocked_backend release_close{f.ctx};
  CHECK(wait_until([&] { return f.domain->closed(); }));
  CHECK(close.wait_for(0ms) == std::future_status::timeout);
  CHECK(f.ctx->physical_requests == 0);
  release_late.count_down();
  CHECK_THROWS(late.get());
  CHECK(f.ctx->physical_requests == 0);
  f.ctx->release();
  REQUIRE(read.wait_for(2s) == std::future_status::ready);
  read.get();
  REQUIRE(close.wait_for(2s) == std::future_status::ready);
  close.get();
  CHECK(range.bytes_read == 8);
  CHECK(f.ctx->physical_requests == 1);
  CHECK_NOTHROW(f.domain->close_and_drain());
  auto other_domain = std::make_shared<vs::callback_domain>();
  vs::sirius_host_source other(f.base, other_domain, f.stats, false, 0);
  f.ctx->block = false;
  CHECK_NOTHROW(other.read_ranges({&range, 1}));
  CHECK(f.ctx->physical_requests == 2);
}

TEST_CASE("Vortex device-read sources admit concurrent callbacks and drain them on close",
          "[vortex_io_adapter]")
{
  fixture f;
  constexpr uint32_t concurrency = 8;
  auto reader                    = f.reader(false, concurrency);
  auto limits                    = reader.limits();
  CHECK(limits.max_concurrent_reads == concurrency);
  CHECK(limits.max_inflight_bytes == concurrency * 64ull * 1024 * 1024);
  CHECK(uint64_t(limits.max_batch_ranges) * limits.max_read_bytes <=
        limits.max_inflight_bytes / concurrency);
  CHECK(f.reader(false).limits().max_concurrent_reads == 1);
  // The uint32_t in-flight allowance bounds concurrency to 1..63 callbacks of 64 MiB.
  for (uint32_t invalid : {0u, 64u}) {
    CHECK_THROWS_AS(vs::sirius_host_source(f.base, f.domain, f.stats, false, 0, invalid),
                    std::invalid_argument);
  }
  CHECK(
    vs::sirius_host_source(f.base, f.domain, f.stats, false, 0, 63).limits().max_inflight_bytes ==
    63u * vs::sirius_host_source::per_callback_bytes);

  // Every admitted callback reaches the backend at once: independent handles, no serialization.
  f.ctx->hold_all   = true;
  f.ctx->fail_first = true;
  std::array<std::array<uint8_t, 64>, concurrency> bytes{};
  std::array<::vortex::HostReadRange, concurrency> ranges{};
  std::vector<std::future<void>> reads;
  std::future<void> close;
  release_held_backend release_reads{f.ctx};
  for (uint32_t i = 0; i < concurrency; ++i) {
    ranges[i] = {uint64_t(i) * 64, bytes[i].data(), bytes[i].size(), 0};
    reads.push_back(
      std::async(std::launch::async, [&, i] { reader.read_ranges({&ranges[i], 1}); }));
  }
  REQUIRE(wait_until([&] { return f.ctx->held.load() == concurrency; }));
  close = std::async(std::launch::async, [&] { f.domain->close_and_drain(); });
  CHECK(wait_until([&] { return f.domain->closed(); }));
  CHECK(close.wait_for(50ms) == std::future_status::timeout);
  CHECK(f.ctx->physical_requests == 0);
  f.ctx->release_all();
  size_t failures = 0;
  for (auto& read : reads) {
    REQUIRE(read.wait_for(2s) == std::future_status::ready);
    try {
      read.get();
    } catch (...) {
      ++failures;
    }
  }
  REQUIRE(close.wait_for(2s) == std::future_status::ready);
  close.get();
  CHECK(failures == 1);
  for (uint32_t i = 0; i < concurrency; ++i) {
    if (ranges[i].bytes_read == 0) continue;
    CHECK(ranges[i].bytes_read == 64);
    for (uint32_t k = 0; k < bytes[i].size(); ++k)
      CHECK(bytes[i][k] == uint8_t((i * 64 + k) % 127));
  }
  CHECK(f.stats->active_bytes == 0);
  CHECK(f.stats->errors == 1);
  CHECK_THROWS(reader.read_ranges({&ranges[0], 1}));
}

TEST_CASE("Vortex cached device-read callbacks stay exact under concurrency", "[vortex_io_adapter]")
{
  fixture f;
  constexpr uint32_t concurrency = 8;
  auto reader                    = f.reader(true, concurrency);
  uint64_t cold                  = 0;
  for (int round = 0; round < 3; ++round) {
    std::array<std::array<uint8_t, 256>, concurrency> bytes{};
    // Workers return their byte counts; Catch2 assertions run only on this thread.
    std::vector<std::future<uint64_t>> reads;
    for (uint32_t i = 0; i < concurrency; ++i)
      reads.push_back(std::async(std::launch::async, [&, i] {
        ::vortex::HostReadRange range{uint64_t(i % 4) * 256, bytes[i].data(), bytes[i].size(), 0};
        reader.read_ranges({&range, 1});
        return range.bytes_read;
      }));
    std::vector<uint64_t> read_bytes;
    for (auto& read : reads)
      read_bytes.push_back(read.get());
    for (uint32_t i = 0; i < concurrency; ++i) {
      CHECK(read_bytes[i] == 256);
      for (uint32_t k = 0; k < bytes[i].size(); ++k)
        CHECK(bytes[i][k] == uint8_t(((i % 4) * 256 + k) % 127));
    }
    if (round == 0) {
      cold = f.ctx->physical_bytes.load();
      continue;
    }
    // Warm rounds reuse the cache instead of re-reading the file.
    CHECK(f.ctx->physical_bytes == cold);
    CHECK(f.stats->logical_bytes == uint64_t(round + 1) * concurrency * 256);
  }
  auto warm = f.ctx->physical_bytes.load();
  std::array<uint8_t, 256> again{};
  ::vortex::HostReadRange range{0, again.data(), again.size(), 0};
  reader.read_ranges({&range, 1});
  CHECK(f.ctx->physical_bytes == warm);
  CHECK(f.stats->active_bytes == 0);
}

TEST_CASE("Vortex batch error drains every operation before reporting failure",
          "[vortex_io_adapter]")
{
  fixture f;
  auto reader = f.reader(false);
  std::array<uint8_t, 8> a{}, b{};
  std::array<::vortex::HostReadRange, 2> ranges{{{0, a.data(), 8, 0}, {8, b.data(), 8, 0}}};
  f.ctx->fail_first = true;
  CHECK_THROWS(reader.read_ranges(ranges));
  CHECK(f.ctx->physical_requests == 1);  // second slice completed despite first error
  CHECK(b[0] == 8);
  CHECK(ranges[0].bytes_read == 0);
  CHECK(ranges[1].bytes_read == 0);
  CHECK(f.stats->active_bytes == 0);
  CHECK(f.stats->errors == 1);
}

TEST_CASE("Vortex cache eviction refills and pressure falls back to exact demand reads",
          "[vortex_io_adapter]")
{
  fixture f;
  auto cached = f.reader(true);
  std::array<uint8_t, 64> bytes{};
  ::vortex::HostReadRange range{0, bytes.data(), bytes.size(), 0};
  cached.read_ranges({&range, 1});
  auto first = f.ctx->physical_bytes.load();
  f.ctx->cache()->evict_sync(65536);
  cached.read_ranges({&range, 1});
  CHECK(f.ctx->physical_bytes > first);
  CHECK(bytes[0] == 0);
  CHECK(bytes[63] == 63);
  CHECK(f.base->prepare_prefetch(false) == io::prepare_result::nothing_to_prepare);
  f.ctx->cache()->evict_sync(65536);
  auto* space = f.memory.get_memory_space(memory::Tier::HOST, 0);
  REQUIRE(space);
  auto* resource = space->get_memory_resource_as<memory::fixed_size_host_memory_resource>();
  auto held      = resource->allocate_multiple_blocks(60 * 1024);
  REQUIRE(held);
  std::vector<uint8_t> large(8192);
  range = {8192, large.data(), large.size(), 0};
  cached.read_ranges({&range, 1});
  CHECK(f.stats->prepare_pressure > 0);
  CHECK(range.bytes_read == large.size());
  CHECK(large[0] == 8192 % 127);
  CHECK(large.back() == 16383 % 127);
  held.reset();
  // Refusal did not corrupt or poison future callback duplicates.
  f.ctx->cache()->evict_sync(65536);
  CHECK_NOTHROW(cached.read_ranges({&range, 1}));
  auto warmed = f.ctx->physical_bytes.load();
  cached.read_ranges({&range, 1});
  CHECK(f.ctx->physical_bytes == warmed);
}

TEST_CASE("Vortex Sirius multirange callbacks handle overlap and reject invalid EOF before IO",
          "[vortex_io_adapter]")
{
  for (bool cache : {false, true}) {
    fixture f;
    auto reader = f.reader(cache);
    std::array<uint8_t, 8> a{}, b{};
    std::array<::vortex::HostReadRange, 2> ranges{{{1, a.data(), 8, 0}, {4, b.data(), 8, 0}}};
    reader.read_ranges(ranges);
    CHECK(a[3] == b[0]);
    CHECK(a.front() == 1);
    CHECK(b.back() == 11);
    CHECK(ranges[0].bytes_read == 8);
    CHECK(ranges[1].bytes_read == 8);
    auto reads       = f.ctx->physical_requests.load();
    ranges[1].offset = f.retained->size() - 2;
    CHECK_THROWS(reader.read_ranges(ranges));
    CHECK(f.ctx->physical_requests == reads);
    ranges[0] = {f.retained->size(), nullptr, 0, 0};
    CHECK_NOTHROW(reader.read_ranges({ranges.data(), 1}));
    CHECK(f.ctx->physical_requests == reads);
  }
}

TEST_CASE("Vortex batching and assembly controls reject ambiguous settings",
          "[vortex_io_adapter][vortex_batch_options]")
{
  using policy = ::vortex::OutputBatchingPolicy;
  auto parse   = [](std::optional<std::string_view> batching,
                  std::optional<std::string_view> logical     = std::nullopt,
                  std::optional<std::string_view> live        = std::nullopt,
                  std::optional<std::string_view> diagnostics = std::nullopt,
                  bool bridge                                 = true) {
    return vs::parse_read_options(batching, logical, live, diagnostics, bridge);
  };
  CHECK(parse(std::nullopt) == vs::read_options{});
  CHECK(parse("default").output_batching_policy == policy::Default);
  CHECK(parse("layout").output_batching_policy == policy::NaturalBoundaries);
  CHECK(parse("layout", "16777217", "67108864", "1").batch_diagnostics);
  for (auto value : {"", "Default", "LAYOUT", "1", " layout"})
    CHECK_THROWS(parse(value));
  for (auto value :
       {"", "0", "-1", "+1", " 1", "1 ", "1MiB", "18446744073709551616", "9223372036854775808"}) {
    CHECK_THROWS(parse("default", value, "67108864"));
    CHECK_THROWS(parse("default", "1", value));
  }
  CHECK_THROWS(parse("default", "2", "1"));
  CHECK_THROWS(parse("default", "1", std::nullopt));
  CHECK_THROWS(parse("default", std::nullopt, "1"));
  CHECK_THROWS(parse("default", "1", "1", "0", false));
  CHECK_NOTHROW(parse("layout", std::nullopt, std::nullopt, "0", false));
  for (auto value : {"", "yes", "2"})
    CHECK_THROWS(parse("default", {}, {}, value));
  temporary_file file;
  auto limits = vs::retained_host_source::open(file.path)->limits();
  CHECK(limits.max_batch_ranges == 4);
  CHECK(limits.max_read_bytes == 16 * 1024 * 1024);
  CHECK(limits.max_concurrent_reads == 1);
  CHECK(limits.max_inflight_bytes == 64 * 1024 * 1024);
  CHECK_THROWS(vs::query_sources(
    vs::io_mode::native_shared, file.path, nullptr, ::vortex::HostReadAssemblyLimits{1, 1}));
}

TEST_CASE("Vortex batch diagnostics are bounded sorted and explicitly incomplete on failure",
          "[vortex_io_adapter][vortex_batch_diagnostics]")
{
  using observations = vs::batch_observations;
  auto make          = [] {
    return std::make_shared<observations>(
      "file\"with\ncontrols", "generation", vs::io_mode::uring_cached, vs::read_options{});
  };
  SECTION("sort and emit only once")
  {
    auto stats = make();
    for (auto begin : {20, 0, 10}) {
      observations::attempt attempt(stats, begin, begin + 10, 0, observations::phase::normal);
      attempt.finish({}, observations::assembly::empty);
    }
    auto summary = stats->take_summary();
    REQUIRE(summary);
    CHECK(summary->find("\"complete\":true") != std::string::npos);
    CHECK(summary->find("\"attempts\":3") != std::string::npos);
    CHECK(summary->find("\"empty\":3") != std::string::npos);
    CHECK(summary->find("file\\\"with\\u000acontrols") != std::string::npos);
    CHECK(summary->find("\"row_begin\":0,") < summary->find("\"row_begin\":10,"));
    CHECK(summary->find("\"row_begin\":10,") < summary->find("\"row_begin\":20,"));
    CHECK_FALSE(stats->take_summary());
  }
  SECTION("failed attempt")
  {
    auto stats = make();
    {
      observations::attempt attempt(stats, 0, 1, 0, observations::phase::payload);
    }
    auto summary = stats->take_summary();
    REQUIRE(summary);
    CHECK(summary->find("\"complete\":false") != std::string::npos);
    CHECK(summary->find("\"failed\":1") != std::string::npos);
    CHECK(summary->find("\"status\":\"failed\"") != std::string::npos);
  }
  SECTION("active attempt prevents complete summary")
  {
    auto stats = make();
    observations::attempt attempt(stats, 0, 1, 0, observations::phase::normal);
    auto summary = stats->take_summary();
    REQUIRE(summary);
    CHECK(summary->find("\"complete\":false") != std::string::npos);
    attempt.finish({}, observations::assembly::empty);
  }
  SECTION("record cap")
  {
    auto stats = make();
    for (size_t i = 0; i <= observations::record_limit; ++i) {
      observations::attempt attempt(stats, i, i + 1, 0, observations::phase::normal);
      attempt.finish({}, observations::assembly::empty);
    }
    auto summary = stats->take_summary();
    REQUIRE(summary);
    CHECK(summary->find("\"complete\":false") != std::string::npos);
    CHECK(summary->find("\"records_retained\":4096") != std::string::npos);
    CHECK(summary->find("\"attempts\":4097") != std::string::npos);
  }
}

namespace {
std::filesystem::path vortex_fixture_dir()
{
#ifdef SIRIUS_PROJECT_ROOT
  return std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/vortex";
#else
  return std::filesystem::path(__FILE__).parent_path().parent_path() / "integration/data/vortex";
#endif
}
}  // namespace

TEST_CASE("Vortex retries a failed source open on the same device", "[vortex_io_adapter]")
{
  fixture f((vortex_fixture_dir() / "encoded_pushdown.vortex").string());
  ::vortex::Session session;
  vs::query_sources sources(vs::io_mode::uring_uncached, f.file.path, f.retained);
  sources.prepare(f.ctx);
  f.ctx->fail_first = true;
  REQUIRE_THROWS(sources.source(session, 0));
  CHECK(sources.observations()->source_opens == 0);
  REQUIRE_NOTHROW(sources.source(session, 0));
  CHECK_NOTHROW(sources.source(session, 0));
  CHECK(sources.observations()->source_opens == 1);
}

TEST_CASE("Vortex device keyed sources retain explicit assembly limits",
          "[vortex_io_adapter][vortex_batch_options]")
{
  auto path = vortex_fixture_dir() / "batch_transport.vortex";
  if (!std::filesystem::exists(path)) {
    SKIP("Optional batch_transport.vortex fixture is not generated");
  }
  fixture f(path.string());
  auto sources =
    std::make_shared<vs::query_sources>(vs::io_mode::uring_uncached,
                                        f.file.path,
                                        f.retained,
                                        ::vortex::HostReadAssemblyLimits{134217728, 268435456});
  sources->prepare(f.ctx);
  ::vortex::Session session;
  for (int device : {0, 0, 1}) {
    auto source = sources->source(session, device);
    ::vortex::ScanOptions options;
    options.projection             = ::vortex::expr::root().select({"payload"});
    options.row_range              = ::vortex::RowRange{1, 4};
    options.output_batching_policy = ::vortex::OutputBatchingPolicy::NaturalBoundaries;
    auto scan                      = source.scan(options);
    size_t rows                    = 0;
    while (auto partition = scan.next_partition())
      while (auto array = partition->next())
        rows += array->size();
    CHECK(rows == 3);
  }
  CHECK(sources->observations()->source_opens == 2);
  CHECK(sources->observations()->ranges >= 5);
  CHECK(sources->observations()->peak_bytes <= 64 * 1024 * 1024);
  CHECK(sources->observations()->errors == 0);
  sources->cleanup()();
}

TEST_CASE("Vortex REST scatters a merged read at a large object offset",
          "[vortex_io_adapter][vortex_remote]")
{
  struct rest_context : cpu_context {
    io::io_context_type type() const noexcept override { return io::io_context_type::restful; }
    size_t host_read_io(io::io_object const&, size_t offset, size_t size, uint8_t* dst) override
    {
      ++physical_requests;
      for (size_t i = 0; i < size; ++i)
        dst[i] = (offset + i) % 127;
      return size;
    }
  };
  constexpr uint64_t offset = (uint64_t{1} << 34) + 17;
  auto ctx                  = std::make_shared<rest_context>();
  auto object               = std::make_shared<io::rest::rest_io_object>(
    "s3://bucket/key", "bucket", "key", offset + 8, "\"generation\"");
  vs::sirius_host_source reader(std::make_shared<io::datasource>(ctx, object),
                                std::make_shared<vs::callback_domain>(),
                                std::make_shared<vs::io_observations>(),
                                false,
                                0,
                                2);
  // Adjacent object ranges in reverse order, with a gap between their destinations.
  std::array<uint8_t, 9> bytes{};
  std::array<::vortex::HostReadRange, 2> ranges{
    {{offset + 4, bytes.data(), 4, 0}, {offset, bytes.data() + 5, 4, 0}}};
  reader.read_ranges(ranges);
  CHECK(ctx->physical_requests == 1);
  CHECK(bytes[4] == 0);
  for (auto const& range : ranges) {
    REQUIRE(range.bytes_read == 4);
    for (size_t i = 0; i < range.length; ++i)
      CHECK(range.destination[i] == (range.offset + i) % 127);
  }
}

TEST_CASE("Vortex remote read size keeps the earlier bound up to 8 callbacks",
          "[vortex_io_adapter][vortex_remote]")
{
  CHECK(vs::default_remote_read_bytes(1) == 16u << 20);
  CHECK(vs::default_remote_read_bytes(4) == 16u << 20);
  CHECK(vs::default_remote_read_bytes(8) == 8u << 20);
  CHECK(vs::default_remote_read_bytes(32) == 8u << 20);
  CHECK(vs::default_remote_read_bytes(63) == 8u << 20);
  CHECK(vs::remote_device_read_for(true));
  CHECK_FALSE(vs::remote_device_read_for(false));
}
