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

#include "vortex_scan/read_options.hpp"
#include "vortex_scan/vortex.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <mutex>

namespace cucascade::io {
class ioctx;
class datasource;
class io_object;
namespace uring {
class local_io_object;
}
}  // namespace cucascade::io
namespace cucascade::io::rest {
class rest_ioctx;
class rest_io_object;
}  // namespace cucascade::io::rest
namespace sirius::vortex_scan {
class completed_read_observer;
void validate_local_source(cucascade::io::io_object const& object);

// cuda_device: one retained source per device with device-placed data reads (Vortex CUDA opener).
// cuda_mmap: immutable file pages read directly by a pageable-access CUDA device.
// cuda_device_cached: device-placed data reads whose bytes come through Sirius IO and its cache.
enum class io_mode {
  native_per_split,
  native_shared,
  uring_uncached,
  uring_cached,
  cuda_device,
  cuda_mmap,
  cuda_device_cached
};

inline bool remote_path(std::string_view path) noexcept
{
  return path.size() >= 5 && (path[0] == 's' || path[0] == 'S') && path.substr(1, 4) == "3://";
}

inline bool device_reads(io_mode mode) noexcept
{
  return mode == io_mode::cuda_device || mode == io_mode::cuda_mmap ||
         mode == io_mode::cuda_device_cached;
}

io_mode parse_io_mode(std::string_view value);
io_mode default_io_mode_for_path(std::string_view path) noexcept;
std::string_view io_mode_name(io_mode mode);
bool bridges_io(io_mode mode) noexcept;

// Diagnostic-only observations: no Batch ownership or device synchronization.
class batch_observations {
 public:
  static constexpr size_t record_limit          = 4096;
  static constexpr size_t batch_row_entry_limit = 65536;
  enum class phase { normal, predicate, payload };
  enum class assembly { empty, borrow, copy, concat, unavailable };
  batch_observations(std::string file, std::string generation, io_mode mode, read_options options);
  class attempt {
   public:
    attempt(std::shared_ptr<batch_observations> observations,
            uint64_t begin,
            uint64_t end,
            int device,
            phase kind) noexcept;
    ~attempt();
    attempt(attempt const&)            = delete;
    attempt& operator=(attempt const&) = delete;
    void finish(std::span<::vortex::cudf::Batch const> batches, assembly branch) noexcept;

   private:
    std::shared_ptr<batch_observations> _observations;
    uint64_t _begin, _end;
    int _device;
    phase _phase;
  };
  // Consumes the one teardown summary; missing output is ineligible diagnostic evidence.
  std::optional<std::string> take_summary() noexcept;
  void emit() noexcept;

 private:
  struct record {
    uint64_t begin, end;
    int device;
    phase kind;
    bool success;
    std::vector<uint64_t> rows;
    assembly branch;
  };
  void enter() noexcept;
  void finish(uint64_t begin,
              uint64_t end,
              int device,
              phase kind,
              std::span<::vortex::cudf::Batch const> batches,
              assembly branch,
              bool success) noexcept;
  void add(uint64_t& counter, uint64_t value) noexcept;
  std::string _file, _generation;
  io_mode _mode;
  read_options _options;
  std::mutex _mutex;
  std::atomic<bool> _complete{true};
  bool _emitted    = false;
  uint64_t _active = 0, _attempts = 0, _succeeded = 0, _failed = 0;
  uint64_t _imported_batches = 0, _imported_rows = 0, _concat_batches = 0, _concat_rows = 0;
  std::array<uint64_t, 4> _branches{};
  size_t _row_entries = 0;
  std::vector<record> _records;
};

// One transition protects both entry and closure. Rust may schedule a callback
// after close; it must acquire this lease before dereferencing any ioctx/cache.
class callback_domain {
 public:
  class lease {
   public:
    explicit lease(callback_domain& owner) : _owner(owner) {}
    ~lease();
    lease(lease const&)            = delete;
    lease& operator=(lease const&) = delete;

   private:
    callback_domain& _owner;
  };
  lease enter();
  void close_and_drain() noexcept;
  bool closed() const;

 private:
  mutable std::mutex _mutex;
  std::condition_variable _condition;
  bool _closed   = false;
  size_t _active = 0;
};

struct io_observations {
  // Installed before a decoded pin's legacy fallback opens its uncached source.
  std::shared_ptr<completed_read_observer> pin_read_observer;
  // Range peaks are individual driver snapshots, across control/data drivers and devices.
  std::atomic<uint64_t> logical_width{0}, peak_pending_ranges{0}, peak_active_ranges{0};
  // Registry constructions only; native_per_split opens remain inside Vortex scan_partition.
  std::atomic<uint64_t> source_opens{0}, source_open_ns{0}, source_wait_ns{0};
  std::atomic<uint64_t> batches{0}, ranges{0}, logical_bytes{0}, active_bytes{0}, peak_bytes{0};
  std::atomic<uint64_t> read_wait_ns{0}, errors{0}, closed_refusals{0};
  std::atomic<uint64_t> device_read_bytes{0}, host_read_bytes{0};
  std::atomic<bool> cache_available{false};
  std::array<std::atomic<uint64_t>, 5> prefetch_outcomes{};
  std::atomic<uint64_t> prefetch_issued{0}, prepare_pressure{0}, prepare_unavailable{0},
    prefetch_refused{0};
};

namespace testing {
// Cumulative callbacks, including footer reads, for no-I/O bind witnesses.
std::uint64_t retained_source_read_count();
}  // namespace testing

// CPU-only bind reader: owns the same descriptor later handed to Sirius. No
// scan-manager, ioctx, cache, device session, or GPU initialization at bind time.
class retained_host_source : public ::vortex::HostReadSource {
 public:
  explicit retained_host_source(std::shared_ptr<cucascade::io::uring::local_io_object> object);
  static std::shared_ptr<retained_host_source> open(std::string const& path);
  uint64_t size() const override;
  ::vortex::HostReadLimits limits() const override;
  void read_ranges(std::span<::vortex::HostReadRange> ranges) override;
  void validate() const;
  std::string const& generation() const;
  int fd() const;
  std::shared_ptr<cucascade::io::uring::local_io_object> object() const { return _object; }
  uint64_t bytes_read() const { return _bytes_read.load(std::memory_order_relaxed); }

 private:
  std::shared_ptr<cucascade::io::uring::local_io_object> _object;
  std::string _generation;
  std::atomic<uint64_t> _bytes_read{0};
};

// Remote counterpart to the retained descriptor. The bind tail is object-local;
// every network range is checked against the captured generation by the REST reactor.
class retained_remote_source : public ::vortex::HostReadSource {
 public:
  static std::shared_ptr<retained_remote_source> open(
    std::shared_ptr<cucascade::io::rest::rest_ioctx> context, std::string const& path);
  uint64_t size() const override;
  ::vortex::HostReadLimits limits() const override;
  void read_ranges(std::span<::vortex::HostReadRange> ranges) override;
  void validate() const;
  std::string const& path() const;
  std::string const& generation() const;
  std::shared_ptr<cucascade::io::datasource> scan_datasource() const;
  // Footer assembly may use the bind-only suffix; subsequent reads must reach the store.
  void finish_bind() { _bound.store(true); }

 private:
  std::shared_ptr<cucascade::io::rest::rest_ioctx> _context;
  std::shared_ptr<cucascade::io::rest::rest_io_object> _object;
  std::shared_ptr<cucascade::io::rest::rest_io_object> _scan_object;
  std::atomic<bool> _bound{false};
};

class sirius_host_source : public ::vortex::cudf::DeviceReadSource {
 public:
  // In-flight allowance per admitted callback; `concurrency` callbacks may run at once.
  static constexpr uint32_t per_callback_bytes = 64u * 1024 * 1024;
  sirius_host_source(std::shared_ptr<cucascade::io::datasource> base,
                     std::shared_ptr<callback_domain> domain,
                     std::shared_ptr<io_observations> observations,
                     bool cache,
                     int device,
                     uint32_t concurrency = 1);
  uint64_t size() const override;
  ::vortex::HostReadLimits limits() const override;
  void read_ranges(std::span<::vortex::HostReadRange> ranges) override;
  void observe_read_state(size_t pending, size_t active) noexcept override;
  void read_device_ranges(std::span<::vortex::cudf::DeviceReadRange> ranges,
                          int device,
                          void* stream) override;

 private:
  void read_ranges_impl(std::span<::vortex::HostReadRange> ranges,
                        std::optional<::cuda::stream_ref> stream);
  std::shared_ptr<cucascade::io::datasource> _base;  // Never owns a cache handle.
  std::shared_ptr<callback_domain> _domain;
  std::shared_ptr<io_observations> _observations;
  uint32_t _concurrency;
  bool _cache;
  int _device;
};

// The map owns sources; callbacks own only the separate domain and base. No cycle.
class query_sources {
 public:
  query_sources(io_mode mode,
                std::string path,
                std::shared_ptr<retained_host_source> retained,
                std::optional<::vortex::HostReadAssemblyLimits> assembly_limits = std::nullopt,
                std::shared_ptr<retained_remote_source> remote                  = nullptr,
                std::shared_ptr<const ::vortex::FileMetadata> metadata          = nullptr,
                uint32_t remote_concurrency = remote_read_concurrency);
  ~query_sources() { _domain->close_and_drain(); }
  void prepare(std::shared_ptr<cucascade::io::ioctx> context);
  ::vortex::DataSource source(::vortex::Session const& session, int device);
  // The admission lease spans metadata planning, not merely duplicate creation.
  // Closing the query waits for admitted planners before cache teardown.
  struct lookahead_source {
    explicit lookahead_source(std::shared_ptr<callback_domain> owner)
      : domain(std::move(owner)), admission(domain->enter())
    {
    }
    std::shared_ptr<callback_domain> domain;
    callback_domain::lease admission;
    std::shared_ptr<cucascade::io::datasource> datasource;
  };
  std::unique_ptr<lookahead_source> duplicate_for_lookahead();
  std::function<void()> cleanup() const;
  std::shared_ptr<io_observations> observations() const { return _observations; }

 private:
  io_mode _mode;
  std::optional<::vortex::HostReadAssemblyLimits> const _assembly_limits;
  uint32_t _remote_concurrency;
  std::string _path;
  std::shared_ptr<retained_host_source> _retained;
  std::shared_ptr<retained_remote_source> _remote;
  std::shared_ptr<const ::vortex::FileMetadata> _metadata;
  std::shared_ptr<callback_domain> _domain       = std::make_shared<callback_domain>();
  std::shared_ptr<io_observations> _observations = std::make_shared<io_observations>();
  std::shared_ptr<cucascade::io::datasource> _base;
  std::mutex _mutex;
  std::map<int, std::shared_future<::vortex::DataSource>> _sources;
};
}  // namespace sirius::vortex_scan
