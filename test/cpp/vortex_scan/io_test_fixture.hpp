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

#include "catch.hpp"
#include "vortex_scan/io_adapter.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_request.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/topology_index.hpp>
#include <fcntl.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <latch>
#include <memory_resource>
#include <thread>

namespace sirius::test::vortex_io {
namespace vs     = sirius::vortex_scan;
namespace io     = cucascade::io;
namespace memory = cucascade::memory;
using namespace std::chrono_literals;

struct temporary_file {
  std::string path;
  temporary_file(std::string const& copy = {})
  {
    char name[] = "/tmp/sirius-vortex-io-XXXXXX";
    io::file_descriptor fd(::mkstemp(name));
    if (!fd) throw std::runtime_error("mkstemp");
    path = name;
    std::string bytes(32768, 'a');
    if (!copy.empty()) {
      std::ifstream input(copy, std::ios::binary);
      if (!input) throw std::runtime_error("open copied fixture");
      bytes.assign(std::istreambuf_iterator<char>(input), {});
    } else
      for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<char>(i % 127);
    if (::write(fd.get(), bytes.data(), bytes.size()) != static_cast<ssize_t>(bytes.size()))
      throw std::runtime_error("write fixture");
  }
  ~temporary_file() { std::filesystem::remove(path); }
};

struct cpu_host_resource {
  void* allocate_sync(size_t bytes, size_t alignment)
  {
    return std::pmr::new_delete_resource()->allocate(bytes, alignment);
  }
  void deallocate_sync(void* p, size_t bytes, size_t alignment) noexcept
  {
    std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
  }
  void* allocate(::cuda::stream_ref, size_t bytes, size_t alignment)
  {
    return allocate_sync(bytes, alignment);
  }
  void deallocate(::cuda::stream_ref, void* p, size_t bytes, size_t alignment) noexcept
  {
    deallocate_sync(p, bytes, alignment);
  }
  bool operator==(cpu_host_resource const&) const noexcept { return true; }
  friend void get_property(cpu_host_resource const&, ::cuda::mr::device_accessible) noexcept {}
};
inline memory::host_memory_space_config host_config()
{
  memory::host_memory_space_config c;
  c.numa_id                    = 0;
  c.reservation_limit_fraction = 1.0;
  c.memory_capacity            = 64 * 1024;
  c.block_size                 = 4096;
  c.pool_size                  = 2;
  c.initial_number_pools       = 0;
  c.mr_factory_fn              = [](int, size_t) {
    return ::cuda::mr::any_resource<::cuda::mr::device_accessible>{cpu_host_resource{}};
  };
  return c;
}

// Real cache + datasource, CPU allocator + exact controlled backend. No GPU
// initialization. Counts bytes that actually reach the backend, including fills.
class cpu_context : public io::ioctx {
 public:
  ~cpu_context() override { pre_destroy(); }
  io::io_context_type type() const noexcept override { return io::io_context_type::uring; }
  void shutdown() noexcept override {}
  bool supports(std::string_view) const noexcept override { return true; }
  bool supports_device_read() const noexcept override { return false; }
  bool supports_host_to_device_read() const noexcept override { return false; }
  bool supports_vector_host_read() const noexcept override { return true; }
  bool supports_device_range_read() const noexcept override { return false; }
  std::vector<io::byte_range> align_and_coalesce(std::span<const io::byte_range> ranges,
                                                 std::optional<size_t>) const noexcept override
  {
    return {ranges.begin(), ranges.end()};
  }
  size_t host_read_io(io::io_object const& obj, size_t offset, size_t size, uint8_t* dst) override
  {
    auto const& file = dynamic_cast<io::uring::local_io_object const&>(obj);
    auto n           = ::pread(file.fd(), dst, size, offset);
    if (n < 0) throw std::runtime_error("fixture pread");
    physical_bytes += n;
    ++physical_requests;
    return n;
  }
  cucascade::exec::semi_future<size_t> mixed_readv_async_io(
    io::io_object const& obj, std::vector<io::prepared_io_slice>&& slices) noexcept override
  {
    size_t bytes = 0;
    for (auto const& s : slices)
      bytes += s.size();
    auto coordinator = std::make_shared<io::grouped_coordinator>(bytes, slices.size());
    auto future      = coordinator->get_future();
    auto perform     = [this,
                    object = obj.shared_from_this(),
                    slices = std::move(slices),
                    coordinator]() mutable {
      for (auto& s : slices) {
        bool ok = true;
        try {
          if (fail_first.exchange(false)) throw std::runtime_error("injected first slice failure");
          if (s.is_contiguous()) {
            auto n =
              host_read_io(*object, s.offset(), s.size(), std::get<uint8_t*>(s.h_buffer.buffer));
            if (n != s.size()) throw std::runtime_error("fixture short read");
          } else {
            for (auto* chunk : s.h_buffer.fragments()) {
              auto begin = std::max(s.offset(), chunk->offset);
              auto end   = std::min(s.offset() + s.size(), chunk->offset + 4096);
              if (end > begin &&
                  host_read_io(*object, begin, end - begin, chunk->data + begin - chunk->offset) !=
                    end - begin)
                throw std::runtime_error("fixture short fill");
            }
          }
        } catch (...) {
          ok = false;
          if (s.on_complete) (*s.on_complete)(s.h_buffer.fragments(), false);
          coordinator->report_error(std::current_exception());
        }
        if (ok) {
          if (s.on_complete) (*s.on_complete)(s.h_buffer.fragments(), true);
          coordinator->on_complete();
        }
      }
    };
    {
      std::lock_guard lock(mutex);
      if (hold_all.load()) {
        held_work.push_back(std::move(perform));
        ++held;
        return future;
      }
      if (block.load()) {
        pending = std::move(perform);
        entered.count_down();
        return future;
      }
    }
    perform();
    return future;
  }
  // Run every read queued while hold_all was set, and stop holding.
  void release_all()
  {
    std::vector<std::function<void()>> work;
    {
      std::lock_guard lock(mutex);
      hold_all = false;
      work.swap(held_work);
    }
    for (auto& item : work)
      item();
  }
  void release()
  {
    std::function<void()> work;
    {
      std::lock_guard lock(mutex);
      block = false;
      work  = std::move(pending);
    }
    if (work) work();
  }
  std::atomic<uint64_t> physical_bytes{0}, physical_requests{0};
  std::atomic<bool> block{false}, fail_first{false};
  std::latch entered{1};
  // Queue every read (any number of concurrent callbacks) until release_all().
  std::atomic<bool> hold_all{false};
  std::atomic<size_t> held{0};

 private:
  std::shared_ptr<io::io_object> create_io_object(std::string path) override
  {
    return vs::retained_host_source::open(path)->object();
  }
  std::mutex mutex;
  std::function<void()> pending;
  std::vector<std::function<void()>> held_work;
};

// Release transport before futures/managers unwind if an assertion aborts a test.
// release() and callback admission share a mutex, so a late callback cannot miss it.
struct release_blocked_backend {
  std::shared_ptr<cpu_context> context;
  ~release_blocked_backend() { context->release(); }
};
// Run held reads before their futures unwind, so a failed assertion fails the test instead of
// blocking forever in a future destructor. Declare after the futures it guards.
struct release_held_backend {
  std::shared_ptr<cpu_context> context;
  ~release_held_backend() { context->release_all(); }
};
inline bool wait_until(std::function<bool()> condition)
{
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!condition()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

struct fixture {
  temporary_file file;
  std::shared_ptr<vs::retained_host_source> retained = vs::retained_host_source::open(file.path);
  memory::memory_reservation_manager memory{{host_config()}};
  std::shared_ptr<cpu_context> ctx            = std::make_shared<cpu_context>();
  std::shared_ptr<vs::callback_domain> domain = std::make_shared<vs::callback_domain>();
  std::shared_ptr<vs::io_observations> stats  = std::make_shared<vs::io_observations>();
  std::shared_ptr<io::datasource> base = std::make_shared<io::datasource>(ctx, retained->object());
  fixture(std::string const& path = {}) : file(path)
  {
    io::cache::config config;
    config.mode = io::cache::cache_mode::cucs;
    config.apply_mode();
    cucascade::memory::system_topology_info topology;
    topology.num_gpus = 1;
    cucascade::memory::gpu_topology_info gpu;
    gpu.id        = 0;
    gpu.numa_node = 0;
    topology.gpus.push_back(std::move(gpu));
    ctx->initialize_cache(
      memory,
      config,
      std::make_shared<cucascade::memory::topology_index>(topology, std::vector<int>{0}));
    REQUIRE(ctx->cache());
  }
  ~fixture()
  {
    domain->close_and_drain();
    base.reset();
    ctx->shutdown_cache();
  }
  vs::sirius_host_source reader(bool cache, uint32_t concurrency = 1)
  {
    return {base, domain, stats, cache, 0, concurrency};
  }
};
}  // namespace sirius::test::vortex_io
