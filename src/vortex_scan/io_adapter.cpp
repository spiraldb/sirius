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

#include "vortex_scan/io_adapter.hpp"

#include "cuda/device_health.hpp"
#include "log/logging.hpp"
#include "vortex_scan/completed_read_observer.hpp"

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace sirius::vortex_scan {
namespace io = cucascade::io;
namespace {
using clock_type = std::chrono::steady_clock;
uint64_t elapsed(clock_type::time_point start)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count();
}
struct active_read {
  io_observations& stats;
  uint64_t bytes;
  explicit active_read(io_observations& stats, uint64_t bytes) : stats(stats), bytes(bytes)
  {
    auto active = stats.active_bytes.fetch_add(bytes) + bytes;
    auto peak   = stats.peak_bytes.load();
    while (peak < active && !stats.peak_bytes.compare_exchange_weak(peak, active)) {}
  }
  ~active_read() { stats.active_bytes.fetch_sub(bytes); }
};
}  // namespace

sirius_host_source::sirius_host_source(std::shared_ptr<io::datasource> base,
                                       std::shared_ptr<callback_domain> domain,
                                       std::shared_ptr<io_observations> observations,
                                       bool cache,
                                       int device,
                                       uint32_t concurrency)
  : _base(std::move(base)),
    _domain(std::move(domain)),
    _observations(std::move(observations)),
    _concurrency(concurrency),
    _cache(cache),
    _device(device)
{
  if (!_base || !_domain || !_observations)
    throw std::invalid_argument("Vortex IO requires owners");
  if (_base->io_ctx()->type() == io::io_context_type::restful &&
      !static_cast<io::rest::rest_io_object const&>(_base->get_io_object())
         .validation_tag_is_strong())
    throw std::invalid_argument("Vortex REST reader requires a retained remote generation");

  // The in-flight byte allowance is a uint32_t: at most 63 callbacks of 64 MiB each.
  if (concurrency == 0 ||
      uint64_t{concurrency} * per_callback_bytes > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("Vortex IO concurrency must be between 1 and 63");
}
uint64_t sirius_host_source::size() const
{
  auto lease = _domain->enter();
  if (_base->io_ctx()->type() != io::io_context_type::restful)
    validate_local_source(_base->get_io_object());
  auto bytes = _base->size();
  if (_base->io_ctx()->type() != io::io_context_type::restful)
    validate_local_source(_base->get_io_object());
  return bytes;
}
::vortex::HostReadLimits sirius_host_source::limits() const
{
  // The FFI checks these limits before destination allocation. Cache storage has a separate budget.
  if (_base->io_ctx()->type() == io::io_context_type::restful) {
    // Keep each callback within its 64 MiB allowance: fewer ranges per batch when reads grow.
    auto const read_bytes = default_remote_read_bytes(_concurrency);
    return {std::max(1u, std::min(_concurrency, per_callback_bytes / read_bytes)),
            read_bytes,
            _concurrency,
            _concurrency * per_callback_bytes};
  }
  return {4, 16 * 1024 * 1024, _concurrency, _concurrency * per_callback_bytes};
}
void sirius_host_source::observe_read_state(size_t pending, size_t active) noexcept
{
  auto update = [](std::atomic<uint64_t>& peak, uint64_t value) {
    auto previous = peak.load();
    while (previous < value && !peak.compare_exchange_weak(previous, value)) {}
  };
  update(_observations->peak_pending_ranges, pending);
  update(_observations->peak_active_ranges, active);
}
void sirius_host_source::read_ranges(std::span<::vortex::HostReadRange> ranges)
{
  read_ranges_impl(ranges, std::nullopt);
}
void sirius_host_source::read_device_ranges(std::span<::vortex::cudf::DeviceReadRange> ranges,
                                            int device,
                                            void* stream)
{
  if (device != _device) throw std::invalid_argument("Vortex device reader ordinal mismatch");
  rmm::cuda_set_device_raii current{rmm::cuda_device_id{device}};
  std::vector<::vortex::HostReadRange> descriptors;
  descriptors.reserve(ranges.size());
  for (auto& range : ranges) {
    range.bytes_read = 0;
    descriptors.push_back({range.offset, range.destination, range.length, 0});
  }
  read_ranges_impl(descriptors, ::cuda::stream_ref{static_cast<cudaStream_t>(stream)});
  for (auto& range : ranges)
    range.bytes_read = range.length;
}
void sirius_host_source::read_ranges_impl(std::span<::vortex::HostReadRange> ranges,
                                          std::optional<::cuda::stream_ref> stream)
{
  auto lease = [&] {
    try {
      return _domain->enter();
    } catch (...) {
      ++_observations->closed_refusals;
      throw;
    }
  }();
  try {
    auto const& object = _base->get_io_object();

    if (_base->io_ctx()->type() != io::io_context_type::restful) validate_local_source(object);
    auto bound = limits();
    if (ranges.size() > bound.max_batch_ranges)
      throw std::invalid_argument("Vortex read batch exceeds bound");
    uint64_t bytes = 0;
    std::vector<io::slice> slices;
    std::vector<cudf::io::text::byte_range_info> hints;
    for (auto& range : ranges) {
      range.bytes_read = 0;
      if (range.length > bound.max_read_bytes || range.offset > object.size() ||
          range.length > object.size() - range.offset || (range.length && !range.destination))
        throw std::invalid_argument("Vortex read outside retained source or byte bound");
      bytes += range.length;
      if (range.length) {
        slices.emplace_back(range.offset, range.length, range.destination);
        hints.emplace_back(range.offset, range.length);
      }
    }
    if (bytes > bound.max_inflight_bytes)
      throw std::invalid_argument("Vortex read exceeds admission bound");
    active_read active(*_observations, bytes);
    ++_observations->batches;
    _observations->ranges += ranges.size();
    _observations->logical_bytes += bytes;
    (stream ? _observations->device_read_bytes : _observations->host_read_bytes) += bytes;
    // Every independently scheduled batch gets its own mutable cache handle.
    // The base remains handle-free even after this source's domain closes.
    auto source = _base->duplicate();
    std::future<bool> prefetched;
    struct join_prefetch {
      std::future<bool>& future;
      ~join_prefetch()
      {
        if (future.valid()) future.wait();
      }
    } drain_prefetch{prefetched};
    if (_cache && !hints.empty()) {
      source->fadvise(hints, _device);
      auto prepared = source->prepare_prefetch(false);
      if (prepared == io::prepare_result::prepared) {
        auto done   = std::make_shared<std::promise<bool>>();
        prefetched  = done->get_future();
        auto reason = source->prefetch_async(
          [done](io::cache::prefetch_result result) noexcept { done->set_value(result.ok); });
        ++_observations->prefetch_outcomes.at(static_cast<size_t>(reason));
        if (reason == io::prefetch_refusal::issued)
          ++_observations->prefetch_issued;
        else
          ++_observations->prefetch_refused;
      } else if (prepared == io::prepare_result::allocation_failed) {
        ++_observations->prepare_pressure;
      } else {
        ++_observations->prepare_unavailable;
      }
    }
    // Both futures are terminal completions. A failed demand operation still
    // waits out prefetch before destroying its cache handle or the callback lease.
    auto start = clock_type::now();
    std::exception_ptr error;
    size_t read = 0;
    try {
      if (!slices.empty()) {
        if (stream) {
          if (_cache) {
            read = source->device_read_ranges_async(slices, *stream).get();
          } else {
            read = _base->io_ctx()->device_readv_async_io(object, slices, *stream).get();
          }
        } else if (_base->io_ctx()->type() == io::io_context_type::restful &&
                   !(_cache && source->uses_fs_cache())) {
          struct merged_read {
            uint64_t offset, length;
            uint8_t* destination;
            std::vector<uint8_t> buffer;
          };
          auto ordered = slices;
          std::sort(ordered.begin(), ordered.end(), [](auto const& a, auto const& b) {
            return a.offset() < b.offset();
          });
          std::vector<merged_read> merged;
          uint64_t total = bytes;
          auto gap       = _base->io_ctx()->merge_gap_size();
          for (auto const& slice : ordered) {
            uint64_t offset = slice.offset(), end = offset + slice.size();
            if (!merged.empty()) {
              auto& last    = merged.back();
              auto last_end = last.offset + last.length;
              auto extra    = offset > last_end ? offset - last_end : 0;
              if (extra <= gap &&
                  extra <= per_callback_bytes - std::min<uint64_t>(total, per_callback_bytes)) {
                if (extra || !last.destination ||
                    reinterpret_cast<std::uintptr_t>(slice.dst) !=
                      reinterpret_cast<std::uintptr_t>(last.destination) + offset - last.offset)
                  last.destination = nullptr;
                last.length = std::max(last_end, end) - last.offset;
                total += extra;
                continue;
              }
            }
            merged.push_back({offset, uint64_t(slice.size()), slice.dst, {}});
          }
          std::vector<io::slice> physical;
          for (auto& item : merged) {
            if (!item.destination) {
              item.buffer.resize(item.length);
              item.destination = item.buffer.data();
            }
            physical.emplace_back(item.offset, item.length, item.destination);
          }
          auto fetched      = _base->io_ctx()->host_readv_async_io(object, physical).get();
          uint64_t expected = 0;
          for (auto const& item : merged)
            expected += item.length;
          if (fetched != expected) throw std::runtime_error("Vortex REST merged read was short");
          for (auto const& slice : slices) {
            auto item = std::find_if(merged.begin(), merged.end(), [&](auto const& item) {
              return slice.offset() >= item.offset &&
                     slice.offset() + slice.size() <= item.offset + item.length;
            });
            if (item == merged.end()) throw std::logic_error("Vortex REST merge lost a range");
            if (!item->buffer.empty())
              std::memcpy(
                slice.dst, item->buffer.data() + (slice.offset() - item->offset), slice.size());
          }
          read = bytes;
        } else if (!_cache && _observations->pin_read_observer) {
          read = _base->io_ctx()->host_readv_async_io(object, slices).get();
          if (read == bytes) {
            for (auto const& slice : slices)
              _observations->pin_read_observer->completed(slice.rng);
          }
        } else {
          read = _cache ? source->host_read_ranges_async(slices).get()
                        : _base->io_ctx()->host_readv_async_io(object, slices).get();
        }
      }
    } catch (...) {
      error = std::current_exception();
    }
    if (stream) {
      auto const status = cudaStreamSynchronize(stream->get());
      check_cuda_health(status);
      if (status != cudaSuccess && !error) {
        error = std::make_exception_ptr(std::runtime_error(
          std::string("Vortex reader final drain failed: ") + cudaGetErrorName(status)));
      }
    }
    if (prefetched.valid()) {
      try {
        prefetched.get();
      } catch (...) {
        if (!error) error = std::current_exception();
      }
    }
    _observations->read_wait_ns += elapsed(start);
    if (error) std::rethrow_exception(error);
    if (read != bytes) throw std::runtime_error("Vortex Sirius IO returned a short read");
    if (_base->io_ctx()->type() != io::io_context_type::restful) validate_local_source(object);
    for (auto& range : ranges)
      range.bytes_read = range.length;
  } catch (...) {
    ++_observations->errors;
    throw;
  }
}

query_sources::query_sources(io_mode mode,
                             std::string path,
                             std::shared_ptr<retained_host_source> retained,
                             std::optional<::vortex::HostReadAssemblyLimits> assembly_limits,
                             std::shared_ptr<retained_remote_source> remote,
                             std::shared_ptr<const ::vortex::FileMetadata> metadata,
                             uint32_t remote_concurrency)
  : _mode(mode),
    _assembly_limits(assembly_limits),
    _remote_concurrency(remote_concurrency),
    _path(std::move(path)),
    _retained(std::move(retained)),
    _remote(std::move(remote)),
    _metadata(std::move(metadata))
{
  if (_remote && !_metadata)
    throw std::invalid_argument("Vortex remote device source requires bound metadata");
  read_options options;
  options.assembly_limits = assembly_limits;
  validate_read_options(options, bridges_io(mode) || bool(_remote));
}
void query_sources::prepare(std::shared_ptr<io::ioctx> context)
{
  auto lease = _domain->enter();
  if (_remote) {
    if (!context || context->type() != io::io_context_type::restful)
      throw std::runtime_error("Vortex s3:// scans require the Sirius REST backend");
    auto base = _remote->scan_datasource();
    std::lock_guard lock(_mutex);
    if (_base) throw std::logic_error("Vortex query source prepared twice");
    _observations->cache_available = base->uses_fs_cache();
    _base                          = std::move(base);
    return;
  }
  if (!bridges_io(_mode)) return;
  if (!context || context->type() != io::io_context_type::uring)
    throw std::runtime_error("Vortex local bridge requires the configured uring backend");
  if (!_retained) throw std::runtime_error("Vortex bridge has no retained bind generation");
  _retained->validate();
  auto base = std::make_shared<io::datasource>(std::move(context), _retained->object());
  std::lock_guard lock(_mutex);
  if (_base) throw std::logic_error("Vortex query source prepared twice");
  _observations->cache_available = base->uses_fs_cache();
  _base                          = std::move(base);
}
::vortex::DataSource query_sources::source(::vortex::Session const& session, int device)
{
  auto lease = _domain->enter();
  std::shared_ptr<std::promise<::vortex::DataSource>> promise;
  std::shared_future<::vortex::DataSource> future;
  std::shared_ptr<io::datasource> base;
  {
    std::lock_guard lock(_mutex);
    auto found = _sources.find(device);
    if (found != _sources.end())
      future = found->second;
    else {
      promise = std::make_shared<std::promise<::vortex::DataSource>>();
      future  = promise->get_future().share();
      _sources.emplace(device, future);
    }
    base = _base;
  }
  if (promise) {
    auto start = clock_type::now();
    try {
      auto source = [&] {
        if (_remote) {
          auto reader = std::make_shared<sirius_host_source>(
            base, _domain, _observations, true, device, _remote_concurrency);
          auto const width             = reader->limits().max_batch_ranges;
          _observations->logical_width = width;
          auto const* rest = dynamic_cast<io::rest::rest_ioctx const*>(base->io_ctx().get());
          if (remote_device_read_for(rest != nullptr && rest->supports_device_read()))
            return ::vortex::cudf::open_direct_device_source(
              session,
              reader,
              *_metadata,
              _assembly_limits.value_or(device_read_assembly_limits),
              0);
          return ::vortex::cudf::open_device_source(
            session, reader, *_metadata, _assembly_limits, 0);
        }
        if (_mode == io_mode::cuda_mmap) return ::vortex::cudf::open_mmap_source(session, _path);
        if (_mode == io_mode::cuda_device)
          return ::vortex::cudf::open_device_source(session, _path);
        if (!bridges_io(_mode)) return ::vortex::DataSource::open(session, {_path});
        if (_mode == io_mode::cuda_device_cached) {
          auto reader = std::make_shared<sirius_host_source>(
            base, _domain, _observations, true, device, device_read_concurrency);
          return ::vortex::cudf::open_device_source(session, reader, _assembly_limits);
        }
        auto reader = std::make_shared<sirius_host_source>(
          base, _domain, _observations, _mode == io_mode::uring_cached, device);
        return _assembly_limits
                 ? ::vortex::DataSource::from_read_source(session, reader, *_assembly_limits)
                 : ::vortex::DataSource::from_read_source(session, reader);
      }();
      ++_observations->source_opens;
      _observations->source_open_ns += elapsed(start);
      promise->set_value(std::move(source));
    } catch (...) {
      _observations->source_open_ns += elapsed(start);
      // Existing waiters own copies of this future. Let later callers start a fresh open.
      {
        std::lock_guard lock(_mutex);
        _sources.erase(device);
      }
      promise->set_exception(std::current_exception());
    }
  }
  auto wait_start = clock_type::now();
  auto result     = future.get();  // No map/admission lock held while opening or waiting.
  _observations->source_wait_ns += elapsed(wait_start);
  return result;
}
std::unique_ptr<query_sources::lookahead_source> query_sources::duplicate_for_lookahead()
{
  auto result = std::make_unique<lookahead_source>(_domain);
  if (_mode != io_mode::uring_cached && !(_remote && _mode == io_mode::cuda_device)) return nullptr;
  std::shared_ptr<io::datasource> base;
  {
    std::lock_guard lock(_mutex);
    base = _base;
  }
  if (!base || !base->uses_fs_cache()) return nullptr;
  if (!_remote) _retained->validate();
  result->datasource = base->duplicate();
  return result;
}

std::function<void()> query_sources::cleanup() const
{
  return [domain = _domain] { domain->close_and_drain(); };
}

namespace {
std::string json_string(std::string_view value)
{
  constexpr char hex[] = "0123456789abcdef";
  std::string result   = "\"";
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      result += '\\';
      result += char(c);
    } else if (c < 0x20) {
      result += "\\u00";
      result += hex[c >> 4];
      result += hex[c & 15];
    } else
      result += char(c);
  }
  return result + '"';
}
char const* phase_name(batch_observations::phase phase)
{
  switch (phase) {
    case batch_observations::phase::normal: return "normal";
    case batch_observations::phase::predicate: return "predicate";
    case batch_observations::phase::payload: return "payload";
  }
  return "unavailable";
}
char const* assembly_name(batch_observations::assembly value)
{
  switch (value) {
    case batch_observations::assembly::empty: return "empty";
    case batch_observations::assembly::borrow: return "borrow";
    case batch_observations::assembly::copy: return "copy";
    case batch_observations::assembly::concat: return "concat";
    case batch_observations::assembly::unavailable: return "unavailable";
  }
  return "unavailable";
}
}  // namespace
batch_observations::batch_observations(std::string file,
                                       std::string generation,
                                       io_mode mode,
                                       read_options options)
  : _file(std::move(file)), _generation(std::move(generation)), _mode(mode), _options(options)
{
}
void batch_observations::add(uint64_t& counter, uint64_t value) noexcept
{
  if (value > std::numeric_limits<uint64_t>::max() - counter) {
    counter   = std::numeric_limits<uint64_t>::max();
    _complete = false;
  } else
    counter += value;
}
void batch_observations::enter() noexcept
{
  try {
    std::lock_guard lock(_mutex);
    if (_emitted) _complete = false;
    add(_attempts, 1);
    add(_active, 1);
  } catch (...) {
    _complete = false;
  }
}
batch_observations::attempt::attempt(std::shared_ptr<batch_observations> observations,
                                     uint64_t begin,
                                     uint64_t end,
                                     int device,
                                     phase kind) noexcept
  : _observations(std::move(observations)), _begin(begin), _end(end), _device(device), _phase(kind)
{
  if (_observations) _observations->enter();
}
batch_observations::attempt::~attempt()
{
  if (_observations)
    _observations->finish(_begin, _end, _device, _phase, {}, assembly::unavailable, false);
}
void batch_observations::attempt::finish(std::span<::vortex::cudf::Batch const> batches,
                                         assembly branch) noexcept
{
  if (!_observations) return;
  _observations->finish(_begin, _end, _device, _phase, batches, branch, true);
  _observations.reset();
}
void batch_observations::finish(uint64_t begin,
                                uint64_t end,
                                int device,
                                phase kind,
                                std::span<::vortex::cudf::Batch const> batches,
                                assembly branch,
                                bool success) noexcept
{
  try {
    std::lock_guard lock(_mutex);
    if (_active)
      --_active;
    else
      _complete = false;
    if (_emitted) _complete = false;
    if (success)
      add(_succeeded, 1);
    else {
      add(_failed, 1);
      _complete = false;
    }
    uint64_t rows = 0;
    if (success) {
      for (auto const& batch : batches)
        add(rows, uint64_t(batch.view().num_rows()));
      add(_imported_batches, batches.size());
      add(_imported_rows, rows);
      auto index = size_t(branch);
      if (index >= _branches.size())
        _complete = false;
      else
        add(_branches[index], 1);
      if (branch == assembly::concat) {
        add(_concat_batches, batches.size());
        add(_concat_rows, rows);
      }
    }
    if (_records.size() >= record_limit || batches.size() > batch_row_entry_limit - _row_entries) {
      _complete = false;
      return;
    }
    record result{begin, end, device, kind, success, {}, branch};
    result.rows.reserve(batches.size());
    for (auto const& batch : batches)
      result.rows.push_back(uint64_t(batch.view().num_rows()));
    _records.push_back(std::move(result));
    _row_entries += batches.size();
  } catch (...) {
    _complete = false;
  }
}
std::optional<std::string> batch_observations::take_summary() noexcept
{
  try {
    std::lock_guard lock(_mutex);
    if (_emitted) return std::nullopt;
    _emitted = true;
    if (_active) _complete = false;
    std::sort(_records.begin(), _records.end(), [](record const& a, record const& b) {
      auto left =
        std::tuple{a.begin, a.end, a.device, std::string_view(phase_name(a.kind)), a.success};
      auto right =
        std::tuple{b.begin, b.end, b.device, std::string_view(phase_name(b.kind)), b.success};
      if (left != right) return left < right;
      if (a.rows != b.rows) return a.rows < b.rows;
      return std::string_view(assembly_name(a.branch)) < std::string_view(assembly_name(b.branch));
    });
    std::ostringstream out;
    out << "{\"version\":1,\"file\":" << json_string(_file)
        << ",\"source_generation\":" << json_string(_generation)
        << ",\"io_mode\":" << json_string(io_mode_name(_mode)) << ",\"requested_policy\":"
        << json_string(output_policy_name(_options.output_batching_policy)) << ",\"assembly\":";
    if (_options.assembly_limits)
      out << "{\"max_logical_read_bytes\":" << _options.assembly_limits->max_logical_read_bytes
          << ",\"max_live_bytes_per_source\":" << _options.assembly_limits->max_live_bytes << '}';
    else
      out << "null";
    out << ",\"complete\":" << (_complete.load() ? "true" : "false")
        << ",\"record_limit\":" << record_limit
        << ",\"batch_row_entry_limit\":" << batch_row_entry_limit
        << ",\"records_retained\":" << _records.size()
        << ",\"batch_row_entries_retained\":" << _row_entries << ",\"attempts\":" << _attempts
        << ",\"succeeded\":" << _succeeded << ",\"failed\":" << _failed
        << ",\"imported_batches\":" << _imported_batches << ",\"imported_rows\":" << _imported_rows
        << ",\"empty\":" << _branches[0] << ",\"borrow\":" << _branches[1]
        << ",\"copy\":" << _branches[2] << ",\"concat\":" << _branches[3]
        << ",\"concat_input_batches\":" << _concat_batches
        << ",\"concat_input_rows\":" << _concat_rows
        << ",\"rust_planning_branch\":\"unavailable\",\"prefilter_intervals\":\"unavailable\","
           "\"records\":[";
    bool first = true;
    for (auto const& record : _records) {
      if (!first) out << ',';
      first = false;
      out << "{\"row_begin\":" << record.begin << ",\"row_end\":" << record.end
          << ",\"device\":" << record.device
          << ",\"phase\":" << json_string(phase_name(record.kind)) << ",\"requested_policy\":"
          << json_string(output_policy_name(_options.output_batching_policy)) << ",\"status\":\""
          << (record.success ? "ok" : "failed") << "\",\"emitted_batch_rows\":[";
      for (size_t i = 0; i < record.rows.size(); ++i) {
        if (i) out << ',';
        out << record.rows[i];
      }
      out << "],\"assembly\":" << json_string(assembly_name(record.branch)) << '}';
    }
    out << "]}";
    return out.str();
  } catch (...) {
    _complete = false;
    return std::nullopt;
  }
}
void batch_observations::emit() noexcept
{
  try {
    if (auto summary = take_summary()) SIRIUS_LOG_INFO("[vortex-batch] {}", *summary);
  } catch (...) {
    _complete = false;
  }
}
}  // namespace sirius::vortex_scan
