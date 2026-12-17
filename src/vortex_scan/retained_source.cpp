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

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/rest/rest_ioctx.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <fcntl.h>

#include <limits>
#include <string_view>
#include <system_error>

namespace sirius::vortex_scan {
namespace io = cucascade::io;
namespace {
std::atomic<std::uint64_t> retained_reads{0};
}
std::uint64_t testing::retained_source_read_count()
{
  return retained_reads.load(std::memory_order_relaxed);
}
io_mode parse_io_mode(std::string_view value)
{
  if (value.empty() || value == "uring_cached") return io_mode::uring_cached;
  if (value == "native_per_split") return io_mode::native_per_split;
  if (value == "native_shared") return io_mode::native_shared;
  if (value == "uring_uncached") return io_mode::uring_uncached;
  if (value == "cuda_mmap") return io_mode::cuda_mmap;
  if (value == "cuda_device") return io_mode::cuda_device;
  if (value == "cuda_device_cached") return io_mode::cuda_device_cached;
  throw std::invalid_argument("Unknown Vortex IO mode: " + std::string(value));
}
io_mode default_io_mode_for_path(std::string_view path) noexcept
{
  return remote_path(path) ? io_mode::cuda_device : io_mode::uring_cached;
}
std::string_view io_mode_name(io_mode mode)
{
  switch (mode) {
    case io_mode::native_per_split: return "native_per_split";
    case io_mode::native_shared: return "native_shared";
    case io_mode::uring_uncached: return "uring_uncached";
    case io_mode::uring_cached: return "uring_cached";
    case io_mode::cuda_mmap: return "cuda_mmap";
    case io_mode::cuda_device: return "cuda_device";
    case io_mode::cuda_device_cached: return "cuda_device_cached";
  }
  throw std::invalid_argument("Invalid Vortex IO mode");
}
bool bridges_io(io_mode mode) noexcept
{
  return mode == io_mode::uring_uncached || mode == io_mode::uring_cached ||
         mode == io_mode::cuda_device_cached;
}
callback_domain::lease callback_domain::enter()
{
  std::lock_guard lock(_mutex);
  if (_closed) throw std::runtime_error("Vortex IO callback domain is closed");
  ++_active;
  return lease(*this);
}
callback_domain::lease::~lease()
{
  std::lock_guard lock(_owner._mutex);
  if (--_owner._active == 0) _owner._condition.notify_all();
}
void callback_domain::close_and_drain() noexcept
{
  std::unique_lock lock(_mutex);
  _closed = true;
  _condition.wait(lock, [&] { return _active == 0; });
}
bool callback_domain::closed() const
{
  std::lock_guard lock(_mutex);
  return _closed;
}
namespace {
class retained_file final : public io::uring::local_io_object {
 public:
  retained_file(std::string path, io::file_descriptor buffered, io::file_descriptor direct)
    : local_io_object(std::move(path), std::move(buffered), std::move(direct), 0),
      _identity(inspect(fd()))
  {
    if (size() != _identity.size) throw std::runtime_error("Vortex file changed during open");
  }
  void validate_unchanged() const
  {
    std::lock_guard lock(_validation_mutex);
    auto const now         = inspect(fd());
    bool const unlink_only = now.device == _identity.device && now.inode == _identity.inode &&
                             now.size == _identity.size && now.mtime_sec == _identity.mtime_sec &&
                             now.mtime_nsec == _identity.mtime_nsec && now.links < _identity.links;
    if (now != _identity && !unlink_only) {
      throw std::runtime_error("Vortex source changed while open: " + object_path());
    }
    // Size is immutable; update only fields that an unlink may change so size()
    // remains safe to read without the validation mutex.
    _identity.links      = now.links;
    _identity.ctime_sec  = now.ctime_sec;
    _identity.ctime_nsec = now.ctime_nsec;
  }

 private:
  struct identity {
    std::uintmax_t device, inode, links;
    std::size_t size;
    std::intmax_t mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    bool operator==(identity const&) const = default;
  };

  static identity inspect(int fd)
  {
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      throw std::system_error(errno, std::generic_category(), "local_io_object: fstat");
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0 ||
        static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<std::size_t>::max()) {
      throw std::runtime_error("local_io_object: expected regular file with representable size");
    }
    return {st.st_dev,
            st.st_ino,
            st.st_nlink,
            static_cast<std::size_t>(st.st_size),
            st.st_mtim.tv_sec,
            st.st_mtim.tv_nsec,
            st.st_ctim.tv_sec,
            st.st_ctim.tv_nsec};
  }

  mutable identity _identity;
  mutable std::mutex _validation_mutex;
};
}  // namespace
void validate_local_source(io::io_object const& object)
{
  dynamic_cast<retained_file const&>(object).validate_unchanged();
}
retained_host_source::retained_host_source(std::shared_ptr<io::uring::local_io_object> object)
  : _object(std::move(object))
{
  if (!_object) throw std::invalid_argument("Vortex retained source requires an object");
  validate();
  _generation = _object->identity_cache_key();
}
std::shared_ptr<retained_host_source> retained_host_source::open(std::string const& path)
{
  io::file_descriptor fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
  if (!fd) throw std::system_error(errno, std::generic_category(), "Vortex retained open");
  auto descriptor_path = "/proc/self/fd/" + std::to_string(fd.get());
  io::file_descriptor direct(::open(descriptor_path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT));
  return std::make_shared<retained_host_source>(
    std::make_shared<retained_file>(path, std::move(fd), std::move(direct)));
}
uint64_t retained_host_source::size() const
{
  validate();
  auto bytes = _object->size();
  validate();
  return bytes;
}
::vortex::HostReadLimits retained_host_source::limits() const
{
  return {4, 16 * 1024 * 1024, 1, 64 * 1024 * 1024};
}
int retained_host_source::fd() const { return _object->fd(); }
void retained_host_source::validate() const { validate_local_source(*_object); }
std::string const& retained_host_source::generation() const { return _generation; }
void retained_host_source::read_ranges(std::span<::vortex::HostReadRange> ranges)
{
  retained_reads.fetch_add(1, std::memory_order_relaxed);
  validate();
  auto bound = limits();
  if (ranges.size() > bound.max_batch_ranges)
    throw std::invalid_argument("Vortex read batch exceeds bound");
  for (auto& range : ranges) {
    range.bytes_read = 0;
    if (range.length > bound.max_read_bytes || range.offset > _object->size() ||
        range.length > _object->size() - range.offset || (range.length && !range.destination))
      throw std::invalid_argument("Vortex read outside retained source or byte bound");
  }
  for (auto& range : ranges) {
    size_t read = 0;
    while (read < range.length) {
      auto n = ::pread(_object->fd(),
                       range.destination + read,
                       range.length - read,
                       static_cast<off_t>(range.offset + read));
      if (n < 0 && errno == EINTR) continue;
      if (n < 0) throw std::system_error(errno, std::generic_category(), "Vortex retained pread");
      if (!n) throw std::runtime_error("Vortex retained pread returned a short read");
      read += static_cast<size_t>(n);
      _bytes_read.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    }
  }
  validate();
  for (auto& range : ranges)
    range.bytes_read = range.length;
}
std::shared_ptr<retained_remote_source> retained_remote_source::open(
  std::shared_ptr<io::rest::rest_ioctx> context, std::string const& path)
{
  if (!context) throw std::invalid_argument("Vortex remote source requires the REST backend");
  auto result      = std::make_shared<retained_remote_source>();
  result->_context = std::move(context);
  result->_object  = std::dynamic_pointer_cast<io::rest::rest_io_object>(
    result->_context->open_io_object(path, io::open_hint::parquet_footer_probe));
  auto const& object = result->_object;
  if (!object || !object->validation_tag_is_strong())
    throw std::runtime_error("Vortex remote reads require a strong ETag");
  result->_scan_object = std::make_shared<io::rest::rest_io_object>(
    path, object->bucket(), object->key(), object->size(), std::string(object->validation_tag()));
  return result;
}
uint64_t retained_remote_source::size() const { return _object->size(); }
::vortex::HostReadLimits retained_remote_source::limits() const
{
  return {4, 16 * 1024 * 1024, 1, 64 * 1024 * 1024};
}
std::string const& retained_remote_source::path() const { return _object->object_path(); }
void retained_remote_source::validate() const
{
  auto current = _context->open_io_object(_object->object_path());
  if (current->identity() != _object->identity())
    throw std::runtime_error("Vortex retained object changed");
}
std::string const& retained_remote_source::generation() const
{
  return _object->raw_file_cache_id();
}
std::shared_ptr<io::datasource> retained_remote_source::scan_datasource() const
{
  return std::make_shared<io::datasource>(_context, _scan_object);
}
void retained_remote_source::read_ranges(std::span<::vortex::HostReadRange> ranges)
{
  std::vector<io::slice> slices;
  uint64_t bytes = 0;
  if (ranges.size() > limits().max_batch_ranges)
    throw std::invalid_argument("Vortex remote read batch exceeds bound");
  for (auto& range : ranges) {
    range.bytes_read = 0;
    if (range.length > limits().max_read_bytes || range.offset > size() ||
        range.length > size() - range.offset || (range.length && !range.destination))
      throw std::invalid_argument("Vortex read outside remote source or byte bound");
    if (range.length) slices.emplace_back(range.offset, range.length, range.destination);
    bytes += range.length;
  }
  auto object = _bound.load() ? _scan_object : _object;
  if (!slices.empty() && _context->host_readv_async_io(*object, slices).get() != bytes)
    throw std::runtime_error("Vortex remote source returned a short read");
  for (auto& range : ranges)
    range.bytes_read = range.length;
}
}  // namespace sirius::vortex_scan
