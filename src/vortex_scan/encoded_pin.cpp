/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */

#include "vortex_scan/encoded_pin.hpp"

#include "cuda/device_health.hpp"
#include "cudf/column_data_buffer.hpp"
#include "cudf/cudf_utils.hpp"
#include "data/encoded_pin_representation.hpp"
#include "helper/numeric_narrowing.hpp"
#include "log/logging.hpp"
#include "memory/defragmenter_oom_policy.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/scan/decoded_batch_representation.hpp"
#include "op/scan/vortex_gpu_ingestible.hpp"
#include "pin_table.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "vortex_scan/completed_read_observer.hpp"
#include "vortex_scan/footer_bounds.hpp"
#include "vortex_scan/pin_staging.hpp"
#include "vortex_scan/transfer_options.hpp"
#include "vortex_scan/vortex.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_managed_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_async_view_memory_resource.hpp>

#include <cuda.h>
#include <cuda/memory_resource>

#include <absl/cleanup/cleanup.h>
#include <codegen/selection/selection.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/error.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/uring/uring_reactor.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/common/types/decimal.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

namespace sirius::vortex_scan {
namespace io = cucascade::io;

struct pin_staging_region {
  void* data           = nullptr;
  std::size_t capacity = 0;
  ~pin_staging_region() noexcept;
};

pin_staging_region::~pin_staging_region() noexcept
{
  if (data && cudaFreeHost(data) != cudaSuccess) {
    try {
      SIRIUS_LOG_ERROR("[vortex_pin] could not free persistent pinned staging region");
    } catch (...) {
    }
  }
}

std::shared_ptr<pin_staging_region const> pin_staging_arena::acquire(std::size_t bytes,
                                                                     std::size_t limit,
                                                                     std::size_t max_lease_bytes,
                                                                     bool allow_growth)
{
  std::lock_guard lock(mutex_);
  std::size_t total = 0;
  for (auto const& region : pin_staging_)
    total += region ? region->capacity : 0;
  // A reduced limit can discard idle regions, never a leased/quarantined one.
  for (auto& region : pin_staging_) {
    if (total > limit && region && region.use_count() == 1) {
      total -= region->capacity;
      region.reset();
    }
  }
  if (!bytes || bytes > limit || bytes > max_lease_bytes || total > limit) return {};
  std::shared_ptr<pin_staging_region const>* best = nullptr;
  bool needs_more_headroom                        = false;
  for (auto& region : pin_staging_) {
    if (region && region.use_count() == 1 && region->capacity >= bytes) {
      if (region->capacity > max_lease_bytes)
        needs_more_headroom = true;
      else if (!best || region->capacity < (*best)->capacity)
        best = &region;
    }
  }
  if (best) return *best;
  // Pressure selects the pool instead of shrinking/reallocating an already
  // sufficient region on each split. Persistent regions grow only on demand.
  if (needs_more_headroom || !allow_growth) return {};
  auto slot = pin_staging_.end();
  for (auto it = pin_staging_.begin(); it != pin_staging_.end(); ++it) {
    if (!*it || it->use_count() == 1) {
      slot = it;
      break;
    }
  }
  if (slot == pin_staging_.end()) return {};
  // Free an idle predecessor before growing so transient pinned capacity is also
  // bounded. Leave active regions untouched even when both slots are occupied.
  if (*slot) {
    total -= (*slot)->capacity;
    slot->reset();
  }
  for (auto& region : pin_staging_) {
    if (bytes > limit - total && region && region.use_count() == 1) {
      total -= region->capacity;
      region.reset();
    }
  }
  if (bytes > limit - total) return {};
  auto region       = std::make_shared<pin_staging_region>();
  auto const status = cudaHostAlloc(&region->data, bytes, cudaHostAllocPortable);
  if (status == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return {};
  }
  CUCASCADE_CUDA_TRY(status);
  region->capacity = bytes;
  *slot            = std::move(region);
  ++allocation_count_;
  return *slot;
}

namespace {
std::atomic<std::uint64_t> decoded_splits{0};

std::atomic<testing::pin_scope*> active_test_scope{nullptr};
std::atomic<std::uint64_t> host_allocation_count{0}, quarantine_count{0};
struct host_pool_context {
  cucascade::memory::memory_space* space;
  cudaMemPool_t pool;
  std::mutex mutex;
  std::uint64_t next_failure = 1;
  std::unordered_map<std::uint64_t, std::exception_ptr> failures;

  void rethrow_error(std::string_view message)
  {
    constexpr std::string_view prefix = "[vortex_pool_failure=";
    auto const start                  = message.find(prefix);
    if (start == std::string_view::npos) return;
    message.remove_prefix(start + prefix.size());
    std::uint64_t token = 0;
    auto const parsed   = std::from_chars(message.data(), message.data() + message.size(), token);
    if (parsed.ec != std::errc{} || parsed.ptr == message.data() + message.size() ||
        *parsed.ptr != ']')
      return;
    std::exception_ptr error;
    {
      std::lock_guard lock(mutex);
      auto failure = failures.find(token);
      if (failure == failures.end()) return;
      error = std::move(failure->second);
      failures.erase(failure);
    }
    std::rethrow_exception(error);
  }
};

cudaMemPool_t scan_pool(cucascade::memory::memory_space& space)
{
  auto* adaptor = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto upstream = adaptor->get_upstream_resource();
  if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream))
    return mr->pool_handle();
  if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_view_memory_resource>(&upstream))
    return mr->pool_handle();
  if (auto* mr = ::cuda::mr::resource_cast<rmm::mr::cuda_async_managed_memory_resource>(&upstream))
    return mr->pool_handle();
  throw duckdb::NotImplementedException("Vortex pins require a cuCascade CUDA async pool");
}

char host_pool_allocation_token;
void release_host_pool_allocation(void*) noexcept
{
  try {
    if (auto* scope = active_test_scope.load()) {
      std::lock_guard lock(scope->mutex);
      ++scope->pool_releases;
    }
  } catch (...) {
    // The release ABI has no error return; this token carries no allocation charge.
    try {
      SIRIUS_LOG_ERROR("[vortex_pin] pool release observation failed");
    } catch (...) {
    }
  }
}

void* allocate_from_host_pool(void* opaque,
                              std::size_t bytes,
                              void* raw_stream,
                              std::uint64_t* pointer,
                              std::uint64_t* failure) noexcept
{
  auto& context = **static_cast<std::shared_ptr<host_pool_context>*>(opaque);
  try {
    if (auto* scope = active_test_scope.load(); scope && scope->before_pool_allocate)
      scope->before_pool_allocate(bytes);
    rmm::cuda_set_device_raii device{rmm::cuda_device_id{context.space->get_device_id()}};
    // Task admission covers scratch and outputs. Allocate from its pool without reserving twice.
    auto allocate = [&](std::size_t size, ::cuda::stream_ref stream) -> void* {
      void* ptr   = nullptr;
      auto status = cudaSuccess;
      if (auto* scope = active_test_scope.load(); scope && scope->physical_allocation_status)
        status = static_cast<cudaError_t>(scope->physical_allocation_status(size));
      if (status == cudaSuccess)
        status = cudaMallocFromPoolAsync(&ptr, size, context.pool, stream.get());
      if (status != cudaSuccess) (void)cudaGetLastError();
      check_cuda_health(status);
      if (status != cudaSuccess && status != cudaErrorMemoryAllocation)
        throw std::runtime_error(std::string("Vortex pool allocation: ") +
                                 cudaGetErrorString(status));
      if (status == cudaErrorMemoryAllocation)
        throw cucascade::memory::cucascade_out_of_memory(
          cudaGetErrorString(status),
          cucascade::memory::MemoryError::ALLOCATION_FAILED,
          size,
          0,
          context.pool);
      return ptr;
    };
    ::cuda::stream_ref stream{static_cast<cudaStream_t>(raw_stream)};
    void* ptr = nullptr;
    try {
      ptr = allocate(bytes, stream);
    } catch (cucascade::memory::cucascade_out_of_memory const&) {
      // Reuse Sirius's fragmentation check, trim and one retry on this SAME pool.
      sirius::memory::defragmenter_oom_policy policy;
      ptr = policy.handle_oom(bytes, stream, std::current_exception(), allocate);
    }
    *pointer = reinterpret_cast<std::uintptr_t>(ptr);
    if (auto* scope = active_test_scope.load()) {
      std::lock_guard lock(scope->mutex);
      ++scope->pool_allocations;
      CUmemoryPool actual = nullptr;
      if (!bytes || (cuPointerGetAttribute(&actual,
                                           CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                                           reinterpret_cast<CUdeviceptr>(ptr)) == CUDA_SUCCESS &&
                     actual == reinterpret_cast<CUmemoryPool>(context.pool)))
        ++scope->pool_pointer_checks;
      scope->pool_allocation_bytes += bytes;
      scope->pool_handle = reinterpret_cast<std::uintptr_t>(context.pool);
    }
    // The callback ABI requires a nonnull success token; it carries no allocation charge.
    return &host_pool_allocation_token;
  } catch (...) {
    // Registration itself can allocate. Never let bad_alloc (or a lock error) escape
    // this noexcept callback; token zero requests Rust's non-token fallback error.
    *failure = 0;
    try {
      auto error = std::current_exception();
      std::lock_guard lock(context.mutex);
      if (context.next_failure != 0) {
        auto const token = context.next_failure++;
        if (auto* scope = active_test_scope.load(); scope && scope->fail_pool_failure_registration)
          throw std::bad_alloc{};
        context.failures.emplace(token, std::move(error));
        *failure = token;
      }
    } catch (...) {
    }
    return nullptr;
  }
}

void release_host_pool_failure(void* opaque, std::uint64_t token) noexcept
{
  try {
    auto& context = **static_cast<std::shared_ptr<host_pool_context>*>(opaque);
    std::lock_guard lock(context.mutex);
    context.failures.erase(token);
  } catch (...) {
    try {
      SIRIUS_LOG_ERROR("[vortex_pin] pool failure-token release failed");
    } catch (...) {
    }
  }
}

::vortex::Session pool_session(::vortex::Session const& session,
                               std::shared_ptr<host_pool_context> const& context)
{
  auto owner = std::make_unique<std::shared_ptr<host_pool_context>>(context);
  vx_cuda_memory_pool pool{};
  pool.pool            = context->pool;
  pool.ctx             = owner.release();
  pool.allocate        = allocate_from_host_pool;
  pool.release_charge  = release_host_pool_allocation;
  pool.release_failure = release_host_pool_failure;
  pool.release         = [](void* owner) noexcept {
    try {
      delete static_cast<std::shared_ptr<host_pool_context>*>(owner);
    } catch (...) {
      try {
        SIRIUS_LOG_ERROR("[vortex_pin] pool context release failed");
      } catch (...) {
      }
    }
  };
  vx_error* error = nullptr;
  auto* result =
    vx_cuda_session_with_memory_pool(::vortex::detail::Access::c_ptr(session), pool, &error);
  ::vortex::detail::throw_on_error(error);
  return ::vortex::Session::adopt(result);
}

struct resident_set {
  // RMM buffers and pool callbacks borrow their allocators. Destroy this owner last,
  // including after staging detaches and quarantine outlives the Sirius context.
  std::shared_ptr<memory::sirius_memory_reservation_manager> memory_owner;
  int device;
  pin_integration_options options;
  std::unordered_map<std::string, numeric_range> column_bounds;
  std::shared_ptr<host_pool_context> pool;
  rmm::cuda_stream stream;
  std::unique_ptr<cucascade::memory::reservation> host_reservation;
  std::vector<rmm::device_buffer> device_buffers;
  // Owned until cudaFreeHost succeeds. Only release_resident can retire this set.
  std::vector<void*> host_buffers;
  // Retain pinned split input through cleanup/quarantine if an H2D sync fails.
  std::shared_ptr<void> split_staging;
  std::size_t bytes = 0;
  std::shared_ptr<retained_host_source> file;
  std::shared_ptr<std::promise<void>> after_release;
  std::size_t cleanup_sync_failures = 0;
  bool fail_host_free               = false;
  resident_set* quarantine_next     = nullptr;
  resident_set(int ordinal, std::shared_ptr<memory::sirius_memory_reservation_manager> owner)
    : memory_owner(std::move(owner)), device(ordinal)
  {
  }
};
std::atomic<resident_set*> quarantine_head{nullptr};

void release_resident(resident_set* resident) noexcept
{
  int previous = -1;
  auto status  = cudaGetDevice(&previous);
  if (status == cudaSuccess) status = cudaSetDevice(resident->device);
  if (status == cudaSuccess) {
    if (resident->cleanup_sync_failures) {
      --resident->cleanup_sync_failures;
      status = cudaErrorUnknown;
    } else {
      status = cudaDeviceSynchronize();
    }
  }
  bool const synchronized = status == cudaSuccess;
  // Pop only confirmed frees. On failure the set still owns the remaining
  // pointers and the full reservation, even during bad_alloc unwinding.
  if (synchronized) {
    while (!resident->host_buffers.empty()) {
      status = std::exchange(resident->fail_host_free, false)
                 ? cudaErrorUnknown
                 : cudaFreeHost(resident->host_buffers.back());
      if (status != cudaSuccess) break;
      resident->host_buffers.pop_back();
      --host_allocation_count;
    }
  }
  if (status == cudaSuccess) {
    auto after_release = resident->after_release;
    delete resident;
    if (after_release) {
      try {
        after_release->set_value();
      } catch (...) {
      }
    }
  } else {
    // Intrusive, allocation-free quarantine also works during bad_alloc unwinding.
    ++quarantine_count;
    auto* head = quarantine_head.load();
    do {
      resident->quarantine_next = head;
    } while (!quarantine_head.compare_exchange_weak(head, resident));
    try {
      SIRIUS_LOG_ERROR("Vortex pin cleanup failed during {} ({}); retaining storage",
                       synchronized ? "cudaFreeHost" : "CUDA synchronization",
                       static_cast<int>(status));
    } catch (...) {
    }
  }
  if (previous >= 0) (void)cudaSetDevice(previous);
}

// Detach one snapshot per pin attempt. Concurrent arrivals and entries that
// still cannot be retired stay on the list for a later attempt.
void retire_quarantine() noexcept
{
  auto* resident = quarantine_head.exchange(nullptr);
  while (resident) {
    auto* next = resident->quarantine_next;
    --quarantine_count;
    release_resident(resident);
    resident = next;
  }
}

std::size_t selected_segment_bytes(bind_data const& bind,
                                   std::string_view name,
                                   std::uint64_t begin,
                                   std::uint64_t end)
{
  ::vortex::SegmentHintLimits limits;
  limits.max_segments    = 1ull << 24;
  limits.max_visits      = 1ull << 26;
  limits.max_child_slots = 1ull << 26;
  limits.max_bytes       = bind.retained_source->size();
  std::vector<std::string_view> field{name};
  auto hints = bind.source.segment_hints(field, begin, end, limits);
  if (hints.status != ::vortex::SegmentHintStatus::Ready)
    throw duckdb::NotImplementedException("Vortex pin cannot bound selected split segments");
  std::size_t bytes = 0;
  for (auto const& range : hints.ranges)
    bytes = memory::saturating_add(bytes, range.length);
  return bytes;
}

std::vector<column_decode_size> split_decode_sizes(bind_data const& bind,
                                                   std::vector<std::string> const& names,
                                                   std::uint64_t begin,
                                                   std::uint64_t end,
                                                   ::vortex::DataSource const* source = nullptr)
{
  std::vector<column_decode_size> result(names.size());
  ::vortex::ScanOptions options;
  std::vector<std::string_view> projection(names.begin(), names.end());
  options.projection             = ::vortex::expr::root().select(projection);
  options.row_range              = ::vortex::RowRange{begin, end};
  options.ordered                = true;
  options.output_batching_policy = ::vortex::OutputBatchingPolicy::NaturalBoundaries;
  auto scan                      = (source ? *source : bind.source).scan(options);
  std::uint64_t rows             = 0;
  while (auto partition = scan.next_partition()) {
    while (auto batch = partition->next()) {
      auto const batch_begin = begin + rows;
      rows += batch->size();
      for (std::size_t i = 0; i < names.size(); ++i) {
        auto column = batch->field(i);
        vx_array_decode_bounds bounds{};
        vx_error* error = nullptr;
        auto status = vx_array_inspect_decode_bounds(::vortex::detail::Access::c_ptr(*bind.session),
                                                     ::vortex::detail::Access::c_ptr(column),
                                                     &bounds,
                                                     &error);
        ::vortex::detail::throw_on_error(error);
        if (status != 0) throw duckdb::IOException("Vortex pin decode size inspection failed");
        auto& size = result[i];
        auto add   = [](std::size_t& target, std::uint64_t value) {
          target = memory::saturating_add(target, static_cast<std::size_t>(value));
        };
        add(size.string_bytes, bounds.string_bytes);
        size.max_string_length =
          std::max(size.max_string_length, static_cast<std::size_t>(bounds.string_max_length));
        add(size.dictionary_value_count, bounds.dictionary_value_count);
        add(size.dictionary_value_bytes, bounds.dictionary_value_bytes);
        add(size.scratch_bytes, bounds.scratch_bytes);
        add(size.narrow_scratch_bytes, bounds.narrow_scratch_bytes);
        if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          scope->integer_decode_encodings_by_name[names[i]] |= bounds.integer_decode_kind;
        }
        size.integer_decode_supported =
          size.integer_decode_supported && bounds.integer_decode_supported;
        add(size.predicate_scratch_bytes, bounds.predicate_scratch_bytes);
        add(size.decoded_bytes, bounds.decoded_bytes);
        add(size.host_staging_bytes,
            selected_segment_bytes(bind, names[i], batch_begin, begin + rows));
        size.decimal_storage_width =
          std::max(size.decimal_storage_width, bounds.decimal_storage_width);
        if (size.blocks == 0) size.dictionary_code_width = bounds.dictionary_code_width;
        size.preserve_dictionary = size.preserve_dictionary && bounds.preserve_dictionary &&
                                   size.dictionary_code_width == bounds.dictionary_code_width;
        SIRIUS_LOG_DEBUG(
          "[vortex_pin] inspect column: name='{}' rows=[{},{}) dictionary={} dictionary_values={} "
          "dictionary_code_width={} block_eligible={} split_eligible={}",
          names[i],
          batch_begin,
          begin + rows,
          bounds.dictionary_code_width != 0,
          bounds.dictionary_value_count,
          bounds.dictionary_code_width,
          bounds.preserve_dictionary,
          size.preserve_dictionary);
        size.nullable = column.dtype().nullable();
        ++size.blocks;
        if (bounds.used_string_fallback)
          SIRIUS_LOG_WARN(
            "[vortex_pin] unknown string encoding below column='{}' split=[{},{}) "
            "conservative decoder fallback; scratch_bytes={}",
            names[i],
            begin,
            end,
            bounds.scratch_bytes);
      }
    }
  }
  if (rows != end - begin) throw duckdb::IOException("Vortex pin size inspection row mismatch");
  for (std::size_t i = 0; i < names.size(); ++i)
    result[i].encoded_bytes = selected_segment_bytes(bind, names[i], begin, end);
  return result;
}

std::unique_ptr<cudf::column> string_equals_any(cudf::column_view column,
                                                std::vector<std::string> const& values,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
{
  auto const bool_type = cudf::data_type{cudf::type_id::BOOL8};
  auto keys            = column;
  if (column.type().id() == cudf::type_id::DICTIONARY32)
    keys = cudf::dictionary_column_view(column).keys();
  if (keys.type().id() != cudf::type_id::STRING || values.empty())
    throw duckdb::IOException("Vortex pin predicate expected string keys and equality constants");
  std::unique_ptr<cudf::column> lookup;
  for (auto const& value : values) {
    cudf::string_scalar needle(value, true, stream, mr);
    auto hit =
      cudf::binary_operation(keys, needle, cudf::binary_operator::EQUAL, bool_type, stream, mr);
    lookup =
      lookup
        ? cudf::binary_operation(
            lookup->view(), hit->view(), cudf::binary_operator::LOGICAL_OR, bool_type, stream, mr)
        : std::move(hit);
  }
  if (column.type().id() != cudf::type_id::DICTIONARY32) return lookup;
  auto annotated = cudf::dictionary_column_view(column).get_indices_annotated();
  // gather maps must be non-nullable. Null rows may carry any code; NULLIFY makes them
  // safe to read and the parent mask below restores SQL nullness independently.
  cudf::column_view indices{
    annotated.type(), annotated.size(), annotated.head(), nullptr, 0, annotated.offset()};
  auto gathered = cudf::gather(
    cudf::table_view{{lookup->view()}}, indices, cudf::out_of_bounds_policy::NULLIFY, stream, mr);
  auto result = std::move(gathered->release().front());
  // Arrow's parent validity includes nullable dictionary values. cuDF deliberately imports
  // keys without their mask, so preserve this parent mask on the answer, including null codes.
  auto [mask, nulls] = cudf::bitmask_and(cudf::table_view{{result->view(), column}}, stream, mr);
  result->set_null_mask(std::move(mask), nulls);
  return result;
}

std::size_t decoded_column_bytes(cudf::column_view column, ::cuda::stream_ref stream)
{
  std::size_t bytes = column.nullable() ? cudf::bitmask_allocation_size_bytes(column.size()) : 0;
  if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view strings(column);
    return memory::saturating_add(
      bytes,
      memory::saturating_add(memory::saturating_mul(column.size() + 1, sizeof(int32_t)),
                             strings.chars_size(stream)));
  }
  if (cudf::is_fixed_width(column.type()))
    return memory::saturating_add(
      bytes, memory::saturating_mul(column.size(), cudf::size_of(column.type())));
  for (cudf::size_type child = 0; child < column.num_children(); ++child)
    bytes = memory::saturating_add(bytes, decoded_column_bytes(column.child(child), stream));
  return bytes;
}

class vortex_encoded_representation final : public encoded_pin_representation {
 public:
  vortex_encoded_representation(cucascade::memory::memory_space& space,
                                std::shared_ptr<resident_set> resident,
                                std::shared_ptr<::vortex::DataSource> source,
                                uint64_t begin,
                                uint64_t end,
                                std::vector<std::string> names,
                                std::vector<pinned_column_storage_meta> storage,
                                std::vector<column_decode_size> sizes)
    : encoded_pin_representation(space),
      _resident(std::move(resident)),
      _source(std::move(source)),
      _begin(begin),
      _end(end),
      _names(std::move(names)),
      _storage(std::move(storage)),
      _sizes(std::move(sizes))
  {
  }
  vortex_encoded_representation(vortex_encoded_representation const& other)
    : vortex_encoded_representation(
        const_cast<cucascade::memory::memory_space&>(other.get_memory_space()),
        other._resident,
        other._source,
        other._begin,
        other._end,
        other._names,
        other._storage,
        other._sizes)
  {
    _request = other._request;
  }

  std::unique_ptr<encoded_pin_representation> select_columns(
    std::span<std::size_t const> indices,
    std::span<cudf::data_type const> targets = {}) const override
  {
    std::vector<std::string> names;
    std::vector<pinned_column_storage_meta> storage;
    std::vector<column_decode_size> sizes;
    for (auto index : indices) {
      names.push_back(_names.at(index));
      auto const slot = storage.size();
      auto meta       = _storage.at(index);
      if (slot < targets.size() && can_emit_native_decimal(index, targets[slot])) {
        meta.carrier  = meta.native;
        meta.narrowed = false;
      }
      storage.push_back(meta);
      sizes.push_back(_sizes.at(index));
    }
    return std::make_unique<vortex_encoded_representation>(
      const_cast<cucascade::memory::memory_space&>(get_memory_space()),
      _resident,
      _source,
      _begin,
      _end,
      std::move(names),
      std::move(storage),
      std::move(sizes));
  }
  bool can_emit_native_decimal(std::size_t i, cudf::data_type target) const override
  {
    auto const& meta = _storage.at(i);
    return _resident->options.fused_filter && meta.narrowed && cudf::is_fixed_point(meta.native) &&
           target == meta.native;
  }
  void set_decode_request(pushdown_request request) override
  {
    if (!_resident->options.encoded_filters || _resident->options.fused_filter)
      request.vortex_filter.reset();
    _request = std::move(request);
  }
  void disable_row_selection() override
  {
    auto narrowed                   = decompression_pushdown_scan{_request}.without_row_selection();
    _request                        = narrowed ? narrowed->request() : pushdown_request{};
    _request.row_selection_disabled = true;
  }
  bool supports_membership_selection() const override
  {
    return _resident->options.fused_filter && _resident->options.fused_membership &&
           !_request.row_selection_disabled;
  }
  bool set_membership_probes(std::vector<std::vector<membership_probe>> probes,
                             std::uint64_t generation) override
  {
    // A static range can prune a block before its other key columns need decoding.
    // With more than one such key, leave membership to the downstream filter.
    bool selective_range       = false;
    std::size_t non_range_keys = 0;
    for (std::size_t i = 0; i < _names.size(); ++i) {
      if (i < _request.columns.size() && _request.columns[i].range) {
        auto const& range = *_request.columns[i].range;
        auto const it     = _resident->column_bounds.find(_names[i]);
        if (it == _resident->column_bounds.end()) {
          selective_range |= range.lo != std::numeric_limits<int64_t>::min() ||
                             range.hi != std::numeric_limits<int64_t>::max();
        } else {
          selective_range |= range.lo > it->second.minimum || range.hi < it->second.maximum;
        }
      } else if (i < probes.size() && !probes[i].empty()) {
        ++non_range_keys;
      }
    }
    bool const accept =
      supports_membership_selection() && !(selective_range && non_range_keys >= 2);
    if (!accept) probes.clear();
    _request = decompression_pushdown_scan{_request}
                 .with_membership_probes(std::move(probes), generation)
                 ->request();
    return accept;
  }
  std::unique_ptr<cucascade::idata_representation> clone(::cuda::stream_ref) const override
  {
    return std::make_unique<vortex_encoded_representation>(*this);
  }
  std::int64_t num_rows() const override { return static_cast<std::int64_t>(_end - _begin); }
  std::size_t num_columns() const override { return _names.empty() ? 1 : _names.size(); }
  int decode_device_id() const override { return _resident->device; }
  bool has_predicate_request() const override
  {
    return bool(_request.vortex_filter) ||
           std::any_of(_request.columns.begin(), _request.columns.end(), [](auto const& column) {
             return !column.empty();
           });
  }
  std::size_t get_size_in_bytes() const override
  {
    std::size_t bytes = 0;
    for (auto const& size : _sizes)
      bytes = memory::saturating_add(bytes, size.encoded_bytes);
    return bytes;
  }
  std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    auto const rows = static_cast<std::size_t>(num_rows());
    if (_names.empty()) return memory::saturating_add(rows, 256);
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < _storage.size(); ++i) {
      auto const carrier = _storage[i].carrier;
      std::size_t column = 0;
      if (substitutes(i)) {
        column = rows;
      } else if (cudf::is_fixed_width(carrier)) {
        column = memory::saturating_mul(rows, cudf::size_of(carrier));
      } else if (carrier.id() == cudf::type_id::STRING) {
        column = memory::saturating_add(_sizes[i].string_bytes,
                                        memory::saturating_mul(rows + 1, sizeof(int32_t)));
      } else {
        column = _sizes[i].decoded_bytes;
      }
      if (_sizes[i].nullable) column = memory::saturating_add(column, padded_validity_bytes(rows));
      bytes = memory::saturating_add(bytes, memory::saturating_add(column, 1024));
    }
    return memory::saturating_add(bytes, std::min<std::size_t>(bytes / 4, 65544));
  }

  std::size_t decode_working_set_bytes() const override
  {
    // Only multi-block splits concatenate imported batches into a second output table;
    // single-block splits move the imported table directly when engine_memory is active.
    bool const multi_block =
      std::any_of(_sizes.begin(), _sizes.end(), [](auto const& s) { return s.blocks > 1; });
    std::size_t const output_multiplier =
      (multi_block ? 2 : 1) + (_resident->options.engine_memory ? 0 : 1);
    auto bytes = memory::saturating_mul(output_multiplier, get_uncompressed_data_size_in_bytes());
    // A checked-export context can retain up to 64 KiB of small allocations and their
    // cudarc events between natural blocks, in addition to its existing CUB workspace.
    bytes = memory::saturating_add(bytes, 64 * 1024);
    if (_request.vortex_filter) {
      // Mask bytes, selected indices/ranks, validity and predicate temporaries coexist with
      // the decoded buffers; scratch_bytes and host_staging_bytes are accounted once below.
      bytes = memory::saturating_add(bytes, memory::saturating_mul(num_rows(), 32));
      if (!multi_block) {
        // Fallback filter compaction can hold unfiltered inputs alongside filtered output.
        bytes = memory::saturating_add(bytes, get_uncompressed_data_size_in_bytes());
      }
    }
    for (std::size_t i = 0; i < _sizes.size(); ++i) {
      bytes = memory::saturating_add(bytes,
                                     substitutes(i)      ? _sizes[i].predicate_scratch_bytes
                                     : direct_integer(i) ? _sizes[i].narrow_scratch_bytes
                                                         : _sizes[i].scratch_bytes);
      if (!_resident->options.engine_memory && substitutes(i)) {
        // Deep-copy the preserved dictionary before reducing it to BOOL8. Its keys/codes
        // are larger than the final predicate and are not covered by the output multiplier.
        auto copy =
          memory::saturating_add(_sizes[i].dictionary_value_bytes,
                                 memory::saturating_mul(static_cast<std::size_t>(num_rows()),
                                                        _sizes[i].dictionary_code_width));
        copy  = memory::saturating_add(copy, cudf::bitmask_allocation_size_bytes(num_rows()));
        bytes = memory::saturating_add(bytes, copy);
        bytes = memory::saturating_add(bytes, memory::saturating_mul(_sizes[i].blocks, 2048));
      }
      auto const carrier = _storage[i].carrier;
      bool const direct_decimal =
        _resident->options.engine_types &&
        ((carrier.id() == cudf::type_id::DECIMAL32 && -carrier.scale() <= 9) ||
         (carrier.id() == cudf::type_id::DECIMAL64 && -carrier.scale() <= 18));
      if (carrier != _storage[i].native && !direct_decimal && !direct_integer(i) &&
          cudf::is_fixed_width(_storage[i].native))
        bytes =
          memory::saturating_add(bytes,
                                 memory::saturating_mul(static_cast<std::size_t>(num_rows()),
                                                        2 * cudf::size_of(_storage[i].native)));
      if (get_current_tier() == cucascade::memory::Tier::HOST)
        bytes = memory::saturating_add(bytes, _sizes[i].host_staging_bytes);
      // Each imported natural block owns individually rounded buffers.
      bytes = memory::saturating_add(bytes, memory::saturating_mul(_sizes[i].blocks, 2048));
    }
    return bytes;
  }

  std::unique_ptr<cucascade::idata_representation> decode(
    cucascade::memory::memory_space const* target, ::cuda::stream_ref stream) const
  {
    if (!target || target->get_tier() != cucascade::memory::Tier::GPU ||
        target->get_device_id() != _resident->device)
      throw duckdb::NotImplementedException("Vortex encoded pin must decode on its first GPU (%d)",
                                            _resident->device);
    _resident->file->validate();
    if (auto* scope = active_test_scope.load()) {
      std::lock_guard lock(scope->mutex);
      scope->encoded_scan_ranges.emplace_back(_begin, _end);
      scope->encoded_scan_membership_generations.push_back(_request.membership_generation);
    }
    SIRIUS_LOG_DEBUG(
      "[vortex_pin] decode sees request: tier={} rows=[{},{}) columns={} request_slots={} "
      "has_equality={}",
      get_current_tier() == cucascade::memory::Tier::HOST ? "host" : "gpu",
      _begin,
      _end,
      _names.size(),
      _request.columns.size(),
      has_predicate_request());
    bool const has_membership = std::any_of(_request.columns.begin(),
                                            _request.columns.end(),
                                            [](auto const& c) { return !c.membership.empty(); });
    pushdown_outcome outcome;
    outcome.membership_skipped = has_membership;
    rmm::device_async_resource_ref mr(target->get_default_allocator());
    if (_names.empty()) {
      // DuckDB declares its empty scan column BOOLEAN. Only row cardinality is consumed.
      std::vector<std::unique_ptr<cudf::column>> columns;
      columns.push_back(
        cudf::make_column_from_scalar(cudf::numeric_scalar<bool>(false, true, stream, mr),
                                      static_cast<cudf::size_type>(num_rows()),
                                      stream,
                                      mr));
      ++decoded_splits;
      return std::make_unique<decompression_pushdown_batch_representation>(
        std::make_unique<cudf::table>(std::move(columns)),
        *const_cast<cucascade::memory::memory_space*>(target),
        stream,
        std::move(outcome),
        true);
    }
    ::vortex::cudf::SourcePartitionSpec spec{
      ::vortex::cudf::SplitRows{_begin, _end}, _names, std::nullopt, std::nullopt};
    if (!_resident->options.fused_filter && _resident->options.encoded_filters &&
        _request.vortex_filter)
      spec.filter = *_request.vortex_filter;
    ::vortex::cudf::FusedFilterOutcome fused_outcome;
    if (_resident->options.fused_filter) {
      spec.fused_filter = make_fused_filter_request(_request, _names);
      if (spec.fused_filter) {
        auto& fused = *spec.fused_filter;
        if (_resident->options.fused_strings) {
          for (std::size_t i = 0; i < _names.size(); ++i)
            if (substitutes(i))
              fused.equalities.push_back({_names[i], _request.columns[i].equals_any});
        }
        if (_resident->options.fused_membership) {
          struct candidate {
            std::size_t slot;
            membership_probe const* probe;
          };
          std::vector<candidate> ranked;
          for (std::size_t i = 0; i < _request.columns.size() && i < _names.size(); ++i)
            for (auto const& probe : _request.columns[i].membership)
              ranked.push_back({i, &probe});
          std::stable_sort(ranked.begin(), ranked.end(), [](auto const& a, auto const& b) {
            auto key = [](membership_probe const& p) {
              return std::pair{p.selectivity_rank,
                               p.num_keys ? p.num_keys : std::numeric_limits<std::uint64_t>::max()};
            };
            return key(*a.probe) < key(*b.probe);
          });
          auto const cap =
            std::min(_request.fused_scan.max_membership_sources,
                     std::size_t{8} -
                       std::min(std::size_t{8}, fused.ranges.size() + fused.equalities.size()));
          for (std::size_t m = 0; m < std::min(cap, ranked.size()); ++m) {
            auto const i    = ranked[m].slot;
            auto probe      = *ranked[m].probe;
            auto const type = _storage[i].carrier;
            fused.membership.push_back(
              {_names[i],
               [probe = std::move(probe), type, mr](void const* keys,
                                                    std::uint32_t width,
                                                    bool is_signed,
                                                    std::int64_t rows,
                                                    std::uint32_t const* prior,
                                                    void* raw_stream,
                                                    std::uint32_t* out) -> int {
                 if (!cudf::is_integral(type) && type.id() != cudf::type_id::TIMESTAMP_DAYS &&
                     type.id() != cudf::type_id::DECIMAL32 && type.id() != cudf::type_id::DECIMAL64)
                   return 1;
                 if (8 * cudf::size_of(type) != width ||
                     (cudf::is_integral(type) && cudf::is_signed(type) != is_signed))
                   return 1;
                 ::cuda::stream_ref callback_stream{static_cast<cudaStream_t>(raw_stream)};
                 cudf::column_view column(
                   type, static_cast<cudf::size_type>(rows), keys, nullptr, 0);
                 auto flags = probe.probe(column, prior, callback_stream, mr);
                 if (!flags) return 1;
                 if (flags->type().id() != cudf::type_id::BOOL8 || flags->size() != rows ||
                     flags->nullable())
                   throw duckdb::IOException(
                     "Vortex membership callback returned invalid BOOL8 shape");
                 sirius::codegen::mask_from_bool8(
                   flags->view().data<std::uint8_t>(), rows, out, callback_stream);
                 return 0;
               },
               ranked[m].probe->selectivity_rank,
               ranked[m].probe->num_keys,
               _request.membership_generation});
          }
        }
        // Match compressed_scan.cpp: dynamic joins never certify the scan filter, and
        // equality-only selection does not establish range coverage.
        bool const has_dynamic = _resident->options.fused_membership && has_membership;
        fused.whole_filter     = fused.whole_filter && !fused.ranges.empty() && !has_dynamic;
        bool const has_answers =
          std::any_of(_request.columns.begin(), _request.columns.end(), [](auto const& c) {
            return !c.equals_any.empty() || !c.membership.empty();
          });
        if (fused.whole_filter && !has_answers) {
          for (std::size_t i = 0; i < _request.columns.size() && i < _names.size(); ++i)
            if (_request.columns[i].filter_only && _request.columns[i].range && !substitutes(i))
              fused.filter_only_fields.push_back(_names[i]);
          // cuDF needs a real column to preserve a nonzero row count.
          if (fused.filter_only_fields.size() == _names.size()) fused.filter_only_fields.clear();
        }
        if (fused.ranges.empty() && fused.equalities.empty() && fused.membership.empty())
          spec.fused_filter.reset();
        else if (fused.ranges.size() + fused.equalities.size() + fused.membership.size() > 8)
          spec.fused_filter.reset();
      }
      spec.fused_outcome = &fused_outcome;
    }
    spec.output_batching_policy = ::vortex::OutputBatchingPolicy::NaturalBoundaries;
    for (std::size_t i = 0; i < _storage.size(); ++i)
      if (_resident->options.engine_types &&
          ((_storage[i].carrier.id() == cudf::type_id::DECIMAL32 &&
            -_storage[i].carrier.scale() <= 9) ||
           (_storage[i].carrier.id() == cudf::type_id::DECIMAL64 &&
            -_storage[i].carrier.scale() <= 18)))
        spec.decimal_export_fields.push_back(
          {_names[i], _storage[i].carrier.id() == cudf::type_id::DECIMAL32 ? 32u : 64u});
    for (std::size_t i = 0; i < _storage.size(); ++i) {
      if (direct_integer(i)) {
        auto const carrier = _storage[i].carrier;
        auto width         = static_cast<uint32_t>(8 * cudf::size_of(carrier));
        if (auto* scope = active_test_scope.load(); scope && scope->integer_export_bit_width)
          width = scope->integer_export_bit_width;
        spec.integer_export_fields.push_back({_names[i], width, cudf::is_signed(carrier)});
      }
    }
    for (std::size_t i = 0; i < _names.size(); ++i) {
      bool const requested = i < _request.columns.size() && !_request.columns[i].equals_any.empty();
      SIRIUS_LOG_DEBUG(
        "[vortex_pin] decode column: slot={} name='{}' equality_constants={} "
        "dictionary_eligible={} preserve={} reason={}",
        i,
        _names[i],
        requested ? _request.columns[i].equals_any.size() : 0,
        _sizes[i].preserve_dictionary,
        substitutes(i),
        !requested                                          ? "no equality request"
        : _storage[i].carrier.id() != cudf::type_id::STRING ? "not a string column"
        : !_sizes[i].preserve_dictionary
          ? "inspection declined: plain/mixed blocks or unsupported dictionary shape/code width"
          : "substitute BOOL8");
      if (substitutes(i)) spec.dictionary_export_fields.push_back(_names[i]);
    }
    std::vector<::vortex::cudf::Batch> batches;
    try {
      batches = ::vortex::cudf::scan_source_partition(
        *_source, spec, stream, mr, configured_transfer_options());
      if (!fused_outcome.row_filtered &&
          std::any_of(batches.begin(), batches.end(), [](auto const& b) {
            return !b.omitted_fields().empty();
          })) {
        // Sirius re-filters a merged split as a unit. Restore full projections when
        // its natural batches disagree, so a compacted batch never supplies missing values.
        auto const mask_only = fused_outcome.filter_only_columns;
        if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          ++scope->fused_filter_reissues;
        }
        batches.clear();
        spec.fused_filter->filter_only_fields.clear();
        fused_outcome = {};
        batches       = ::vortex::cudf::scan_source_partition(
          *_source, spec, stream, mr, configured_transfer_options());
        fused_outcome.filter_only_columns += mask_only;
      }
    } catch (std::exception const& error) {
      if (_resident->pool) _resident->pool->rethrow_error(error.what());
      throw;
    }
    SIRIUS_LOG_DEBUG(
      "[vortex_pin] fused batch: rows=[{},{}) row_filtered={} whole_filter={} "
      "batches={} compacted_batches={} selection_unprofitable={} predicates_enforced={} "
      "row_selection_disabled={} filter_only_columns={}",
      _begin,
      _end,
      fused_outcome.row_filtered,
      spec.fused_filter && spec.fused_filter->whole_filter,
      fused_outcome.batches,
      fused_outcome.compacted_batches,
      fused_outcome.selection_unprofitable,
      fused_outcome.predicates_enforced,
      _request.row_selection_disabled,
      fused_outcome.filter_only_columns);
    if (spec.fused_filter)
      if (auto* scope = active_test_scope.load()) {
        std::lock_guard lock(scope->mutex);
        ++scope->fused_filter_scans;
        scope->fused_membership_scans += !spec.fused_filter->membership.empty();
        scope->fused_max_membership_sources =
          std::max(scope->fused_max_membership_sources, spec.fused_filter->membership.size());
        scope->fused_compacted_scans += fused_outcome.compacted_batches != 0;
        scope->fused_whole_filter_scans += fused_outcome.row_filtered;
        scope->fused_filter_only_columns += fused_outcome.filter_only_columns;
        scope->fused_selection_declines += fused_outcome.selection_unprofitable;
      }
    std::vector<std::size_t> decoded_slots, omitted_slots;
    std::vector<std::string> omitted_names;
    if (!batches.empty()) omitted_names = batches.front().omitted_fields();
    if (!omitted_names.empty() && !fused_outcome.row_filtered)
      throw duckdb::IOException("Vortex omitted filter fields from a split that needs filtering");
    for (std::size_t i = 0; i < _names.size(); ++i) {
      bool const omitted =
        std::find(omitted_names.begin(), omitted_names.end(), _names[i]) != omitted_names.end();
      if (omitted && (i >= _request.columns.size() || !_request.columns[i].filter_only ||
                      !_request.columns[i].equals_any.empty()))
        throw duckdb::IOException("Vortex omitted an unrequested filter field");
      (omitted ? omitted_slots : decoded_slots).push_back(i);
    }
    if (omitted_slots.size() != omitted_names.size())
      throw duckdb::IOException("Vortex omitted an unknown filter field");
    for (auto const& batch : batches)
      if (static_cast<std::size_t>(batch.view().num_columns()) != decoded_slots.size() ||
          batch.omitted_fields() != omitted_names)
        throw duckdb::IOException("Vortex resident pin decoded an unexpected column shape");
    if (spec.filter)
      if (auto* scope = active_test_scope.load()) {
        std::lock_guard lock(scope->mutex);
        ++scope->encoded_filter_scans;
        scope->encoded_filter_input_rows += num_rows();
        for (auto const& batch : batches)
          scope->encoded_filter_output_rows += batch.view().num_rows();
      }
    outcome.compacted              = fused_outcome.compacted_batches != 0;
    outcome.row_filtered           = fused_outcome.row_filtered;
    outcome.omitted_filter_columns = omitted_slots;
    outcome.selection_unprofitable = fused_outcome.selection_unprofitable;
    outcome.predicates_enforced    = fused_outcome.predicates_enforced;
    if (spec.fused_filter && !spec.fused_filter->membership.empty() &&
        fused_outcome.compacted_batches)
      outcome.membership_skipped = false;
    if (batches.empty()) {
      if (!spec.filter && !spec.fused_filter)
        throw duckdb::IOException("Vortex resident pin produced no rows for a nonempty split");
      std::vector<std::unique_ptr<cudf::column>> columns;
      for (auto const& storage : _storage)
        columns.push_back(cudf::make_empty_column(storage.carrier));
      ++decoded_splits;
      return std::make_unique<decompression_pushdown_batch_representation>(
        std::make_unique<cudf::table>(std::move(columns)),
        *const_cast<cucascade::memory::memory_space*>(target),
        stream,
        std::move(outcome),
        true);
    }

    for (std::size_t i = 0; i < _request.columns.size(); ++i)
      if (!_request.columns[i].equals_any.empty()) {
        if (!omitted_slots.empty())
          throw duckdb::IOException("Vortex cannot omit fields alongside equality answers");
        if (i >= _names.size() || _storage[i].carrier.id() != cudf::type_id::STRING)
          throw duckdb::IOException("Vortex pin equality substitution slot/type mismatch");
        bool const answerable = std::all_of(batches.begin(), batches.end(), [&](auto const& batch) {
          auto type = batch.view().column(i).type().id();
          return type == cudf::type_id::DICTIONARY32 || type == cudf::type_id::BOOL8;
        });
        if (substitutes(i) && !answerable)
          throw duckdb::IOException(
            "Vortex pin preserved dictionary shape changed after inspection");
        if (answerable && substitutes(i))
          outcome.predicate_columns.push_back(i);
        else if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          ++scope->predicate_string_exports;
        }
      }
    std::vector<std::unique_ptr<cudf::table>> tables;
    std::vector<cudf::table_view> views;
    std::size_t retained = 0;
    for (auto& batch : batches) {
      auto const imported = batch.view();
      auto table = _resident->options.engine_memory ? std::move(batch).release_table(stream)
                                                    : batch.to_table(stream, mr);
      if (!_resident->options.engine_memory) {
        // to_table records a copy fence; retirement releases Vortex after that fence.
        batch.defer_release();
        if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          ++scope->copied_imports;
        }
      }
      retained = memory::saturating_add(retained, table->alloc_size());
      if (auto* scope = active_test_scope.load()) {
        std::vector<std::uintptr_t> pointers;
        for (cudf::size_type i = 0; i < imported.num_columns(); ++i) {
          // Capture the producer pointer before the scan's owned-table handoff.
          pointers.push_back(reinterpret_cast<std::uintptr_t>(imported.column(i).head<uint8_t>()));
        }
        std::lock_guard lock(scope->mutex);
        scope->imported_data_pointers.push_back(std::move(pointers));
      }
      auto columns = table->release();
      for (std::size_t i = 0; i < columns.size(); ++i) {
        auto const slot = decoded_slots[i];
        auto column     = columns[i]->view();
        if (std::find(outcome.predicate_columns.begin(), outcome.predicate_columns.end(), slot) !=
            outcome.predicate_columns.end()) {
          if (auto* scope = active_test_scope.load()) {
            std::lock_guard lock(scope->mutex);
            ++scope->dictionary_predicate_columns;
            ++scope->dictionary_predicates_by_name[_names[slot]];
          }
          if (column.type().id() != cudf::type_id::BOOL8)
            columns[i] = string_equals_any(column, _request.columns[slot].equals_any, stream, mr);
          retained = memory::saturating_add(retained, columns[i]->alloc_size());
          if (columns[i]->type().id() != cudf::type_id::BOOL8)
            throw duckdb::IOException("Vortex pin equality result must be BOOL8");
        } else if (column.type().id() == cudf::type_id::DICTIONARY32) {
          throw duckdb::IOException("Vortex exported an unrequested dictionary column");
        }
      }
      tables.push_back(std::make_unique<cudf::table>(std::move(columns)));
      views.push_back(tables.back()->view());
    }
    op::scan::check_vortex_concat_capacity(views);
    auto table =
      tables.size() == 1 ? std::move(tables.front()) : cudf::concatenate(views, stream, mr);
    if (tables.size() > 1) retained = memory::saturating_add(retained, table->alloc_size());
    auto view       = table->view();
    auto const rows = static_cast<uint64_t>(view.num_rows());
    if (rows > _end - _begin || (!spec.filter && !spec.fused_filter && rows != _end - _begin))
      throw duckdb::IOException("Vortex resident pin decoded an unexpected row count");
    auto columns      = table->release();
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < decoded_slots.size(); ++i) {
      auto const slot = decoded_slots[i];
      auto column     = columns[i]->view();
      bool const predicate =
        std::find(outcome.predicate_columns.begin(), outcome.predicate_columns.end(), slot) !=
        outcome.predicate_columns.end();
      if (!predicate && column.type() != _storage[slot].carrier) {
        // The file's exact bounds proved this conversion at pin time, including raw decimal
        // values and scale. Native restoration also handles Arrow's decimal128 import width.
        if (direct_integer(slot))
          throw duckdb::IOException("Vortex integer carrier export returned the wrong width");
        if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          ++scope->carrier_casts_by_name[_names[slot]];
        }
        columns[i] = cast_through_rep(column, _storage[slot].carrier, stream, mr);
        column     = columns[i]->view();
        retained   = memory::saturating_add(retained, columns[i]->alloc_size());
      }
      if (direct_integer(slot))
        if (auto* scope = active_test_scope.load()) {
          std::lock_guard lock(scope->mutex);
          ++scope->direct_integer_exports_by_name[_names[slot]];
        }
      if (column.type().id() == cudf::type_id::STRING && !active_test_scope.load()) {
        auto const characters = _sizes[slot].string_bytes;
        auto column_bytes     = memory::saturating_add(
          characters, memory::saturating_mul(column.size() + 1, sizeof(int32_t)));
        if (column.nullable())
          column_bytes = memory::saturating_add(column_bytes,
                                                cudf::bitmask_allocation_size_bytes(column.size()));
        bytes = memory::saturating_add(bytes, column_bytes);
      } else {
        bytes = memory::saturating_add(bytes, decoded_column_bytes(column, stream));
      }
    }
    if (auto* scope = active_test_scope.load()) {
      std::lock_guard lock(scope->mutex);
      scope->decode_bytes.emplace_back(get_uncompressed_data_size_in_bytes(), bytes);
      scope->decode_working_bytes.emplace_back(decode_working_set_bytes(), retained);
      std::vector<std::uintptr_t> pointers;
      for (auto const& column : columns)
        pointers.push_back(reinterpret_cast<std::uintptr_t>(column->view().head<uint8_t>()));
      scope->decoded_data_pointers.push_back(std::move(pointers));
    }
    ++decoded_splits;
    return std::make_unique<decompression_pushdown_batch_representation>(
      std::make_unique<cudf::table>(std::move(columns)),
      *const_cast<cucascade::memory::memory_space*>(target),
      stream,
      std::move(outcome),
      true);
  }

 private:
  bool direct_integer(std::size_t i) const
  {
    return _resident->options.engine_types && _storage[i].carrier != _storage[i].native &&
           cudf::is_integral(_storage[i].carrier) && _sizes[i].integer_decode_supported;
  }
  bool substitutes(std::size_t i) const
  {
    return (!_resident->options.fused_filter || _resident->options.fused_strings) &&
           _resident->options.engine_types && i < _request.columns.size() &&
           !_request.columns[i].equals_any.empty() &&
           _storage[i].carrier.id() == cudf::type_id::STRING && _sizes[i].preserve_dictionary;
  }
  std::shared_ptr<resident_set> _resident;
  std::shared_ptr<::vortex::DataSource> _source;
  uint64_t _begin, _end;
  std::vector<std::string> _names;
  std::vector<pinned_column_storage_meta> _storage;
  std::vector<column_decode_size> _sizes;
  pushdown_request _request;
};

void read_exact(int fd,
                void* destination,
                uint64_t offset,
                std::size_t length,
                completed_read_observer* observer = nullptr)
{
  if (offset > uint64_t(std::numeric_limits<off_t>::max()) ||
      length > uint64_t(std::numeric_limits<off_t>::max()) - offset)
    throw duckdb::InvalidInputException("Vortex pin byte range exceeds pread capacity");
  auto* out        = static_cast<std::byte*>(destination);
  std::size_t done = 0;
  while (done < length) {
    auto n = ::pread(fd,
                     out + done,
                     std::min(length - done, std::size_t{1} << 30),
                     static_cast<off_t>(offset + done));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::system_error(errno, std::generic_category(), "Vortex pin pread");
    if (!n) throw duckdb::IOException("Vortex pin short read at offset %llu", offset + done);
    if (observer) observer->completed({offset + done, static_cast<std::size_t>(n)});
    done += static_cast<std::size_t>(n);
  }
}

std::vector<::vortex::SegmentHintRange> merge_pin_ranges(
  std::vector<::vortex::SegmentHintRange> hints, std::uint64_t file_size)
{
  std::sort(
    hints.begin(), hints.end(), [](auto const& a, auto const& b) { return a.offset < b.offset; });
  std::vector<::vortex::SegmentHintRange> merged;
  for (auto range : hints) {
    if (!range.length) continue;
    if (!range.alignment_bytes || (range.alignment_bytes & (range.alignment_bytes - 1)) ||
        range.offset > file_size || range.length > file_size - range.offset)
      throw duckdb::InvalidInputException("Vortex pin invalid segment range");
    if (!merged.empty() && merged.back().offset + merged.back().length == range.offset &&
        range.offset % range.alignment_bytes == 0 &&
        merged.back().offset % range.alignment_bytes == 0) {
      merged.back().length += range.length;
      merged.back().alignment_bytes =
        std::max(merged.back().alignment_bytes, range.alignment_bytes);
    } else {
      if (!merged.empty() && merged.back().offset + merged.back().length > range.offset)
        throw duckdb::NotImplementedException("Vortex pin overlapping encoded segment hints");
      merged.push_back(range);
    }
  }
  return merged;
}

using pin_interval = std::pair<std::uint64_t, std::uint64_t>;

// Canonical byte coverage is independent of allocation alignment and grouping.
// Reject overlaps before joining touching intervals; otherwise duplicates vanish.
std::vector<pin_interval> pin_byte_coverage(std::vector<pin_interval> intervals)
{
  std::sort(intervals.begin(), intervals.end());
  std::vector<pin_interval> result;
  for (auto const& [offset, length] : intervals) {
    if (!length) continue;
    if (length > std::numeric_limits<std::uint64_t>::max() - offset)
      throw duckdb::IOException("Vortex pin byte coverage overflow");
    if (!result.empty()) {
      auto& previous = result.back();
      auto const end = previous.first + previous.second;
      if (offset < end) throw duckdb::IOException("Vortex pin overlapping byte coverage");
      if (offset == end) {
        previous.second += length;
        continue;
      }
    }
    result.emplace_back(offset, length);
  }
  return result;
}

void validate_pin_byte_coverage(std::vector<pin_interval> expected,
                                std::vector<pin_interval> completed)
{
  if (pin_byte_coverage(std::move(expected)) != pin_byte_coverage(std::move(completed)))
    throw duckdb::IOException("Vortex pin split upload coverage mismatch");
}

template <typename Copy>
void visit_pin_upload(std::span<::vortex::cudf::ResidentRange const> destinations,
                      ::vortex::SegmentHintRange const& input,
                      Copy&& copy)
{
  auto offset = input.offset;
  auto left   = input.length;
  while (left) {
    auto dst = std::upper_bound(
      destinations.begin(), destinations.end(), offset, [](auto off, auto const& r) {
        return off < r.offset;
      });
    if (dst == destinations.begin())
      throw duckdb::IOException("Vortex pin split outside resident ranges");
    --dst;
    auto const delta = offset - dst->offset;
    if (delta >= dst->length) throw duckdb::IOException("Vortex pin split outside resident ranges");
    auto const bytes = std::min(left, dst->length - delta);
    auto* output     = static_cast<std::uint8_t*>(const_cast<void*>(dst->ptr)) + delta;
    copy(output, offset, bytes);
    offset += bytes;
    left -= bytes;
  }
}

struct staging_read_observation : completed_read_observer {
  std::mutex mutex;
  std::uint64_t bytes = 0;
  std::vector<pin_interval> intervals;
  bool failed = false;

  void completed(io::range range) noexcept override
  {
    std::lock_guard lock(mutex);
    bytes += range.size;
    try {
      intervals.emplace_back(range.offset, range.size);
    } catch (...) {
      failed = true;
    }
  }
};

std::atomic<std::uint64_t> split_staging_allocation_bytes{0};
std::atomic<std::uint64_t> quarantined_split_borrows{0};

// A split keeps its storage through pending reads, uploads, and borrowed buffers.
struct split_host_source : ::vortex::HostReadSource,
                           std::enable_shared_from_this<split_host_source> {
  struct buffer {
    std::uint64_t offset;
    std::size_t length;
    std::uint8_t* data;
  };
  std::shared_ptr<retained_host_source> file;
  // cuCascade uniquely owns its spaces, pools and upstream slabs inside the manager.
  // Retain that owner through block/reservation release, including after context teardown.
  std::shared_ptr<memory::sirius_memory_reservation_manager> memory_owner;
  // Release the blocks/region before their HOST reservation and owning manager.
  std::unique_ptr<cucascade::memory::reservation> reservation;
  cucascade::memory::fixed_multiple_blocks_allocation storage;
  std::shared_ptr<pin_staging_region const> arena_region;
  std::size_t capacity = 0;
  std::vector<buffer> buffers;
  std::vector<io::slice> slices;
  std::shared_ptr<io::ioctx> context;
  std::optional<cucascade::exec::semi_future<std::size_t>> reads;
  std::shared_ptr<staging_read_observation> observation;
  bool reactor = false;
  std::mutex mutex;
  bool detached       = false;
  std::size_t borrows = 0;
  bool quarantined    = false;
  // Borrow tokens keep this split's storage, HOST reservation and manager alive.
  struct borrow_token {
    explicit borrow_token(std::shared_ptr<split_host_source> source) : source(std::move(source)) {}
    std::shared_ptr<split_host_source> source;
    bool admitted = false;
    static void release(borrow_token* token) noexcept
    {
      try {
        if (token->admitted) {
          auto& source = *token->source;
          std::lock_guard lock(source.mutex);
          if (--source.borrows == 0 && source.quarantined) {
            source.release_storage();
            source.quarantined = false;
            quarantined_split_borrows.fetch_sub(1, std::memory_order_relaxed);
          }
        }
        delete token;
      } catch (...) {
        // A deleter cannot report release failure to the FFI. Keep the token and its pool alive.
        try {
          SIRIUS_LOG_ERROR(
            "[vortex_pin] borrowed-token release failed; retaining its HOST storage");
        } catch (...) {
        }
      }
    }
  };
  std::atomic<std::uint64_t> borrowed_bytes{0};
  std::atomic<std::uint64_t> large_borrowed_bytes{0};
  std::atomic<std::uint64_t> copied_bytes{0};
  std::atomic<std::uint64_t> copy_declined_bytes{0};
  std::atomic<std::uint64_t> served_bytes{0};
  std::atomic<std::uint64_t> fallback_bytes{0};
  std::atomic<std::uint64_t> spanning_reads{0};

  ~split_host_source() override
  {
    // Prefetch can still be reading when inspection/upload of its predecessor
    // fails. A future's destructor alone does not drain caller-owned destinations.
    try {
      drain_reads();
    } catch (...) {
    }
    release_storage();
  }

  std::size_t drain_reads()
  {
    if (!reads) return 0;
    auto future = std::move(*reads);
    reads.reset();
    return std::move(future).get();
  }

  void release_storage()
  {
    // A canceled read may outlive the context. Release the reactor before its HOST pool.
    context.reset();
    slices.clear();
    buffers.clear();
    storage.reset();
    arena_region.reset();
    split_staging_allocation_bytes.fetch_sub(capacity, std::memory_order_relaxed);
    capacity = 0;
    reservation.reset();
    memory_owner.reset();
  }

  void detach()
  {
    std::lock_guard lock(mutex);
    detached = true;
    if (borrows) {
      // Waiting here can deadlock on a canceled caller-driven scan. Refuse the pin,
      // quarantine via token keepalives, and release storage only after the last borrow.
      if (!quarantined) {
        quarantined = true;
        quarantined_split_borrows.fetch_add(1, std::memory_order_relaxed);
      }
      SIRIUS_LOG_ERROR(
        "[vortex_pin] split detach has {} outstanding borrows; quarantining {} HOST bytes",
        borrows,
        capacity);
      throw duckdb::IOException("Vortex pin split has outstanding borrowed buffers at detach");
    }
    release_storage();
  }

  uint64_t size() const override { return file->size(); }
  ::vortex::HostReadLimits limits() const override { return file->limits(); }

  // A physical extent is one arena buffer or several pool blocks. Return false
  // on any hole; callers that fall back overwrite the entire destination.
  template <typename Visit>
  bool visit(std::uint64_t offset, std::size_t length, Visit&& copy) const
  {
    if (!length) return true;
    auto it = std::upper_bound(buffers.begin(), buffers.end(), offset, [](auto off, auto const& b) {
      return off < b.offset;
    });
    if (it == buffers.begin()) return false;
    --it;
    while (length) {
      if (it == buffers.end() || offset < it->offset || offset - it->offset >= it->length)
        return false;
      auto const delta = offset - it->offset;
      auto const bytes = std::min<std::size_t>(length, it->length - delta);
      copy(it->data + delta, offset, bytes);
      offset += bytes;
      length -= bytes;
      ++it;
    }
    return true;
  }

  std::optional<::vortex::HostBorrowedRange> try_borrow(std::uint64_t offset,
                                                        std::size_t length,
                                                        std::size_t alignment) override
  {
    std::lock_guard lock(mutex);
    if (detached) throw std::runtime_error("Vortex pin split staging has been detached");
    file->validate();
    if (offset > size() || length > size() - offset || !alignment ||
        !std::has_single_bit(alignment))
      throw std::invalid_argument("Vortex pin borrowed read outside source or invalid alignment");
    auto it = std::upper_bound(buffers.begin(), buffers.end(), offset, [](auto off, auto const& b) {
      return off < b.offset;
    });
    if (it != buffers.begin()) {
      --it;
      auto const delta = offset - it->offset;
      if (delta <= it->length && length <= it->length - delta &&
          reinterpret_cast<std::uintptr_t>(it->data + delta) % alignment == 0) {
        auto token = std::shared_ptr<borrow_token>(new borrow_token(shared_from_this()),
                                                   borrow_token::release);
        ++borrows;
        // Control-block allocation failure invokes the deleter before admission,
        // while this thread already holds mutex; that path must not lock again.
        token->admitted = true;
        borrowed_bytes.fetch_add(length, std::memory_order_relaxed);
        if (length > (1UL << 20)) large_borrowed_bytes.fetch_add(length, std::memory_order_relaxed);
        served_bytes.fetch_add(length, std::memory_order_relaxed);
        return ::vortex::HostBorrowedRange{it->data + delta, std::move(token)};
      }
    }
    copy_declined_bytes.fetch_add(length, std::memory_order_relaxed);
    return std::nullopt;
  }

  void read_ranges(std::span<::vortex::HostReadRange> ranges) override
  {
    std::lock_guard lock(mutex);
    if (detached) throw std::runtime_error("Vortex pin split staging has been detached");
    file->validate();
    auto const bound = limits();
    if (ranges.size() > bound.max_batch_ranges)
      throw std::invalid_argument("Vortex pin staged read batch exceeds bound");
    for (auto& range : ranges) {
      range.bytes_read = 0;
      if (range.length > bound.max_read_bytes || range.offset > size() ||
          range.length > size() - range.offset || (range.length && !range.destination))
        throw std::invalid_argument("Vortex pin staged read outside source or byte bound");
    }
    for (auto& range : ranges) {
      std::size_t pieces = 0;
      if (visit(range.offset, range.length, [&](auto* data, auto offset, auto bytes) {
            std::memcpy(range.destination + (offset - range.offset), data, bytes);
            ++pieces;
          })) {
        served_bytes.fetch_add(range.length, std::memory_order_relaxed);
        copied_bytes.fetch_add(range.length, std::memory_order_relaxed);
        if (pieces > 1) spanning_reads.fetch_add(1, std::memory_order_relaxed);
        range.bytes_read = range.length;
      } else {
        file->read_ranges(std::span{&range, 1});
        fallback_bytes.fetch_add(range.bytes_read, std::memory_order_relaxed);
      }
    }
    file->validate();
  }

  void submit_reads()
  {
    if (reactor) {
      std::vector<io::prepared_io_slice> prepared;
      prepared.reserve(slices.size());
      for (auto const& slice : slices) {
        prepared.emplace_back(slice.rng, io::host_buffer{slice.dst});
        prepared.back().on_complete = std::make_shared<io::prepared_io_completion>(
          [observer = observation, range = slice.rng](auto, bool success) noexcept {
            if (success) { observer->completed(range); }
          });
      }
      // The grouped future drains all destinations even on errors. Never retry
      // a partial group: that would hide a second disk read in the diagnostics.
      reads.emplace(context->host_device_readv_async_io(*file->object(), std::move(prepared)));
      if (auto* scope = active_test_scope.load()) scope->pin_host_read_slices += slices.size();
    } else {
      for (auto const& slice : slices)
        read_exact(
          file->object()->fd(), slice.dst, slice.offset(), slice.size(), observation.get());
    }
  }
};

std::shared_ptr<split_host_source> stage_pin_split(
  duckdb::SiriusContext& sirius_context,
  std::shared_ptr<retained_host_source> file,
  cucascade::memory::memory_space& host,
  std::span<::vortex::SegmentHintRange const> logical,
  bool prefetch = false)
{
  auto const arena_limit = std::size_t{512} << 20;
  auto stage             = std::make_shared<split_host_source>();
  stage->file            = std::move(file);
  stage->memory_owner    = sirius_context.retain_memory_manager();
  auto* resource         = host.get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const block       = resource->get_block_size();
  if (!block || block % io::IO_BLOCK_SIZE)
    throw duckdb::IOException("Vortex pin HOST staging block is not page aligned");
  std::vector<io::byte_range> inputs;
  for (auto const& range : logical) {
    if (range.offset > uint64_t(std::numeric_limits<int64_t>::max()) ||
        range.length > uint64_t(std::numeric_limits<int64_t>::max()) - range.offset ||
        range.offset + range.length >
          uint64_t(std::numeric_limits<int64_t>::max()) - io::IO_BLOCK_SIZE)
      throw duckdb::InvalidInputException("Vortex pin staged range exceeds address space");
    inputs.emplace_back(static_cast<int64_t>(range.offset), static_cast<int64_t>(range.length));
  }
  auto physical = io::uring::uring_reactor::align_and_coalesce(inputs);
  if (!inputs.empty() && physical.empty())
    throw duckdb::IOException("Vortex pin could not align split staging ranges");
  std::size_t capacity = 0;
  for (auto const& range : physical) {
    auto const bytes = static_cast<std::size_t>(range.size());
    if (bytes > std::numeric_limits<std::size_t>::max() - (block - 1))
      throw duckdb::InvalidInputException("Vortex pin staging allocation size overflow");
    capacity = memory::saturating_add(capacity, ((bytes + block - 1) / block) * block);
  }
  if (capacity == std::numeric_limits<std::size_t>::max())
    throw duckdb::InvalidInputException("Vortex pin staging allocation size overflow");
  // Check capacity in whole pool blocks before attempting a speculative reservation.
  auto const used     = resource->get_total_allocated_bytes();
  auto const headroom = host.get_max_memory() - std::min(used, host.get_max_memory());
  if (prefetch && capacity > headroom) { return nullptr; }
  auto* scope = active_test_scope.load();
  if (scope && scope->before_staging_reserve) scope->before_staging_reserve(host, capacity);
  stage->reservation = capacity ? host.make_reservation_or_null(capacity) : nullptr;
  if (capacity && !stage->reservation) {
    if (prefetch) return nullptr;
    throw duckdb::InvalidInputException("Vortex pin HOST staging reservation failed for %llu bytes",
                                        capacity);
  }
  if (capacity) {
    stage->arena_region = sirius_context.vortex_pin_staging().acquire(
      capacity, arena_limit, headroom, !(scope && scope->fail_staging_arena_growth));
    if (stage->arena_region && stage->arena_region->capacity > capacity &&
        !stage->reservation->grow_by(stage->arena_region->capacity - capacity))
      stage->arena_region.reset();
    if (stage->arena_region) {
      // Reusing a larger region retains its padding too; charge its full capacity.
      capacity        = stage->arena_region->capacity;
      stage->capacity = capacity;
      if (scope) ++scope->pin_staging_arena_splits;
    } else {
      stage->storage  = resource->allocate_multiple_blocks(capacity, stage->reservation.get());
      stage->capacity = stage->storage->size_bytes();
      if (scope) ++scope->pin_staging_pooled_splits;
    }
    split_staging_allocation_bytes.fetch_add(stage->capacity, std::memory_order_relaxed);
  }
  if (scope) scope->pin_staging_capacities.push_back(capacity);
  std::size_t index        = 0;
  std::size_t arena_offset = 0;
  for (auto const& range : physical) {
    auto offset = static_cast<std::size_t>(range.offset());
    auto left   = std::min(static_cast<std::size_t>(range.size()), stage->file->size() - offset);
    while (left) {
      auto* data = stage->arena_region
                     ? static_cast<std::uint8_t*>(stage->arena_region->data) + arena_offset
                     : reinterpret_cast<std::uint8_t*>(stage->storage->get_blocks()[index++]);
      // The reactor selects buffered I/O when a HOST address is unsuitable for O_DIRECT.
      auto const length = stage->arena_region ? left : std::min(block, left);
      stage->buffers.push_back({offset, length, data});
      // Deep reads never use bounce storage. Keep each contiguous disk operation
      // at most 4 MiB even if the configured HOST pool uses larger blocks.
      for (std::size_t done = 0; done < length;) {
        auto const bytes = std::min<std::size_t>(4UL << 20, length - done);
        stage->slices.emplace_back(offset + done, bytes, data + done);
        done += bytes;
      }
      offset += length;
      left -= length;
    }
    arena_offset += ((static_cast<std::size_t>(range.size()) + block - 1) / block) * block;
  }
  if (scope && scope->observe_staging_storage) scope->observe_staging_storage(host, capacity);
  stage->context =
    sirius_context.get_scan_manager().io_context_for(stage->file->object()->object_path());
  stage->reactor = stage->context && stage->context->type() == io::io_context_type::uring &&
                   !(scope && scope->force_buffered_staging);
  stage->observation = std::make_shared<staging_read_observation>();
  stage->file->validate();
  if (!stage->reactor)
    SIRIUS_LOG_INFO("[vortex_pin] uring unavailable for '{}'; staging with pread",
                    stage->file->object()->object_path());
  stage->submit_reads();
  return stage;
}

void finish_pin_split(split_host_source& stage, std::uint64_t& read_bytes)
{
  std::size_t expected = 0;
  for (auto const& slice : stage.slices)
    expected += slice.size();
  if (stage.reactor && stage.drain_reads() != expected)
    throw duckdb::IOException("Vortex pin staged uring short read");
  auto* scope = active_test_scope.load();
  if (scope && scope->duplicate_staging_read) {
    stage.submit_reads();
    if (stage.reactor && stage.drain_reads() != expected)
      throw duckdb::IOException("Vortex pin staged uring short read");
  }
  stage.file->validate();
  auto& observation = *stage.observation;
  std::lock_guard lock(observation.mutex);
  read_bytes += observation.bytes;
  if (scope) {
    scope->pin_staging_expected_bytes += expected;
    scope->pin_staging_completed_bytes += observation.bytes;
    scope->pin_staging_reads.push_back(observation.intervals);
  }
  if (observation.failed) throw duckdb::IOException("Vortex pin staging observation failed");
  std::vector<pin_interval> planned;
  for (auto const& slice : stage.slices)
    planned.emplace_back(slice.offset(), slice.size());
  try {
    validate_pin_byte_coverage(std::move(planned), observation.intervals);
  } catch (std::exception const& error) {
    throw duckdb::IOException("Vortex pin staging I/O coverage mismatch: %s", error.what());
  }
}

}  // namespace

std::uint64_t resident_pin_decode_count() { return decoded_splits.load(); }

std::size_t padded_validity_bytes(std::uint64_t rows) noexcept
{
  // cuDF pads masks to 64 bytes. Divide before rounding up so even UINT64_MAX
  // rows fit without overflowing or narrowing through cudf::size_type.
  constexpr std::uint64_t padding = 64;
  constexpr auto bits             = padding * 8;
  return memory::saturating_mul(rows / bits + (rows % bits != 0), padding);
}

bool current_vortex_pin_decoded(duckdb::ClientContext& context,
                                duckdb::SiriusContext& sirius_context,
                                duckdb::PinTableArgs const& args)
{
  if (auto* scope = active_test_scope.load(); scope) {
    if (scope->decoded_pin) return *scope->decoded_pin;
    if (scope->decoded_pin_tables) return scope->decoded_pin_tables->matches(args.path);
  }
  if (args.compression.has_value()) { return !*args.compression; }
  auto const& compression = duckdb::session_compression_config(context);
  if (!compression.enable_pin_table_compression) { return true; }
  if (args.tier == "gpu" && compression.min_table_device_fraction > 0) {
    std::size_t gpu_capacity = 0;
    for (auto const* space : sirius_context.get_memory_manager().get_memory_spaces_for_tier(
           cucascade::memory::Tier::GPU)) {
      gpu_capacity = memory::saturating_add(gpu_capacity, space->get_max_memory());
    }
    if (gpu_capacity > 0) {
      auto const raw_threshold =
        compression.min_table_device_fraction * static_cast<double>(gpu_capacity);
      auto constexpr max_bytes        = std::numeric_limits<std::size_t>::max();
      std::size_t const min_pin_bytes = raw_threshold >= static_cast<double>(max_bytes)
                                          ? max_bytes
                                          : static_cast<std::size_t>(raw_threshold);
      if (min_pin_bytes > 0) {
        auto bind = bind_pin_source(context, args.path);
        if (!bind->row_count) { return false; }
        auto const column_ids    = pin_column_ids(*bind, args);
        auto const schema_fields = bind->dtype.fields();
        std::vector<::vortex::StructField> selected_fields;
        selected_fields.reserve(column_ids.size());
        for (auto const& id : column_ids) {
          selected_fields.push_back(schema_fields.at(id.GetPrimaryIndex()));
        }
        if (!::vortex::cudf::supported(
              *bind->session, ::vortex::dtype::struct_(selected_fields, bind->dtype.nullable()))) {
          return false;
        }
        auto const scan_types     = op::scan::vortex_gpu_scan_types(*bind, column_ids);
        auto const narrow         = duckdb::compressed_materialization_enabled(context);
        std::size_t const rows    = static_cast<std::size_t>(bind->row_count);
        std::size_t pin_est_bytes = 0;
        for (auto const& id : column_ids) {
          auto const primary = id.GetPrimaryIndex();
          auto const& field  = schema_fields.at(primary);
          auto const native  = sirius::require_cudf_type(scan_types.at(primary));
          auto carrier       = native;
          if (narrow && is_narrowable_numeric_type(scan_types.at(primary))) {
            if (auto range = footer_bounds(*bind, primary); range) {
              carrier =
                choose_narrow_physical_type(scan_types.at(primary), *range).value_or(native);
            }
          }
          std::size_t col_bytes = 0;
          if (cudf::is_fixed_width(carrier)) {
            col_bytes = memory::saturating_mul(rows, cudf::size_of(carrier));
          } else if (bind->statistics) {
            if (auto stat = bind->statistics->get(primary, VX_FILE_STAT_UNCOMPRESSED_SIZE);
                stat && !stat->is_null()) {
              col_bytes = static_cast<std::size_t>(stat->get<std::uint64_t>());
            }
          }
          if (col_bytes == 0 && !cudf::is_fixed_width(carrier)) {
            auto const offsets =
              memory::saturating_mul(memory::saturating_add(rows, 1), sizeof(std::int32_t));
            auto const payload = memory::saturating_mul(
              selected_segment_bytes(*bind, field.name, 0, bind->row_count), 2);
            col_bytes = memory::saturating_add(offsets, payload);
          }
          if (field.dtype.nullable()) {
            bool zero_nulls = false;
            if (bind->statistics) {
              if (auto nulls = bind->statistics->get(primary, VX_FILE_STAT_NULL_COUNT);
                  nulls && !nulls->is_null() && nulls->get<std::uint64_t>() == 0) {
                zero_nulls = true;
              }
            }
            if (!zero_nulls) {
              col_bytes = memory::saturating_add(col_bytes, padded_validity_bytes(rows));
            }
          }
          pin_est_bytes = memory::saturating_add(pin_est_bytes, col_bytes);
        }
        bool const below = static_cast<double>(pin_est_bytes) < static_cast<double>(min_pin_bytes);
        SIRIUS_LOG_INFO(
          "[pin_table] '{}': about {} bytes uncompressed, {} the {} bytes automatic "
          "compression needs{}",
          args.name,
          pin_est_bytes,
          below ? "below" : "at least",
          min_pin_bytes,
          below ? "; pinning uncompressed" : "");
        return below;
      }
    }
  }
  return false;
}

pin_integration_options current_pin_integration_options(cucascade::memory::Tier pin_tier)
{
  auto options = default_pin_integration_options();
  if (auto* scope = active_test_scope.load(); scope && scope->integration_options)
    options = *scope->integration_options;
  if (pin_tier == cucascade::memory::Tier::HOST && !options.fused_filter_host)
    options.fused_filter = false;
  if (options.fused_filter) options.encoded_filters = false;
  return options;
}

namespace testing {
std::uint64_t quarantined_borrowed_splits()
{
  return quarantined_split_borrows.load(std::memory_order_relaxed);
}

std::uint64_t live_split_staging_bytes()
{
  return split_staging_allocation_bytes.load(std::memory_order_relaxed);
}

void validate_pin_coverage(std::vector<pin_interval> expected, std::vector<pin_interval> completed)
{
  validate_pin_byte_coverage(std::move(expected), std::move(completed));
}

bool mixed_alignment_pin_upload()
{
  std::vector<::vortex::SegmentHintRange> hints{{72, 184, 8}, {256, 256, 8}, {512, 256, 64}};
  auto const merged = merge_pin_ranges(hints, 768);
  if (merged.size() != 2 || merged[0].length != 440 || merged[1].offset != 512) return false;
  std::vector<std::vector<std::uint8_t>> storage;
  storage.reserve(merged.size());
  std::vector<::vortex::cudf::ResidentRange> destinations;
  std::vector<pin_interval> expected, uploaded;
  for (auto const& range : merged) {
    storage.emplace_back(range.length, 0);
    destinations.push_back({range.offset, range.length, storage.back().data(), 1, 0});
    expected.emplace_back(range.offset, range.length);
  }
  std::vector<std::uint8_t> input(768);
  for (std::size_t i = 0; i < input.size(); ++i)
    input[i] = (i * 13 + 7) % 251;
  std::size_t pieces = 0;
  for (auto split : {std::vector<::vortex::SegmentHintRange>{hints[0]},
                     std::vector<::vortex::SegmentHintRange>{hints[1], hints[2]}}) {
    for (auto const& range : merge_pin_ranges(std::move(split), 768)) {
      visit_pin_upload(destinations, range, [&](auto* output, auto offset, auto bytes) {
        std::memcpy(output, input.data() + offset, bytes);
        ++pieces;
      });
      uploaded.emplace_back(range.offset, range.length);
    }
  }
  validate_pin_byte_coverage(std::move(expected), std::move(uploaded));
  if (pieces != 3) return false;  // The second split crosses the global allocation boundary.
  for (std::size_t i = 0; i < merged.size(); ++i)
    if (!std::equal(storage[i].begin(), storage[i].end(), input.begin() + merged[i].offset))
      return false;
  return true;
}

std::vector<std::string> pool_callback_failure_messages()
{
  auto context = std::make_shared<host_pool_context>();
  std::barrier recorded{2};
  std::vector<std::string> messages(2);
  auto invoke = [&](std::size_t slot, std::size_t bytes) {
    std::uint64_t pointer = 0, failure = 0;
    auto* charge = allocate_from_host_pool(&context, bytes, nullptr, &pointer, &failure);
    recorded.arrive_and_wait();
    if (charge) return;
    if (!failure) {
      messages[slot] = "failure-token registration failed";
      return;
    }
    absl::Cleanup release = [&] { release_host_pool_failure(&context, failure); };
    try {
      context->rethrow_error("[vortex_pool_failure=" + std::to_string(failure) + "]");
    } catch (std::exception const& error) {
      messages[slot] = error.what();
    }
  };
  std::thread first(invoke, 0, 17), second(invoke, 1, 29);
  first.join();
  second.join();
  return messages;
}

bool pool_callback_discarded_failures()
{
  auto context = std::make_shared<host_pool_context>();
  auto fail    = [&](std::size_t bytes) {
    std::uint64_t pointer = 0, failure = 0;
    if (allocate_from_host_pool(&context, bytes, nullptr, &pointer, &failure) || !failure)
      throw std::logic_error("expected injected pool allocation failure");
    return failure;
  };
  auto const retained   = fail(17);
  absl::Cleanup release = [&] { release_host_pool_failure(&context, retained); };
  for (std::size_t i = 0; i < 64; ++i) {
    release_host_pool_failure(&context, fail(29));
    std::lock_guard lock(context->mutex);
    if (context->failures.size() != 1 || !context->failures.contains(retained)) return false;
  }
  try {
    context->rethrow_error("[vortex_pool_failure=" + std::to_string(retained) + "]");
  } catch (std::runtime_error const& error) {
    std::lock_guard lock(context->mutex);
    return std::string_view(error.what()) == "callback failure 17" && context->failures.empty();
  }
  return false;
}

bool pool_callback_roundtrip(cucascade::memory::memory_space& space,
                             std::size_t bytes,
                             void* stream)
{
  auto context         = std::make_shared<host_pool_context>();
  context->space       = &space;
  context->pool        = scan_pool(space);
  auto* resource       = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto const reserved  = space.get_total_reserved_memory();
  auto const allocated = resource->get_total_allocated_bytes();
  auto const active    = space.get_active_reservation_count();
  auto unchanged       = [&] {
    return space.get_total_reserved_memory() == reserved &&
           resource->get_total_allocated_bytes() == allocated &&
           space.get_active_reservation_count() == active;
  };
  auto keepalive        = std::make_unique<std::shared_ptr<host_pool_context>>(context);
  std::uint64_t pointer = 0, failure = 0;
  auto* allocation = allocate_from_host_pool(&context, bytes, stream, &pointer, &failure);
  if (!allocation) {
    absl::Cleanup release = [&] { release_host_pool_failure(&context, failure); };
    context->rethrow_error("[vortex_pool_failure=" + std::to_string(failure) + "]");
    throw std::logic_error("Vortex pool callback failed without a failure token");
  }
  bool const live_unchanged = unchanged();
  auto status = cudaFreeAsync(reinterpret_cast<void*>(pointer), static_cast<cudaStream_t>(stream));
  // Match the Rust failed-free quarantine: never release the owner after an unsuccessful free.
  if (status != cudaSuccess) {
    (void)keepalive.release();
    throw std::runtime_error(cudaGetErrorString(status));
  }
  release_host_pool_allocation(allocation);
  return live_unchanged && unchanged();
}

pin_scope::pin_scope()
{
  pin_scope* expected = nullptr;
  if (!active_test_scope.compare_exchange_strong(expected, this))
    throw std::logic_error("Vortex pin test scopes cannot overlap");
}
pin_scope::~pin_scope() { active_test_scope.store(nullptr); }
void observe_assignment(std::uint64_t operator_id, bool pinned)
{
  if (auto* scope = active_test_scope.load()) {
    std::lock_guard lock(scope->mutex);
    scope->assignments.emplace_back(operator_id, pinned);
  }
}
void observe_scan_filter(bool row_filtered, bool evaluated, bool predicate_substitution)
{
  if (auto* scope = active_test_scope.load()) {
    std::lock_guard lock(scope->mutex);
    scope->scan_decode_row_filtered_batches += row_filtered;
    scope->scan_refiltered_batches += evaluated;
    scope->scan_predicate_substitution_batches += evaluated && predicate_substitution;
  }
}
void observe_decoded_pin_subsplit(std::uint64_t begin, std::uint64_t end)
{
  if (auto* scope = active_test_scope.load()) {
    std::lock_guard lock(scope->mutex);
    scope->decoded_pin_subsplits.emplace_back(begin, end);
  }
}
void before_count_carrier_allocation()
{
  if (auto* scope = active_test_scope.load()) {
    std::lock_guard lock(scope->mutex);
    ++scope->count_carrier_attempts;
    if (std::exchange(scope->fail_count_carrier_allocation, false))
      throw rmm::out_of_memory("injected Vortex COUNT(*) carrier allocation failure");
  }
}
void before_file_scan()
{
  if (auto* scope = active_test_scope.load()) {
    std::lock_guard lock(scope->mutex);
    ++scope->file_scan_attempts;
    if (scope->reject_file_scans)
      throw duckdb::IOException("Vortex pin test rejected ordinary data-plane file scan");
  }
}
std::uint64_t live_host_allocations() { return host_allocation_count.load(); }
std::uint64_t quarantined_resident_sets() { return quarantine_count.load(); }
}  // namespace testing

void register_encoded_pin_converter(cucascade::representation_converter_registry& registry)
{
  registry.register_converter<vortex_encoded_representation, cucascade::gpu_table_representation>(
    [](cucascade::idata_representation const& source,
       cucascade::memory::memory_space const* target,
       ::cuda::stream_ref stream,
       cucascade::memory::reservation*) {
      return source.cast<vortex_encoded_representation>().decode(target, stream);
    });
}

duckdb::vector<duckdb::ColumnIndex> pin_column_ids(bind_data const& bind,
                                                   duckdb::PinTableArgs const& args)
{
  duckdb::vector<duckdb::ColumnIndex> ids;
  if (!args.cols) {
    for (duckdb::idx_t i = 0; i < bind.names.size(); ++i)
      ids.emplace_back(i);
  } else {
    std::set<duckdb::idx_t> seen;
    for (auto const& name : *args.cols) {
      auto found       = std::find(bind.names.begin(), bind.names.end(), name);
      auto const index = static_cast<duckdb::idx_t>(found - bind.names.begin());
      if (found == bind.names.end() || !seen.insert(index).second)
        throw duckdb::InvalidInputException("Vortex pin unknown or duplicate column '%s'", name);
      ids.emplace_back(index);
    }
  }
  if (ids.empty()) throw duckdb::InvalidInputException("Vortex pin requires at least one column");
  return ids;
}

void pin_encoded_table(duckdb::ClientContext& context,
                       duckdb::SiriusContext& sirius_context,
                       duckdb::PinTableArgs const& args)
{
  retire_quarantine();
  auto const options = current_pin_integration_options(
    args.tier == "host" ? cucascade::memory::Tier::HOST : cucascade::memory::Tier::GPU);
  auto bind                  = bind_pin_source(context, args.path);
  auto const read_once       = args.tier == "gpu";
  auto const file_read_start = bind->retained_source->bytes_read();
  if (!bind->row_count)
    throw duckdb::NotImplementedException("Vortex pins of empty files are unsupported");
  auto gpu_spaces =
    sirius_context.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  if (gpu_spaces.empty())
    throw duckdb::InvalidInputException("Vortex pin requires a GPU memory space");
  auto* gpu  = const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  int device = gpu->get_device_id();
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
  auto sessions = sirius_context.get_vortex_sessions();
  if (!sessions) throw duckdb::InvalidInputException("Vortex pin requires CUDA sessions");
  auto session = select_device_session(*sessions, cucascade::memory::Tier::GPU, device);
  auto* space  = gpu;
  if (args.tier == "host") {
    auto hosts =
      sirius_context.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (hosts.empty())
      throw duckdb::InvalidInputException("Vortex pin requires a HOST memory space");
    space = const_cast<cucascade::memory::memory_space*>(hosts.front());
  }
  scan_manager::cache_entry_info cache_info;
  cache_info.vortex_path       = ::vortex::local_file_path(bind->path);
  cache_info.vortex_generation = bind->retained_source->generation();
  cache_info.column_ids        = pin_column_ids(*bind, args);
  std::vector<std::string> file_names;
  auto schema_fields = bind->dtype.fields();
  std::vector<::vortex::StructField> selected_fields;
  for (auto const& id : cache_info.column_ids) {
    cache_info.names.push_back(bind->names.at(id.GetPrimaryIndex()));
    file_names.push_back(schema_fields.at(id.GetPrimaryIndex()).name);
    selected_fields.push_back(schema_fields.at(id.GetPrimaryIndex()));
  }
  auto support = ::vortex::cudf::supported(
    *bind->session, ::vortex::dtype::struct_(selected_fields, bind->dtype.nullable()));
  if (!support) throw duckdb::NotImplementedException("Vortex pin schema: %s", support.reason);
  auto scan_types = op::scan::vortex_gpu_scan_types(*bind, cache_info.column_ids);
  std::unordered_map<std::string, numeric_range> column_bounds;
  std::vector<pinned_column_storage_meta> chunk_storage;
  chunk_storage.reserve(cache_info.column_ids.size());
  auto const narrow = duckdb::compressed_materialization_enabled(context);
  for (auto const& id : cache_info.column_ids) {
    auto native  = sirius::require_cudf_type(scan_types.at(id.GetPrimaryIndex()));
    auto carrier = native;
    if (is_narrowable_numeric_type(scan_types.at(id.GetPrimaryIndex()))) {
      auto range = footer_bounds(*bind, id.GetPrimaryIndex());
      if (range) column_bounds.emplace(file_names.at(chunk_storage.size()), *range);
      if (narrow && range)
        carrier =
          choose_narrow_physical_type(scan_types.at(id.GetPrimaryIndex()), *range).value_or(native);
    }
    chunk_storage.push_back({carrier, carrier != native, native});
  }
  auto splits = bind->source.layout_splits(file_names);
  std::vector<std::string_view> fields(file_names.begin(), file_names.end());
  ::vortex::SegmentHintLimits limits;
  limits.max_segments    = 1ull << 24;
  limits.max_visits      = 1ull << 26;
  limits.max_child_slots = 1ull << 26;
  limits.max_bytes       = bind->retained_source->size();
  auto hints             = bind->source.segment_hints(fields, 0, bind->row_count, limits);
  if (hints.status != ::vortex::SegmentHintStatus::Ready)
    throw duckdb::NotImplementedException(
      "Vortex pin cannot enumerate every encoded segment (status %d)", int(hints.status));
  auto merged = merge_pin_ranges(std::move(hints.ranges), bind->retained_source->size());
  if (splits.size() < 2 || splits.front() != 0 || splits.back() != bind->row_count)
    throw duckdb::IOException("Vortex pin invalid layout splits");
  for (std::size_t i = 1; i < splits.size(); ++i)
    if (splits[i] <= splits[i - 1] ||
        splits[i] - splits[i - 1] >= uint64_t(std::numeric_limits<int32_t>::max()))
      throw duckdb::NotImplementedException(
        "Vortex pin layout split exceeds cuDF row/offset capacity");
  auto resident =
    std::shared_ptr<resident_set>(new resident_set(device, sirius_context.retain_memory_manager()),
                                  [](resident_set* p) noexcept { release_resident(p); });
  if (auto* scope = active_test_scope.load()) {
    resident->cleanup_sync_failures = scope->cleanup_sync_failures;
    resident->fail_host_free        = scope->fail_host_free;
    resident->after_release         = scope->after_resident_release;
  }
  resident->column_bounds      = std::move(column_bounds);
  resident->file               = bind->retained_source;
  std::size_t allocation_bytes = 0;
  for (auto const& range : merged) {
    if (range.length > std::numeric_limits<std::size_t>::max() ||
        range.alignment_bytes - 1 > std::numeric_limits<std::size_t>::max() - range.length)
      throw duckdb::InvalidInputException("Vortex pin segment exceeds address space");
    auto bytes = static_cast<std::size_t>(range.length + range.alignment_bytes - 1);
    // The GPU reservation tracker rounds every allocation to 256 bytes.
    if (args.tier == "gpu" && bytes > std::numeric_limits<std::size_t>::max() - 255)
      throw duckdb::InvalidInputException("Vortex pin allocation size overflow");
    auto charged = args.tier == "gpu" ? (bytes + 255) & ~std::size_t{255} : bytes;
    if (charged < bytes) throw duckdb::InvalidInputException("Vortex pin allocation size overflow");
    allocation_bytes = memory::saturating_add(allocation_bytes, charged);
    resident->bytes =
      memory::saturating_add(resident->bytes, static_cast<std::size_t>(range.length));
  }
  if (allocation_bytes == std::numeric_limits<std::size_t>::max())
    throw duckdb::InvalidInputException("Vortex pin allocation size overflow");
  auto reservation = allocation_bytes ? space->make_reservation_or_null(allocation_bytes) : nullptr;
  if (allocation_bytes && !reservation)
    throw duckdb::InvalidInputException("Vortex pin reservation failed for %llu bytes",
                                        allocation_bytes);
  cucascade::memory::reservation_aware_resource_adaptor* allocator = nullptr;
  if (args.tier == "gpu" && reservation) {
    allocator = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
    if (!allocator ||
        !allocator->attach_reservation_to_tracker(resident->stream, std::move(reservation)))
      throw duckdb::InvalidInputException("Vortex pin failed to attach GPU reservation");
  } else {
    // Contiguous CUDA-pinned allocations, accounted by a held cuCascade host reservation.
    resident->host_reservation = std::move(reservation);
  }
  absl::Cleanup reset_reservation = [&] {
    if (allocator) allocator->reset_stream_reservation(resident->stream);
  };
  resident->host_buffers.reserve(merged.size());
  resident->device_buffers.reserve(merged.size());
  std::vector<::vortex::cudf::ResidentRange> ranges;
  ranges.reserve(merged.size());
  for (auto const& range : merged) {
    auto bytes     = static_cast<std::size_t>(range.length);
    auto alignment = static_cast<std::size_t>(range.alignment_bytes);
    auto capacity  = bytes + alignment - 1;
    void* base     = nullptr;
    void* pointer  = nullptr;
    if (args.tier == "gpu") {
      resident->device_buffers.emplace_back(
        capacity, resident->stream, gpu->get_default_allocator());
      base = resident->device_buffers.back().data();
    } else {
      CUCASCADE_CUDA_TRY(cudaHostAlloc(&base, capacity, cudaHostAllocPortable));
      // Capacity for every range was reserved before the first allocation.
      resident->host_buffers.push_back(base);
      ++host_allocation_count;
      if (auto* scope = active_test_scope.load(); scope && scope->fail_host_buffer_insert)
        throw std::bad_alloc{};
    }
    auto address = (reinterpret_cast<std::uintptr_t>(base) + alignment - 1) & ~(alignment - 1);
    pointer      = reinterpret_cast<void*>(address);
    if (args.tier == "host") {
      read_exact(bind->retained_source->fd(), pointer, range.offset, bytes);
    }
    ranges.push_back({range.offset, range.length, pointer, args.tier == "gpu" ? 0 : 1, device});
  }
  std::vector<std::vector<column_decode_size>> staged_decode_sizes;
  std::uint64_t read_bytes   = read_once ? 0 : resident->bytes;
  std::uint64_t staged_bytes = 0, served_bytes = 0, uploaded_bytes = 0;
  std::uint64_t borrowed_bytes = 0, copied_bytes = 0;
  std::uint64_t inspection_fallback_bytes = 0;
  if (read_once) {
    auto hosts =
      sirius_context.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
    if (hosts.empty())
      throw duckdb::InvalidInputException("Vortex pin staging requires a HOST memory space");
    auto& host = *const_cast<cucascade::memory::memory_space*>(hosts.front());
    staged_decode_sizes.reserve(splits.size() - 1);
    std::vector<std::vector<::vortex::SegmentHintRange>> split_ranges;
    split_ranges.reserve(splits.size() - 1);
    for (std::size_t i = 1; i < splits.size(); ++i) {
      auto split_hints = bind->source.segment_hints(fields, splits[i - 1], splits[i], limits);
      if (split_hints.status != ::vortex::SegmentHintStatus::Ready)
        throw duckdb::NotImplementedException("Vortex pin cannot enumerate split staging segments");
      split_ranges.push_back(
        merge_pin_ranges(std::move(split_hints.ranges), bind->retained_source->size()));
    }
    std::vector<pin_interval> uploaded;
    std::shared_ptr<split_host_source> stage;
    for (std::size_t i = 0; i < split_ranges.size(); ++i) {
      if (!stage)
        stage = stage_pin_split(sirius_context, bind->retained_source, host, split_ranges[i]);
      finish_pin_split(*stage, read_bytes);
      // Only the current and next split may own staging. The next read starts
      // before inspection; no CUDA work or Vortex session runs on another thread.
      std::shared_ptr<split_host_source> next;
      if (i + 1 < split_ranges.size()) {
        next =
          stage_pin_split(sirius_context, bind->retained_source, host, split_ranges[i + 1], true);
        if (auto* scope = active_test_scope.load()) {
          if (next)
            ++scope->pin_prefetched_splits;
          else
            ++scope->pin_sequential_splits;
        }
      }
      // Retain staging through upload completion, including partially submitted copies on error.
      resident->split_staging = std::shared_ptr<void>(stage.get(), [stage](void*) noexcept {
        try {
          stage->detach();
        } catch (...) {
        }
      });
      if (auto* scope = active_test_scope.load(); scope && scope->before_split_inspection)
        scope->before_split_inspection(i, bool(next));
      {
        auto const limits =
          cpu_read_assembly_limits(bind->reader_options, bridges_io(bind->reader_mode));
        auto inspection = ::vortex::DataSource::from_borrowing_read_source(
          *bind->session, stage, *bind->metadata, limits);
        staged_decode_sizes.push_back(
          split_decode_sizes(*bind, file_names, splits[i], splits[i + 1], &inspection));
      }
      for (auto const& range : split_ranges[i]) {
        // Destination allocation boundaries and source pool block boundaries
        // are independent. Each intersection gets one contiguous H2D copy.
        visit_pin_upload(ranges, range, [&](auto* output, auto offset, auto bytes) {
          if (!stage->visit(offset, bytes, [&](auto* input, auto piece_offset, auto piece_bytes) {
                CUCASCADE_CUDA_TRY(cudaMemcpyAsync(output + (piece_offset - offset),
                                                   input,
                                                   piece_bytes,
                                                   cudaMemcpyHostToDevice,
                                                   resident->stream.value()));
                uploaded_bytes += piece_bytes;
              }))
            throw duckdb::IOException("Vortex pin split staging range missing");
        });
        staged_bytes += range.length;
        uploaded.emplace_back(range.offset, range.length);
      }
      resident->stream.synchronize();
      // Drain callbacks and release staging before the next split reserves memory.
      if (auto* scope = active_test_scope.load();
          scope && scope->before_split_detach && !stage->buffers.empty()) {
        scope->before_split_detach(
          [stage](auto offset,
                  auto length,
                  auto alignment) -> std::optional<testing::pin_scope::borrowed_split_buffer> {
            auto borrowed = stage->try_borrow(offset, length, alignment);
            if (!borrowed) return std::nullopt;
            return testing::pin_scope::borrowed_split_buffer{borrowed->data,
                                                             std::move(borrowed->owner)};
          },
          stage->buffers.front().offset,
          stage->buffers.front().length);
      }
      stage->detach();
      borrowed_bytes += stage->borrowed_bytes.load(std::memory_order_relaxed);
      copied_bytes += stage->copied_bytes.load(std::memory_order_relaxed);
      served_bytes += stage->served_bytes.load(std::memory_order_relaxed);
      inspection_fallback_bytes += stage->fallback_bytes.load(std::memory_order_relaxed);
      if (auto* scope = active_test_scope.load()) {
        scope->pin_large_borrowed_bytes +=
          stage->large_borrowed_bytes.load(std::memory_order_relaxed);
        scope->pin_staging_spanning_reads += stage->spanning_reads.load(std::memory_order_relaxed);
        scope->pin_borrow_declined_bytes +=
          stage->copy_declined_bytes.load(std::memory_order_relaxed);
        if (scope->observe_staging_storage) scope->observe_staging_storage(host, 0);
      }
      resident->split_staging.reset();
      stage = std::move(next);
    }
    // Natural layout splits must partition the data plane exactly. Refuse a
    // duplicated/shared segment or a coverage hole rather than publish a partial pin.
    std::vector<pin_interval> expected;
    for (auto const& range : merged)
      expected.emplace_back(range.offset, range.length);
    validate_pin_byte_coverage(std::move(expected), std::move(uploaded));
  }
  bind->validate_source();
  if (auto* scope = active_test_scope.load()) {
    if (args.tier == "gpu" && scope->observe_gpu_pin_range)
      for (auto const& range : ranges)
        scope->observe_gpu_pin_range(range.offset, range.length, range.ptr);
    if (scope->before_resident_open) scope->before_resident_open();
    if (scope->truncate_resident_ranges)
      for (auto& range : ranges)
        range.length = 1;
  }
  resident->options   = options;
  auto pooled_session = *session;
  if (options.engine_memory) {
    resident->pool        = std::make_shared<host_pool_context>();
    resident->pool->space = gpu;
    resident->pool->pool  = scan_pool(*gpu);
    pooled_session        = pool_session(*session, resident->pool);
  }
  pooled_session = ::vortex::cudf::with_integration_options(pooled_session,
                                                            {options.engine_types,
                                                             options.engine_memory,
                                                             options.prepared_scans,
                                                             options.encoded_filters,
                                                             options.fused_filter,
                                                             options.fused_strings,
                                                             options.fused_membership,
                                                             options.fused_decline_memo});
  // The test byte count excludes concurrent scans on the same retained descriptor.
  std::shared_ptr<split_host_source> control_reader;
  if (read_once && active_test_scope.load()) {
    control_reader       = std::make_shared<split_host_source>();
    control_reader->file = bind->retained_source;
  }
  std::shared_ptr<::vortex::HostReadSource> control = bind->retained_source;
  if (control_reader) control = control_reader;
  auto source = std::make_shared<::vortex::DataSource>(::vortex::cudf::open_resident_source(
    pooled_session, std::move(control), std::move(ranges), resident));
  std::vector<std::shared_ptr<cucascade::idata_representation>> host_chunks;
  std::vector<device_pin_chunk> device_chunks;
  pinned_column_storage_matrix column_storage;
  column_storage.reserve(splits.size() - 1);
  for (std::size_t i = 1; i < splits.size(); ++i) {
    auto decode_sizes = read_once ? std::move(staged_decode_sizes[i - 1])
                                  : split_decode_sizes(*bind, file_names, splits[i - 1], splits[i]);
    if (auto* scope = active_test_scope.load()) scope->pin_decode_sizes.push_back(decode_sizes);
    auto rep = std::make_shared<vortex_encoded_representation>(
      *space, resident, source, splits[i - 1], splits[i], file_names, chunk_storage, decode_sizes);
    if (args.tier == "host")
      host_chunks.push_back(std::move(rep));
    else {
      device_pin_chunk chunk;
      chunk.encoded      = std::move(rep);
      chunk.memory_space = gpu;
      device_chunks.push_back(std::move(chunk));
    }
    column_storage.push_back(chunk_storage);
  }
  if (auto* scope = active_test_scope.load()) {
    auto const fallback_bytes =
      control_reader ? inspection_fallback_bytes + control_reader->fallback_bytes.load()
                     : bind->retained_source->bytes_read() - file_read_start;
    scope->pin_read_bytes                = read_bytes + fallback_bytes;
    scope->pin_staged_bytes              = staged_bytes;
    scope->pin_staging_served_bytes      = served_bytes;
    scope->pin_overlay_borrowed_bytes    = borrowed_bytes;
    scope->pin_overlay_copied_bytes      = copied_bytes;
    scope->pin_file_fallback_bytes       = fallback_bytes;
    scope->pin_inspection_fallback_bytes = inspection_fallback_bytes;
    scope->pin_uploaded_bytes            = uploaded_bytes;
  }
  auto& manager = sirius_context.get_scan_manager();
  if (args.tier == "host")
    manager.insert_pinned_entry_host(args.name,
                                     std::move(cache_info),
                                     std::move(host_chunks),
                                     *space,
                                     {},
                                     {},
                                     std::move(column_storage));
  else
    manager.insert_pinned_entry_device(
      args.name, std::move(cache_info), std::move(device_chunks), *gpu, std::move(column_storage));
  sirius_context.get_event_publisher().publish_compressed_materialization(
    event::compressed_materialization_activity::pin_columns_narrowed,
    (splits.size() - 1) * std::count_if(chunk_storage.begin(),
                                        chunk_storage.end(),
                                        [](auto const& meta) { return meta.narrowed; }));
}

void materialize_decoded_pin(bind_data const& bind,
                             duckdb::SiriusContext& sirius_context,
                             duckdb::vector<duckdb::ColumnIndex> const& column_ids,
                             pin_native_sink const& sink,
                             decoded_pin_fallback const& fallback,
                             decoded_pin_metrics& metrics)
{
  retire_quarantine();
  if (auto* scope = active_test_scope.load(); scope && scope->before_decoded_pin_source)
    scope->before_decoded_pin_source();
  bind.validate_source();
  auto& memory = sirius_context.get_memory_manager();
  auto gpus    = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  auto hosts   = memory.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (gpus.empty() || hosts.empty())
    throw duckdb::InvalidInputException("Vortex decoded pin requires GPU and HOST memory spaces");
  // As for encoded pins, this source uses the first GPU. HOST sinks still select its NUMA node.
  auto* gpu         = const_cast<cucascade::memory::memory_space*>(gpus.front());
  auto& host        = *const_cast<cucascade::memory::memory_space*>(hosts.front());
  auto const device = gpu->get_device_id();
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
  CUCASCADE_CUDA_TRY(cudaSetDevice(device));
  auto stream   = gpu->acquire_stream();
  auto sessions = sirius_context.get_vortex_sessions();
  if (!sessions) throw duckdb::InvalidInputException("Vortex pin requires CUDA sessions");
  auto session = select_device_session(*sessions, cucascade::memory::Tier::GPU, device);
  std::vector<std::string> file_names;
  std::vector<pinned_column_storage_meta> storage;
  auto const schema_fields = bind.dtype.fields();
  for (auto const& id : column_ids) {
    file_names.push_back(schema_fields.at(id.GetPrimaryIndex()).name);
  }
  auto const scan_types = op::scan::vortex_gpu_scan_types(bind, column_ids);
  for (auto const& id : column_ids) {
    auto const native = sirius::require_cudf_type(scan_types.at(id.GetPrimaryIndex()));
    // Preserve the decoded path's per-chunk narrowing and native uniqueness/statistics inputs.
    storage.push_back({native, false, native});
  }
  auto splits = bind.source.layout_splits(file_names);
  if (splits.size() < 2 || splits.front() != 0 || splits.back() != bind.row_count)
    throw duckdb::IOException("Vortex decoded pin invalid layout splits");
  std::vector<std::string_view> fields(file_names.begin(), file_names.end());
  ::vortex::SegmentHintLimits limits;
  limits.max_segments    = 1ull << 24;
  limits.max_visits      = 1ull << 26;
  limits.max_child_slots = 1ull << 26;
  limits.max_bytes       = bind.retained_source->size();
  std::vector<std::vector<::vortex::SegmentHintRange>> block_ranges;
  std::vector<pin_interval> covered;
  bool complete = true;
  for (std::size_t i = 1; i < splits.size(); ++i) {
    auto hints = bind.source.segment_hints(fields, splits[i - 1], splits[i], limits);
    if (hints.status != ::vortex::SegmentHintStatus::Ready) {
      complete = false;
      break;
    }
    block_ranges.push_back(merge_pin_ranges(std::move(hints.ranges), bind.retained_source->size()));
    for (auto const& range : block_ranges.back())
      covered.emplace_back(range.offset, range.length);
  }
  if (complete) {
    auto hints = bind.source.segment_hints(fields, 0, bind.row_count, limits);
    complete   = hints.status == ::vortex::SegmentHintStatus::Ready;
    if (complete) {
      std::vector<pin_interval> expected;
      for (auto const& range :
           merge_pin_ranges(std::move(hints.ranges), bind.retained_source->size()))
        expected.emplace_back(range.offset, range.length);
      // As with encoded pins, shared segments cannot silently become repeated disk reads.
      validate_pin_byte_coverage(std::move(expected), std::move(covered));
    }
  }
  auto options               = current_pin_integration_options(cucascade::memory::Tier::GPU);
  std::uint64_t staged_bytes = 0, uploaded_bytes = 0, served_bytes = 0;
  std::uint64_t borrowed_bytes = 0, copied_bytes = 0, fallback_bytes = 0;
  struct fallback_read_counter : completed_read_observer {
    std::atomic<std::uint64_t> bytes{0};
    void completed(io::range range) noexcept override
    {
      bytes.fetch_add(range.size, std::memory_order_relaxed);
    }
  };
  auto fallback_reads = std::make_shared<fallback_read_counter>();
  auto legacy_block   = [&](std::size_t i) {
    ++metrics.legacy_blocks;
    auto const read_start = fallback_reads->bytes.load();
    auto table            = fallback(splits[i - 1], splits[i], *gpu, stream, fallback_reads);
    stream.sync();
    fallback_bytes += fallback_reads->bytes.load() - read_start;
    return table;
  };
  auto read_block = [&](std::size_t i) {
    auto const begin = splits[i - 1], end = splits[i];
    if (end <= begin || end - begin >= uint64_t(std::numeric_limits<int32_t>::max()))
      throw duckdb::NotImplementedException("Vortex pin layout split exceeds cuDF row capacity");
    if (!complete) { return legacy_block(i); }
    auto const& logical = block_ranges[i - 1];
    auto resident       = std::shared_ptr<resident_set>(
      new resident_set(device, sirius_context.retain_memory_manager()),
      [](resident_set* p) noexcept { release_resident(p); });
    resident->file    = bind.retained_source;
    resident->options = options;
    if (auto* scope = active_test_scope.load()) {
      resident->cleanup_sync_failures = scope->cleanup_sync_failures;
      resident->after_release         = scope->after_resident_release;
    }
    auto stage = stage_pin_split(sirius_context, bind.retained_source, host, logical);
    // The cleanup deleter can run immediately if allocating its control block fails.
    finish_pin_split(*stage, metrics.read_bytes);
    resident->split_staging = std::shared_ptr<void>(stage.get(), [stage](void*) noexcept {
      try {
        stage->detach();
      } catch (...) {
      }
    });
    if (auto* scope = active_test_scope.load(); scope && scope->before_split_inspection)
      scope->before_split_inspection(i - 1, false);
    auto assembly = cpu_read_assembly_limits(bind.reader_options, bridges_io(bind.reader_mode));
    // Kept only while admission inspects smaller row ranges. All such reads hit this same staging.
    std::optional<::vortex::DataSource> inspection{::vortex::DataSource::from_borrowing_read_source(
      *bind.session, stage, *bind.metadata, assembly)};
    auto sizes = split_decode_sizes(bind, file_names, begin, end, &*inspection);
    if (auto* scope = active_test_scope.load()) scope->pin_decode_sizes.push_back(sizes);
    auto detach_stage = [&] {
      inspection.reset();
      if (auto* scope = active_test_scope.load();
          scope && scope->before_split_detach && !stage->buffers.empty()) {
        scope->before_split_detach(
          [stage](auto offset,
                  auto length,
                  auto alignment) -> std::optional<testing::pin_scope::borrowed_split_buffer> {
            auto borrowed = stage->try_borrow(offset, length, alignment);
            if (!borrowed) return std::nullopt;
            return testing::pin_scope::borrowed_split_buffer{borrowed->data,
                                                             std::move(borrowed->owner)};
          },
          stage->buffers.front().offset,
          stage->buffers.front().length);
      }
      stage->detach();
      resident->split_staging.reset();
      borrowed_bytes += stage->borrowed_bytes.load();
      copied_bytes += stage->copied_bytes.load();
      served_bytes += stage->served_bytes.load();
      fallback_bytes += stage->fallback_bytes.load();
      if (auto* scope = active_test_scope.load()) {
        scope->pin_large_borrowed_bytes += stage->large_borrowed_bytes.load();
        if (scope->observe_staging_storage) scope->observe_staging_storage(host, 0);
      }
    };
    auto pooled_session = *session;
    if (options.engine_memory) {
      resident->pool        = std::make_shared<host_pool_context>();
      resident->pool->space = gpu;
      resident->pool->pool  = scan_pool(*gpu);
      pooled_session        = pool_session(*session, resident->pool);
    }
    pooled_session               = ::vortex::cudf::with_integration_options(pooled_session,
                                                                            {options.engine_types,
                                                                             options.engine_memory,
                                                                             options.prepared_scans,
                                                                             options.encoded_filters,
                                                                             options.fused_filter,
                                                                             options.fused_strings,
                                                                             options.fused_membership,
                                                                             options.fused_decline_memo});
    std::size_t allocation_bytes = 0;
    for (auto const& range : logical) {
      if (range.length > std::numeric_limits<std::size_t>::max() - (range.alignment_bytes - 1) ||
          range.length + range.alignment_bytes - 1 > std::numeric_limits<std::size_t>::max() - 255)
        throw duckdb::InvalidInputException("Vortex pin allocation size overflow");
      auto const capacity = static_cast<std::size_t>(range.length + range.alignment_bytes - 1);
      allocation_bytes =
        memory::saturating_add(allocation_bytes, (capacity + 255) & ~std::size_t{255});
      resident->bytes = memory::saturating_add(resident->bytes, range.length);
    }
    if (allocation_bytes == std::numeric_limits<std::size_t>::max())
      throw duckdb::InvalidInputException("Vortex pin allocation size overflow");
    auto reservation = gpu->make_reservation_or_null(allocation_bytes);
    if (!reservation) {
      // No encoded allocation has happened. Release staging before the legacy block read.
      detach_stage();
      return legacy_block(i);
    }
    auto* allocator = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
    if (!allocator ||
        !allocator->attach_reservation_to_tracker(resident->stream, std::move(reservation)))
      throw duckdb::InvalidInputException("Vortex decoded pin failed to attach GPU reservation");
    bool upload_attached       = true;
    absl::Cleanup reset_upload = [&] {
      if (upload_attached) allocator->reset_stream_reservation(resident->stream);
    };
    std::vector<::vortex::cudf::ResidentRange> ranges;
    for (auto const& range : logical) {
      auto const capacity = static_cast<std::size_t>(range.length + range.alignment_bytes - 1);
      resident->device_buffers.emplace_back(
        capacity, resident->stream, gpu->get_default_allocator());
      auto const address =
        (reinterpret_cast<std::uintptr_t>(resident->device_buffers.back().data()) +
         range.alignment_bytes - 1) &
        ~(range.alignment_bytes - 1);
      ranges.push_back({range.offset, range.length, reinterpret_cast<void*>(address), 0, device});
      staged_bytes += range.length;
    }
    for (auto const& range : logical)
      visit_pin_upload(ranges, range, [&](auto* output, auto offset, auto bytes) {
        if (!stage->visit(offset, bytes, [&](auto* input, auto piece_offset, auto piece_bytes) {
              CUCASCADE_CUDA_TRY(cudaMemcpyAsync(output + (piece_offset - offset),
                                                 input,
                                                 piece_bytes,
                                                 cudaMemcpyHostToDevice,
                                                 resident->stream.value()));
              uploaded_bytes += piece_bytes;
            }))
          throw duckdb::IOException("Vortex decoded pin staging range missing");
      });
    resident->stream.synchronize();
    allocator->reset_stream_reservation(resident->stream);
    upload_attached = false;
    bind.validate_source();
    if (auto* scope = active_test_scope.load()) {
      if (scope->observe_gpu_pin_range)
        for (auto const& range : ranges)
          scope->observe_gpu_pin_range(range.offset, range.length, range.ptr);
      if (scope->before_resident_open) scope->before_resident_open();
      if (scope->truncate_resident_ranges)
        for (auto& range : ranges)
          range.length = 1;
    }
    auto control  = std::make_shared<split_host_source>();
    control->file = bind.retained_source;
    auto source   = std::make_shared<::vortex::DataSource>(
      ::vortex::cudf::open_resident_source(pooled_session, control, std::move(ranges), resident));
    vortex_encoded_representation whole{
      *gpu, resident, source, begin, end, file_names, storage, sizes};
    // The extra owned copy prevents flat decoded columns from retaining encoded input aliases.
    auto required = [](auto const& rep) {
      return memory::saturating_add(rep.decode_working_set_bytes(),
                                    rep.get_uncompressed_data_size_in_bytes());
    };
    // Pinning decodes each natural block once. Leave one eighth of device headroom
    // for allocations that can arrive while the block is being decoded.
    auto budget = gpu->get_available_memory(stream);
    budget -= budget / 8;
    if (auto* scope = active_test_scope.load(); scope && scope->decoded_pin_memory_budget)
      budget = std::min(budget, *scope->decoded_pin_memory_budget);
    bool const whole_block = required(whole) <= budget;
    struct part_spec {
      uint64_t begin, end;
      std::vector<column_decode_size> sizes;
    };
    std::vector<part_spec> parts;
    bool admitted           = true;
    std::size_t peak_decode = required(whole);
    if (whole_block) {
      parts.push_back({begin, end, sizes});
    } else {
      peak_decode = 0;
      // Determine bounded row ranges using exact inspection of the staged bytes. No file reopens.
      for (auto first = begin; first < end;) {
        auto last = end;
        for (;;) {
          auto part_sizes = split_decode_sizes(bind, file_names, first, last, &*inspection);
          vortex_encoded_representation part{
            *gpu, resident, source, first, last, file_names, storage, part_sizes};
          if (required(part) <= budget) {
            peak_decode = std::max(peak_decode, required(part));
            parts.push_back({first, last, std::move(part_sizes)});
            first = last;
            break;
          }
          if (last - first == 1) {
            admitted = false;
            break;
          }
          last = first + (last - first) / 2;
        }
        if (!admitted) break;
      }
      // Retained sub-tables and the final concatenation must fit actual device headroom too.
      auto const retained = whole.get_uncompressed_data_size_in_bytes();
      peak_decode         = std::max(memory::saturating_add(peak_decode, retained),
                             memory::saturating_mul(2, retained));
      admitted            = admitted && peak_decode <= gpu->get_available_memory(stream);
    }
    detach_stage();
    if (auto* scope = active_test_scope.load(); scope && scope->after_decoded_pin_detach)
      scope->after_decoded_pin_detach();
    auto decode_reservation = admitted ? gpu->make_reservation_or_null(peak_decode) : nullptr;
    if (!decode_reservation) {
      fallback_bytes += control->fallback_bytes.load();
      source.reset();
      resident->device_buffers.clear();
      resident->stream.synchronize();
      return legacy_block(i);
    }
    if (whole_block)
      ++metrics.whole_blocks;
    else
      ++metrics.subsplit_blocks;
    if (!allocator->attach_reservation_to_tracker(stream, std::move(decode_reservation)))
      throw duckdb::InvalidInputException("Vortex decoded pin failed to attach decode reservation");
    bool decode_attached       = true;
    absl::Cleanup reset_decode = [&] {
      if (decode_attached) allocator->reset_stream_reservation(stream);
    };
    std::vector<std::unique_ptr<cudf::table>> tables;
    for (auto& spec : parts) {
      testing::observe_decoded_pin_subsplit(spec.begin, spec.end);
      vortex_encoded_representation part{
        *gpu, resident, source, spec.begin, spec.end, file_names, storage, std::move(spec.sizes)};
      auto decoded    = part.decode(gpu, stream);
      auto const& rep = decoded->cast<cucascade::gpu_table_representation>();
      tables.push_back(
        std::make_unique<cudf::table>(rep.get_table_view(), stream, gpu->get_default_allocator()));
      stream.sync();
    }
    std::vector<cudf::table_view> views;
    for (auto const& table : tables)
      views.push_back(table->view());
    op::scan::check_vortex_concat_capacity(views);
    auto table = tables.size() == 1
                   ? std::move(tables.front())
                   : cudf::concatenate(views, stream, gpu->get_default_allocator());
    stream.sync();
    tables.clear();
    ::vortex::cudf::Batch::drain_deferred_releases();
    // Reset before freeing the encoded allocations: per-thread trackers must not charge
    // buffers from the earlier upload reservation against the decode reservation.
    allocator->reset_stream_reservation(stream);
    decode_attached = false;
    // All emitted columns now own decoded storage independent of the resident ranges.
    resident->device_buffers.clear();
    resident->stream.synchronize();
    fallback_bytes += control->fallback_bytes.load();
    return table;
  };
  for (std::size_t i = 1; i < splits.size(); ++i) {
    sink(
      [&] {
        auto table = read_block(i);
        if (static_cast<std::uint64_t>(table->num_rows()) != splits[i] - splits[i - 1] ||
            static_cast<std::size_t>(table->num_columns()) != column_ids.size()) {
          throw duckdb::IOException(
            "Vortex decoded pin block shape differs from its bound projection");
        }
        return table;
      },
      gpu,
      stream);
  }
  metrics.read_bytes += fallback_bytes;
  bind.validate_source();
  if (auto* scope = active_test_scope.load()) {
    scope->decoded_metrics            = metrics;
    scope->pin_read_bytes             = metrics.read_bytes;
    scope->pin_staged_bytes           = staged_bytes;
    scope->pin_uploaded_bytes         = uploaded_bytes;
    scope->pin_staging_served_bytes   = served_bytes;
    scope->pin_overlay_borrowed_bytes = borrowed_bytes;
    scope->pin_overlay_copied_bytes   = copied_bytes;
    scope->pin_file_fallback_bytes    = fallback_bytes;
  }
}

pooled_device_session make_pooled_device_session(
  std::shared_ptr<const ::vortex::Session> const& session,
  cucascade::memory::memory_space const& mem_space)
{
  if (!session || mem_space.get_tier() != cucascade::memory::Tier::GPU) {
    return {session, false, {}};
  }
  auto& mutable_space     = const_cast<cucascade::memory::memory_space&>(mem_space);
  cudaMemPool_t cuda_pool = nullptr;
  try {
    cuda_pool = scan_pool(mutable_space);
  } catch (duckdb::NotImplementedException const&) {
    return {session, false, {}};
  }
  auto ctx     = std::make_shared<host_pool_context>();
  ctx->space   = &mutable_space;
  ctx->pool    = cuda_pool;
  auto wrapped = std::make_shared<::vortex::Session>(pool_session(*session, ctx));
  return {std::move(wrapped), true, [ctx = std::move(ctx)](std::string_view message) {
            ctx->rethrow_error(message);
          }};
}
}  // namespace sirius::vortex_scan
