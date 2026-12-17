/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "pin_table.hpp"
#include "vortex_scan/integration_options.hpp"

#include <cucascade/data/representation_converter.hpp>
#include <duckdb/common/column_index.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cucascade::memory {
class memory_space;
}
namespace vortex {
class Session;
}
namespace duckdb {
class ClientContext;
class SiriusContext;
struct PinTableArgs;
}  // namespace duckdb
namespace sirius::vortex_scan {
class completed_read_observer;
struct bind_data;
// Bounds follow natural CUDA export blocks; each split has its own exact estimates.
struct column_decode_size {
  std::size_t string_bytes                         = 0;
  std::size_t max_string_length                    = 0;
  std::size_t dictionary_value_count               = 0;
  std::size_t dictionary_value_bytes               = 0;
  std::size_t scratch_bytes                        = 0;
  std::size_t narrow_scratch_bytes                 = 0;
  bool integer_decode_supported                    = true;
  std::size_t predicate_scratch_bytes              = 0;
  std::size_t decoded_bytes                        = 0;
  std::size_t encoded_bytes                        = 0;
  std::size_t host_staging_bytes                   = 0;
  std::size_t blocks                               = 0;
  std::uint32_t decimal_storage_width              = 0;
  std::uint32_t dictionary_code_width              = 0;
  bool preserve_dictionary                         = true;
  bool nullable                                    = true;
  bool operator==(column_decode_size const&) const = default;
};

// Resolve the SQL pin projection once in requested order; cache and decoder use these slots.
duckdb::vector<duckdb::ColumnIndex> pin_column_ids(bind_data const& bind,
                                                   duckdb::PinTableArgs const& args);
void pin_encoded_table(duckdb::ClientContext& context,
                       duckdb::SiriusContext& sirius_context,
                       duckdb::PinTableArgs const& args);
// The old ingestible remains available per block when resident admission is impossible.
using decoded_pin_fallback =
  std::function<std::unique_ptr<cudf::table>(std::uint64_t,
                                             std::uint64_t,
                                             cucascade::memory::memory_space&,
                                             ::cuda::stream_ref,
                                             std::shared_ptr<completed_read_observer> const&)>;
struct decoded_pin_metrics {
  std::uint64_t read_bytes = 0;
  std::size_t whole_blocks = 0, subsplit_blocks = 0, legacy_blocks = 0;
};
// Whole-file estimate. A file may contain more rows than one cuDF table can represent.
std::size_t padded_validity_bytes(std::uint64_t rows) noexcept;
bool current_vortex_pin_decoded(duckdb::ClientContext& context,
                                duckdb::SiriusContext& sirius_context,
                                duckdb::PinTableArgs const& args);
// Decode the original ingestible's retained generation, also used by the cache descriptor.
void materialize_decoded_pin(bind_data const& bind,
                             duckdb::SiriusContext& sirius_context,
                             duckdb::vector<duckdb::ColumnIndex> const& column_ids,
                             pin_native_sink const& sink,
                             decoded_pin_fallback const& fallback,
                             decoded_pin_metrics& metrics);
void register_encoded_pin_converter(cucascade::representation_converter_registry& registry);
struct pooled_device_session {
  std::shared_ptr<const ::vortex::Session> session;
  bool pooled = false;
  std::function<void(std::string_view)> rethrow_pool_error;
};
// Wrap a device Vortex session with mem_space's CUDA async memory pool when available.
pooled_device_session make_pooled_device_session(
  std::shared_ptr<const ::vortex::Session> const& session,
  cucascade::memory::memory_space const& mem_space);
// Successful resident split conversions, including COUNT(*) carriers, for integration assertions.
std::uint64_t resident_pin_decode_count();
// Scoped source-level fault injection and scan witnesses for GPU integration tests.
// The scope must outlive all queries/callbacks it observes.
namespace testing {
struct pin_scope {
  pin_scope();
  ~pin_scope();
  pin_scope(pin_scope const&)            = delete;
  pin_scope& operator=(pin_scope const&) = delete;
  std::optional<pin_integration_options> integration_options;
  std::optional<bool> decoded_pin;
  std::optional<decoded_pin_policy> decoded_pin_tables;
  // A cap on transient decode admission, without exhausting actual device memory.
  std::optional<std::size_t> decoded_pin_memory_budget;
  decoded_pin_metrics decoded_metrics;
  // Pin-time decode ranges, distinct from stored layout batches.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> decoded_pin_subsplits;
  bool reject_file_scans              = false;
  std::size_t cleanup_sync_failures   = 0;
  bool fail_host_free                 = false;
  bool fail_count_carrier_allocation  = false;
  std::size_t count_carrier_attempts  = 0;
  bool fail_host_buffer_insert        = false;
  bool truncate_resident_ranges       = false;
  bool fail_pool_failure_registration = false;
  // Override a direct integer carrier descriptor to exercise query-level overflow failure.
  std::uint32_t integer_export_bit_width = 0;
  std::function<void()> before_resident_open;
  // Pin-thread boundaries: after the original bind, and after decoded staging is detached.
  std::function<void()> before_decoded_pin_source;
  std::function<void()> after_decoded_pin_detach;
  // Called on the pin thread after uploads complete; never retains resident pointers.
  std::function<void(std::uint64_t, std::size_t, void const*)> observe_gpu_pin_range;
  std::size_t pin_uring_slices = 0;
  // Data bytes delivered during pinning, excluding detached bind metadata and footers.
  std::uint64_t pin_read_bytes                = 0;
  std::uint64_t pin_staged_bytes              = 0;
  std::uint64_t pin_staging_served_bytes      = 0;
  std::uint64_t pin_overlay_borrowed_bytes    = 0;
  std::uint64_t pin_large_borrowed_bytes      = 0;
  std::uint64_t pin_overlay_copied_bytes      = 0;
  std::uint64_t pin_borrow_declined_bytes     = 0;
  std::uint64_t pin_file_fallback_bytes       = 0;
  std::uint64_t pin_inspection_fallback_bytes = 0;
  std::uint64_t pin_uploaded_bytes            = 0;
  std::size_t pin_host_read_slices            = 0;
  std::size_t pin_prefetched_splits           = 0;
  std::size_t pin_sequential_splits           = 0;
  std::uint64_t pin_staging_spanning_reads    = 0;
  bool duplicate_staging_read                 = false;
  bool force_buffered_staging                 = false;
  bool fail_staging_arena_growth              = false;
  std::size_t pin_staging_arena_splits = 0, pin_staging_pooled_splits = 0;
  std::uint64_t pin_staging_expected_bytes  = 0;
  std::uint64_t pin_staging_completed_bytes = 0;
  // Each entry is one split; intervals are actual successful I/O completions.
  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> pin_staging_reads;
  std::vector<std::size_t> pin_staging_capacities;
  std::function<void(cucascade::memory::memory_space&, std::size_t)> before_staging_reserve;
  // Storage callback reports this split's acquired capacity, or zero after detach;
  // total live storage may include the prefetched successor.
  std::function<void(cucascade::memory::memory_space&, std::size_t)> observe_staging_storage;
  std::function<void(std::size_t, bool)> before_split_inspection;
  struct borrowed_split_buffer {
    std::uint8_t const* data;
    std::shared_ptr<void> owner;
  };
  using split_borrow =
    std::function<std::optional<borrowed_split_buffer>(std::uint64_t, std::size_t, std::size_t)>;
  // Test can retain a real overlay token past detach. offset/length describe its first buffer.
  std::function<void(split_borrow, std::uint64_t, std::size_t)> before_split_detach;
  std::vector<std::vector<column_decode_size>> pin_decode_sizes;
  std::function<void(std::size_t)> before_pool_allocate;
  // Zero uses the real allocator; nonzero injects a CUDA allocation status.
  std::function<int(std::size_t)> physical_allocation_status;
  // Fulfilled after resident storage and its reservation are destroyed, even on a Rust worker.
  std::shared_ptr<std::promise<void>> after_resident_release;
  std::mutex mutex;
  std::vector<std::pair<std::uint64_t, bool>> assignments;
  std::size_t fused_max_membership_sources   = 0;
  std::uint64_t fused_membership_scans       = 0;
  std::uint64_t fused_compacted_scans        = 0;
  std::uint64_t fused_filter_scans           = 0;
  std::uint64_t fused_whole_filter_scans     = 0;
  std::uint64_t fused_filter_only_columns    = 0;
  std::uint64_t fused_filter_reissues        = 0;
  std::uint64_t fused_selection_declines     = 0;
  std::uint64_t encoded_filter_scans         = 0;
  std::uint64_t encoded_filter_input_rows    = 0;
  std::uint64_t encoded_filter_output_rows   = 0;
  std::uint64_t copied_imports               = 0;
  std::uint64_t pool_allocations             = 0;
  std::uint64_t pool_pointer_checks          = 0;
  std::uint64_t pool_releases                = 0;
  std::size_t pool_allocation_bytes          = 0;
  std::uintptr_t pool_handle                 = 0;
  std::uint64_t file_scan_attempts           = 0;
  std::uint64_t dictionary_predicate_columns = 0;
  std::uint64_t predicate_string_exports     = 0;
  // Successful post_filter_and_project calls, separate from decode attempts above.
  std::uint64_t scan_decode_row_filtered_batches    = 0;
  std::uint64_t scan_refiltered_batches             = 0;
  std::uint64_t scan_predicate_substitution_batches = 0;
  std::unordered_map<std::string, std::uint64_t> dictionary_predicates_by_name;
  std::unordered_map<std::string, std::uint32_t> integer_decode_encodings_by_name;
  std::unordered_map<std::string, std::uint64_t> carrier_casts_by_name;
  std::unordered_map<std::string, std::uint64_t> direct_integer_exports_by_name;
  std::vector<std::vector<std::uintptr_t>> imported_data_pointers;
  // Resident decode attempts and the final owned table (after any natural-batch concat/casts).
  std::vector<std::pair<std::uint64_t, std::uint64_t>> encoded_scan_ranges;
  std::vector<std::uint64_t> encoded_scan_membership_generations;
  std::vector<std::vector<std::uintptr_t>> decoded_data_pointers;
  // Decode estimates versus the actual output/import/cast buffers, for direct-decode tests.
  std::vector<std::pair<std::size_t, std::size_t>> decode_bytes;
  std::vector<std::pair<std::size_t, std::size_t>> decode_working_bytes;
};
// Exercise concurrent host callbacks and failure-token restoration without allocating on CUDA.
std::vector<std::string> pool_callback_failure_messages();
bool pool_callback_discarded_failures();
// Exercise the real callback/failure boundary; true means the ledger and active count
// stayed unchanged both while the allocation was live and after enqueueing its free.
bool pool_callback_roundtrip(cucascade::memory::memory_space& space,
                             std::size_t bytes,
                             void* stream);
void observe_assignment(std::uint64_t operator_id, bool pinned);
void observe_scan_filter(bool row_filtered, bool evaluated, bool predicate_substitution);
void observe_decoded_pin_subsplit(std::uint64_t begin, std::uint64_t end);
void before_count_carrier_allocation();
void before_file_scan();
std::uint64_t live_host_allocations();
std::uint64_t live_split_staging_bytes();
std::uint64_t quarantined_borrowed_splits();
// Metadata-only coverage check and synthetic upload through the real range mapper.
void validate_pin_coverage(std::vector<std::pair<std::uint64_t, std::uint64_t>> expected,
                           std::vector<std::pair<std::uint64_t, std::uint64_t>> completed);
bool mixed_alignment_pin_upload();
std::uint64_t quarantined_resident_sets();
}  // namespace testing
}  // namespace sirius::vortex_scan
