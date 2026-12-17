/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "sirius_config.hpp"
#include "vortex_scan/vortex.hpp"

#include <duckdb/common/exception.hpp>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace sirius::vortex_scan {

struct read_options {
  ::vortex::OutputBatchingPolicy output_batching_policy = ::vortex::OutputBatchingPolicy::Default;
  std::optional<::vortex::HostReadAssemblyLimits> assembly_limits;
  bool batch_diagnostics = false;

  bool operator==(read_options const& other) const
  {
    return output_batching_policy == other.output_batching_policy &&
           batch_diagnostics == other.batch_diagnostics &&
           assembly_limits.has_value() == other.assembly_limits.has_value() &&
           (!assembly_limits ||
            (assembly_limits->max_logical_read_bytes ==
               other.assembly_limits->max_logical_read_bytes &&
             assembly_limits->max_live_bytes == other.assembly_limits->max_live_bytes));
  }
};

inline std::string_view output_policy_name(::vortex::OutputBatchingPolicy policy)
{
  switch (policy) {
    case ::vortex::OutputBatchingPolicy::Default: return "default";
    case ::vortex::OutputBatchingPolicy::NaturalBoundaries: return "layout";
  }
  throw duckdb::InvalidInputException("Invalid Vortex output batching policy");
}

inline ::vortex::OutputBatchingPolicy parse_output_policy(std::string_view value)
{
  if (value == "default") return ::vortex::OutputBatchingPolicy::Default;
  if (value == "layout") return ::vortex::OutputBatchingPolicy::NaturalBoundaries;
  throw duckdb::InvalidInputException("Vortex output batching policy must be default or layout");
}

inline void validate_read_options(read_options const& options, bool bridge)
{
  (void)output_policy_name(options.output_batching_policy);
  if (!options.assembly_limits) return;
  auto limits = *options.assembly_limits;
  if (!bridge)
    throw duckdb::InvalidInputException("Vortex assembly limits require an uring reader mode");
  if (!limits.max_logical_read_bytes || limits.max_logical_read_bytes > limits.max_live_bytes ||
      limits.max_live_bytes > uint64_t(std::numeric_limits<std::ptrdiff_t>::max()))
    throw duckdb::InvalidInputException(
      "Vortex assembly limits require 0 < logical <= live <= PTRDIFF_MAX");
}

inline std::optional<::vortex::HostReadAssemblyLimits> cpu_read_assembly_limits(
  read_options const& options, bool bridge)
{
  if (bridge) return options.assembly_limits;
  // Fragment native CPU reads at the callback limit while preserving their allocation ceiling.
  auto const capacity = uint64_t(std::numeric_limits<std::ptrdiff_t>::max());
  return ::vortex::HostReadAssemblyLimits{capacity, capacity};
}

inline read_options parse_read_options(std::optional<std::string_view> policy,
                                       std::optional<std::string_view> logical,
                                       std::optional<std::string_view> live,
                                       std::optional<std::string_view> diagnostics,
                                       bool bridge)
{
  read_options result;
  if (policy) result.output_batching_policy = parse_output_policy(*policy);
  if (diagnostics) {
    if (*diagnostics != "0" && *diagnostics != "1")
      throw duckdb::InvalidInputException("Vortex batch diagnostics must be 0 or 1");
    result.batch_diagnostics = *diagnostics == "1";
  }
  if (logical.has_value() != live.has_value())
    throw duckdb::InvalidInputException(
      "Both Vortex logical and live assembly limits must be supplied");
  if (logical) {
    auto number = [](std::string_view value) {
      if (value.empty() || value.find_first_not_of("0123456789") != std::string_view::npos)
        throw duckdb::InvalidInputException(
          "Vortex assembly limits must be positive decimal bytes");
      uint64_t parsed   = 0;
      auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
      if (error != std::errc{} || end != value.data() + value.size() || !parsed)
        throw duckdb::InvalidInputException(
          "Vortex assembly limits must be positive decimal bytes");
      return parsed;
    };
    result.assembly_limits = ::vortex::HostReadAssemblyLimits{number(*logical), number(*live)};
  }
  validate_read_options(result, bridge);
  return result;
}

inline bool remote_device_read_for(bool can_stage) noexcept { return can_stage; }

// Each source has separate transport and assembly limits. Device buffers and their slices
// share the live-byte budget until their last owner releases them.
inline constexpr uint32_t device_read_concurrency = 8;
inline constexpr uint32_t remote_read_concurrency = 32;

inline uint32_t default_remote_read_bytes(uint32_t concurrency) noexcept
{
  return std::min(16u << 20, std::max(8u << 20, (64u << 20) / std::max(concurrency, 1u)));
}

static_assert(device_read_concurrency >= 1 && device_read_concurrency < 64,
              "the in-flight allowance (concurrency x 64 MiB) must fit sirius_host_source limits");
inline constexpr ::vortex::HostReadAssemblyLimits device_read_assembly_limits{512ull << 20,
                                                                              2ull << 30};

// Device-placed reads default to natural layout boundaries: sub-splitting a block into
// ~100k-row batches repeats every per-column decode/export launch per batch.
inline read_options default_read_options(bool bridge,
                                         bool device_reads,
                                         vortex_config const* config = nullptr)
{
  read_options result;
  if (device_reads) {
    result.output_batching_policy = ::vortex::OutputBatchingPolicy::NaturalBoundaries;
  }
  if (bridge && config) {
    result.assembly_limits =
      ::vortex::HostReadAssemblyLimits{config->max_logical_read_bytes, config->max_live_read_bytes};
  }
  validate_read_options(result, bridge);
  return result;
}

}  // namespace sirius::vortex_scan
