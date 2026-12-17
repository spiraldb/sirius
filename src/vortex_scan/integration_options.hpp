/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include <cucascade/memory/common.hpp>

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::vortex_scan {

struct decoded_pin_policy {
  explicit decoded_pin_policy(std::string_view value)
  {
    if (value == "0") return;
    if (value == "1") {
      all = true;
      return;
    }
    while (true) {
      auto const comma = value.find(',');
      auto const name  = value.substr(0, comma);
      if (name.empty() || name.find_first_of("/\\") != std::string_view::npos)
        throw std::invalid_argument(
          "decoded_pin_policy requires 0, 1, or comma-separated table names "
          "without empty names or path separators");
      tables.emplace_back(name);
      if (comma == std::string_view::npos) break;
      value.remove_prefix(comma + 1);
    }
  }

  bool matches(std::string_view path) const
  {
    if (all) return true;
    auto const table = std::filesystem::path(std::string(path)).stem().string();
    for (auto const& name : tables)
      if (table == name) return true;
    return false;
  }

  bool all = false;
  std::vector<std::string> tables;
};

struct pin_integration_options {
  bool engine_types       = true;
  bool engine_memory      = true;
  bool prepared_scans     = true;
  bool encoded_filters    = true;
  bool fused_filter       = true;
  bool fused_filter_host  = false;
  bool fused_strings      = true;
  bool fused_membership   = true;
  bool fused_decline_memo = true;
  // A plain resident Vortex batch serves the cached dynamic-filter view instead of a copy.
  bool cached_view = true;
  // Join filters bind to decoder slots when the output is a leading prefix of the decoded columns,
  // trailing pure-filter columns included.
  bool decode_prefix_bindings = true;
  // The cached view also serves table-filtered scans, carrying the filter as its residual.
  bool cached_view_filtered = true;
};

inline pin_integration_options const& default_pin_integration_options() noexcept
{
  static pin_integration_options const options{};
  return options;
}

// Fused decoding reads host pins in two waves over PCIe. Enable it separately for that tier.
pin_integration_options current_pin_integration_options(cucascade::memory::Tier pin_tier);
inline pin_integration_options current_pin_integration_options()
{
  return current_pin_integration_options(cucascade::memory::Tier::GPU);
}

}  // namespace sirius::vortex_scan
