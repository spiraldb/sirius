// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "config/block.hpp"
#include "config/option.hpp"
#include "config/size.hpp"
#include "config/validators.hpp"
#include "sirius_config.hpp"

#include <cstdint>

namespace sirius::config {

/// `sirius.vortex`: developer-only Vortex reader and tracing options.
struct vortex_options : block_base<vortex_options> {
  static const vortex_config& defaults()
  {
    static const vortex_config value{};
    return value;
  }

  /// 0-5 maps to off, error, warn, info, debug, trace; unset leaves Vortex tracing off.
  config_option<int> log_level = option<int>("log_level")
                                   .validate(between<int>{0, 5})
                                   .describe("Vortex internal tracing level (0=off .. 5=trace)")
                                   .build();
  config_option<std::uint32_t> remote_concurrency =
    option<std::uint32_t>("remote_concurrency")
      .validate(between<std::uint32_t>{1, 63})
      .fallback(defaults().remote_concurrency)
      .describe("concurrent S3 range reads per Vortex source")
      .build();
  config_option<ubytes> max_logical_read_bytes =
    option<ubytes>("max_logical_read_bytes")
      .validate(between<ubytes>{ubytes(1), ubytes(4ULL << 30)})
      .fallback(ubytes(defaults().max_logical_read_bytes))
      .describe("maximum assembled bytes for one logical Vortex segment read")
      .build();
  config_option<ubytes> max_live_read_bytes =
    option<ubytes>("max_live_read_bytes")
      .validate(between<ubytes>{ubytes(1), ubytes(16ULL << 30)})
      .fallback(ubytes(defaults().max_live_read_bytes))
      .describe("maximum live assembled bytes across concurrent Vortex reads")
      .build();

  auto fields()
  {
    return field_list(log_level, remote_concurrency, max_logical_read_bytes, max_live_read_bytes);
  }

  void validate(std::string_view path) const
  {
    if (max_logical_read_bytes.get() > max_live_read_bytes.get()) {
      throw config_error(
        detail::framed(path, "max_logical_read_bytes must not exceed max_live_read_bytes"));
    }
  }
};

}  // namespace sirius::config
