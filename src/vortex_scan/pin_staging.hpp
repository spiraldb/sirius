/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace sirius::vortex_scan {
struct pin_staging_region;

// Persistent, contiguous HOST staging owned by one SiriusContext. The current
// and prefetched split can each lease a region. Borrowed buffers retain their
// region independently until device reads and host callbacks finish.
class pin_staging_arena {
 public:
  std::shared_ptr<pin_staging_region const> acquire(std::size_t bytes,
                                                    std::size_t limit,
                                                    std::size_t max_lease_bytes,
                                                    bool allow_growth);
  void clear()
  {
    std::lock_guard lock(mutex_);
    pin_staging_      = {};
    allocation_count_ = 0;
  }

  [[nodiscard]] std::uint64_t allocation_count() const
  {
    std::lock_guard lock(mutex_);
    return allocation_count_;
  }

 private:
  mutable std::mutex mutex_;
  std::array<std::shared_ptr<pin_staging_region const>, 2> pin_staging_;
  std::uint64_t allocation_count_ = 0;
};
}  // namespace sirius::vortex_scan
