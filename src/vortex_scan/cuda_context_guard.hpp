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

#include "log/logging.hpp"

#include <cuda.h>

namespace sirius::vortex_scan {

// Spans the complete Vortex-enabled Sirius teardown. Injectable driver entrypoints allow
// CPU-only regression coverage of failed restoration and logging during exception unwinding.
class restore_cuda_context {
 public:
  using capture_function = decltype(&cuCtxGetCurrent);
  using restore_function = decltype(&cuCtxSetCurrent);

  explicit restore_cuda_context(capture_function capture = cuCtxGetCurrent,
                                restore_function restore = cuCtxSetCurrent)
    : restore_(restore), captured_(capture(&previous_))
  {
  }

  ~restore_cuda_context() noexcept
  {
    if (captured_ != CUDA_SUCCESS) {
      // A failed capture supplies no trustworthy handle: keep draining without restoring it.
      if (captured_ == CUDA_ERROR_NOT_INITIALIZED || captured_ == CUDA_ERROR_DEINITIALIZED) {
        // The driver is unavailable, so there is no restorable current context to preserve.
        return;
      }
      try {
        SIRIUS_LOG_WARN("Failed to capture CUDA context before Vortex session teardown: {}",
                        static_cast<int>(captured_));
      } catch (...) {
        // Diagnostics are best effort: preserve normal return or the original teardown unwind.
      }
      return;
    }
    if (auto const status = restore_(previous_); status != CUDA_SUCCESS) {
      try {
        SIRIUS_LOG_WARN("Failed to restore CUDA context after Vortex session teardown: {}",
                        static_cast<int>(status));
      } catch (...) {
        // Diagnostics are best effort: preserve normal return or the original teardown unwind.
      }
    }
  }

  restore_cuda_context(restore_cuda_context const&)            = delete;
  restore_cuda_context& operator=(restore_cuda_context const&) = delete;

 private:
  CUcontext previous_ = nullptr;
  restore_function restore_;
  CUresult captured_;
};

}  // namespace sirius::vortex_scan
