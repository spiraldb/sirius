// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cucascade/io/types.hpp>

namespace sirius::vortex_scan {

// Reports bytes delivered to a pin staging buffer after a successful read.
class completed_read_observer {
 public:
  virtual ~completed_read_observer()                          = default;
  virtual void completed(cucascade::io::range range) noexcept = 0;
};

}  // namespace sirius::vortex_scan
