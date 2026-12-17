/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "vortex_scan/vortex.hpp"

namespace sirius::vortex_scan {
inline ::vortex::cudf::TransferOptions configured_transfer_options()
{
  return {.require_gpu_decode = false};
}
}  // namespace sirius::vortex_scan
