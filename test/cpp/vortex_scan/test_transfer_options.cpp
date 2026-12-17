/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#include "vortex_scan/transfer_options.hpp"

#include <catch.hpp>

TEST_CASE("Vortex scans preserve the default transfer policy", "[vortex_transfer_policy]")
{
  auto const defaults = sirius::vortex_scan::configured_transfer_options();
  CHECK_FALSE(defaults.require_gpu_decode);
}
