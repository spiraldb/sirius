/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#include "op/scan/table_scan/split_validation.hpp"
#include "op/scan/vortex_gpu_ingestible.hpp"

#include <catch.hpp>

TEST_CASE("Vortex splits must match the bound file, generation and row interval",
          "[vortex][split_validator]")
{
  using namespace sirius::op::scan;
  constexpr scan_contract_id contract = 9;
  auto const validator                = vortex_split_validator("table.vortex", "generation", 10);
  vortex_scan_info split("table.vortex", 0, 10, sizeof(int));
  split.source_generation = "generation";
  split.set_contract_payload(contract, {}, {});
  auto validate = [&] { validate_split_for_gpu(contract, {}, {}, split, *validator, 0, {}); };
  REQUIRE_NOTHROW(validate());

  SECTION("different file") { split.file = "other.vortex"; }
  SECTION("different generation") { split.source_generation = "replacement"; }
  SECTION("reversed rows") { split.row_begin = split.row_end + 1; }
  SECTION("past the end") { ++split.row_end; }
  SECTION("empty source")
  {
    auto const empty = vortex_split_validator("table.vortex", "generation", 0);
    split.row_end    = 0;
    CHECK_NOTHROW(validate_split_for_gpu(contract, {}, {}, split, *empty, 0, {}));
    return;
  }
  CHECK_THROWS_AS(validate(), certificate_incomplete);
}
