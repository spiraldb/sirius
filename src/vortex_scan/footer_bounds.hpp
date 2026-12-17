/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "helper/numeric_narrowing.hpp"
#include "vortex_scan/vortex_table_function.hpp"

#include <duckdb/common/types/decimal.hpp>

#include <bit>
#include <cstdint>
#include <optional>

namespace sirius::vortex_scan {

// Conservative footer bounds suffice for physical narrowing. Missing bounds leave the native
// carrier.
inline std::optional<numeric_range> footer_bounds(bind_data const& bind, std::size_t field)
{
  if (!bind.statistics || field >= bind.types.size()) return std::nullopt;
  auto low  = bind.statistics->get_bound(field, VX_FILE_STAT_MIN);
  auto high = bind.statistics->get_bound(field, VX_FILE_STAT_MAX);
  if (!low || !high || low->is_null() || high->is_null()) return std::nullopt;
  auto const& type = bind.types.at(field);
  switch (type.id()) {
    case duckdb::LogicalTypeId::TINYINT:
      return signed_integer_range(low->get<int8_t>(), high->get<int8_t>());
    case duckdb::LogicalTypeId::SMALLINT:
      return signed_integer_range(low->get<int16_t>(), high->get<int16_t>());
    case duckdb::LogicalTypeId::INTEGER:
    case duckdb::LogicalTypeId::DATE:
      return signed_integer_range(low->get<int32_t>(), high->get<int32_t>());
    case duckdb::LogicalTypeId::BIGINT:
      return signed_integer_range(low->get<int64_t>(), high->get<int64_t>());
    case duckdb::LogicalTypeId::UTINYINT:
      return unsigned_integer_range(low->get<uint8_t>(), high->get<uint8_t>());
    case duckdb::LogicalTypeId::USMALLINT:
      return unsigned_integer_range(low->get<uint16_t>(), high->get<uint16_t>());
    case duckdb::LogicalTypeId::UINTEGER:
      return unsigned_integer_range(low->get<uint32_t>(), high->get<uint32_t>());
    case duckdb::LogicalTypeId::UBIGINT:
      return unsigned_integer_range(low->get<uint64_t>(), high->get<uint64_t>());
    case duckdb::LogicalTypeId::DECIMAL: {
      auto unscaled = [](::vortex::Scalar const& scalar) {
        auto bytes             = scalar.get_decimal_bytes();
        unsigned __int128 bits = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i)
          bits |= static_cast<unsigned __int128>(bytes[i]) << (8 * i);
        return std::bit_cast<__int128_t>(bits);
      };
      return decimal_range(unscaled(*low), unscaled(*high), duckdb::DecimalType::GetScale(type));
    }
    default: return std::nullopt;
  }
}

}  // namespace sirius::vortex_scan
