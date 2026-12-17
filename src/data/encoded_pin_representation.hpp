/* Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0. */
#pragma once

#include "compression/compressed_scan.hpp"

#include <cucascade/data/common.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace sirius {
// Opaque encoded pins project before conversion; they have no Simpatico decode hooks.
class encoded_pin_representation : public cucascade::idata_representation {
 public:
  using cucascade::idata_representation::idata_representation;
  // An empty selection produces a BOOL8 carrier from resident row counts (COUNT(*)).
  virtual std::unique_ptr<encoded_pin_representation> select_columns(
    std::span<std::size_t const> indices, std::span<cudf::data_type const> targets = {}) const = 0;
  virtual bool can_emit_native_decimal(std::size_t, cudf::data_type) const { return false; }
  virtual std::int64_t num_rows() const   = 0;
  virtual std::size_t num_columns() const = 0;
  virtual int decode_device_id() const    = 0;
  // Only the per-query projected clone receives a request; shared resident storage is immutable.
  // Vortex may return selected rows while Sirius retains its complete residual filter.
  virtual void set_decode_request(pushdown_request request) = 0;
  virtual void disable_row_selection()                      = 0;
  virtual bool supports_membership_selection() const        = 0;
  // False leaves the probes for the downstream scan filter.
  virtual bool set_membership_probes(std::vector<std::vector<membership_probe>> probes,
                                     std::uint64_t generation) = 0;
  virtual std::size_t decode_working_set_bytes() const         = 0;
  // Substituted tables must reach the scan with their outcome, never a plain tier copy.
  virtual bool has_predicate_request() const = 0;
};
}  // namespace sirius
