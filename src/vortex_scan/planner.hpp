/*
 * Copyright 2025, Sirius Contributors.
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

#include <cstddef>
#include <optional>

namespace duckdb {
class ClientContext;
class LogicalFilter;
class LogicalGet;
}  // namespace duckdb

namespace sirius::op {
class sirius_physical_operator;
}

namespace sirius::vortex_scan {
struct bind_data;

// Return the validated file binding only for the registered Vortex connector.
bind_data const* validated_bind(duckdb::ClientContext&, duckdb::LogicalGet const&);
std::optional<double> integer_value_span(bind_data const&, std::size_t column);
void fold_vortex_string_in(duckdb::ClientContext&,
                           duckdb::LogicalFilter&,
                           op::sirius_physical_operator&);
}  // namespace sirius::vortex_scan
