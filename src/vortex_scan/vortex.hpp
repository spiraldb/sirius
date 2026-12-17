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

// DuckDB adds helpers to the Arrow C structs. Define them before Vortex's
// guarded Arrow declarations so every Sirius translation unit agrees.
#include <duckdb/common/arrow/arrow.hpp>

static_assert(
  requires(ArrowSchema& schema) { schema.Init(); },
  "Include DuckDB's Arrow definitions before Vortex headers");

#include <vortex/array.hpp>
#include <vortex/cudf.hpp>
#include <vortex/data_source.hpp>
#include <vortex/dtype.hpp>
#include <vortex/expression.hpp>
#include <vortex/scalar.hpp>
#include <vortex/scan.hpp>
#include <vortex/session.hpp>
#include <vortex/writer.hpp>
#include <vortex_cuda.h>
