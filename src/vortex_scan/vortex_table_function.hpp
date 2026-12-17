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

#include "vortex_scan/io_adapter.hpp"
#include "vortex_scan/vortex.hpp"

#include <duckdb/common/enums/expression_type.hpp>
#include <duckdb/common/enums/prepared_statement_mode.hpp>
#include <duckdb/function/scalar_function.hpp>
#include <duckdb/function/table_function.hpp>

#include <cstdint>
#include <optional>

namespace sirius {
struct pushdown_request;
}

namespace duckdb {
class TableFilter;
class TableFunction;
class PreparedStatementData;
}  // namespace duckdb

namespace sirius::vortex_scan {

enum class string_predicate : uint8_t { none, prefix, contains };

// Column numbers refer to the file schema, independent of LogicalGet bindings
// and later projection pruning. Values retain their exact DuckDB types.
struct predicate {
  duckdb::ExpressionType type = duckdb::ExpressionType::INVALID;
  duckdb::idx_t column        = 0;
  duckdb::vector<duckdb::Value> values;
  duckdb::vector<predicate> children;
  string_predicate string_function = string_predicate::none;

  void Serialize(duckdb::Serializer& serializer) const;
  static predicate Deserialize(duckdb::Deserializer& deserializer);
  bool operator==(predicate const& other) const;
};

// A stack-local snapshot of untouched host built-ins; never persisted in a bound scan.
struct string_filter_functions {
  std::optional<duckdb::ScalarFunction> prefix;
  std::optional<duckdb::ScalarFunction> contains;
};
string_filter_functions pristine_string_functions(duckdb::ClientContext& context);
bool is_pristine_like(duckdb::ClientContext& context, duckdb::BoundScalarFunction const& function);

struct bind_data : duckdb::FunctionData {
  bind_data(std::string path, ::vortex::Session session, ::vortex::DataSource source);
  bind_data(std::string path,
            std::shared_ptr<const ::vortex::Session> session,
            ::vortex::DataSource source);

  // Binds share a CPU session and detached footer metadata. Each plan owns a fresh
  // scan source. Files must stay immutable while a bound/prepared scan lives.
  std::string path;
  io_mode reader_mode = io_mode::uring_cached;
  read_options reader_options;
  std::shared_ptr<retained_host_source> retained_source;
  std::shared_ptr<retained_remote_source> remote_source;
  std::string remote_generation;
  uint32_t remote_read_concurrency_limit = remote_read_concurrency;
  void validate_source() const;
  std::string source_generation() const;
  std::shared_ptr<const ::vortex::Session> session;
  std::shared_ptr<const ::vortex::FileMetadata> metadata;
  ::vortex::DataSource source;
  ::vortex::DataType dtype;
  duckdb::vector<std::string> names;
  duckdb::vector<duckdb::LogicalType> types;
  duckdb::idx_t row_count;
  std::optional<::vortex::FileStatistics> statistics;
  duckdb::vector<predicate> filters;

  duckdb::unique_ptr<duckdb::FunctionData> Copy() const override;
  bool Equals(duckdb::FunctionData const& other) const override;
};

std::optional<predicate> translate_filter(duckdb::LogicalGet const& get,
                                          bind_data const& data,
                                          duckdb::Expression const& expression,
                                          string_filter_functions const* functions = nullptr);
std::optional<predicate> translate_table_filter(duckdb::TableFilter const& filter,
                                                duckdb::idx_t primary,
                                                bind_data const& data,
                                                string_filter_functions const* functions = nullptr);
::vortex::Expression make_filter(predicate const& filter, bind_data const& data);

// Translate the already analysed conjunction. Disjunctions/other predicates stay residual.
std::optional<::vortex::cudf::FusedFilterOptions> make_fused_filter_request(
  pushdown_request const& request, std::vector<std::string> const& names);

std::string require_file_access(duckdb::ClientContext& context, std::string const& path);
// Recheck execution policy without resolving a retained bridge's directory entry.
// Caller must also validate the retained generation before accessing data.
void require_bound_file_access(duckdb::ClientContext& context, bind_data const& data);

// Owned-reader control plane used to enumerate pin segments without decoding values.
duckdb::unique_ptr<bind_data> bind_pin_source(duckdb::ClientContext& context,
                                              std::string const& path);

// Planning/execution boundary checks survive removal of the scan by the optimizer.
void finalize_remote_sources(duckdb::ClientContext& context,
                             duckdb::PreparedStatementData& prepared,
                             duckdb::PreparedStatementMode mode);
void validate_remote_execution(duckdb::ClientContext& context,
                               duckdb::PreparedStatementData& prepared);

duckdb::TableFunction table_function();
void register_table_function(duckdb::DatabaseInstance& instance);
void register_replacement_scan(duckdb::DatabaseInstance& instance);

}  // namespace sirius::vortex_scan
