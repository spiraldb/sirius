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

#include "vortex_scan/vortex_table_function.hpp"

#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/function/replacement_scan.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/parser/expression/constant_expression.hpp>
#include <duckdb/parser/expression/function_expression.hpp>
#include <duckdb/parser/tableref/table_function_ref.hpp>

namespace sirius::vortex_scan {
namespace {
duckdb::unique_ptr<duckdb::TableRef> replace(duckdb::ClientContext& context,
                                             duckdb::ReplacementScanInput& input,
                                             duckdb::optional_ptr<duckdb::ReplacementScanData>)
{
  using namespace duckdb;
  auto& fs  = FileSystem::GetFileSystem(context);
  auto path = fs.ExpandPath(ReplacementScan::GetFullPath(input));
  if (path.find("://") != std::string::npos || path.find_first_of("*?[") != std::string::npos) {
    return nullptr;
  }
  if (!StringUtil::EndsWith(StringUtil::Lower(path), ".vortex")) { return nullptr; }
  auto ref   = make_uniq<TableFunctionRef>();
  ref->alias = Identifier(fs.ExtractBaseName(path));
  vector<unique_ptr<ParsedExpression>> arguments;
  arguments.push_back(ConstantExpression::FromValue(Value(path)));
  ref->function = make_uniq<FunctionExpression>("sirius_read_vortex", std::move(arguments));
  return std::move(ref);
}
}  // namespace

void register_replacement_scan(duckdb::DatabaseInstance& instance)
{
  auto& scans = duckdb::DBConfig::GetConfig(instance).replacement_scans;
  for (auto const& scan : scans.Snapshot()) {
    if (scan->function == replace) { return; }
  }
  scans.emplace_back(replace);
}
}  // namespace sirius::vortex_scan
