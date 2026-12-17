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

#include "log/logging.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "vortex_scan/integration_options.hpp"

#include <cucascade/io/rest/rest_ioctx.hpp>
#include <duckdb/catalog/catalog.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/common/arrow/arrow_wrapper.hpp>
#include <duckdb/common/arrow/schema_metadata.hpp>
#include <duckdb/common/case_insensitive_map.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/common/serializer/deserializer.hpp>
#include <duckdb/common/serializer/serializer.hpp>
#include <duckdb/execution/expression_executor.hpp>
#include <duckdb/execution/operator/helper/physical_prepare.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/function/table/arrow.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/table_filter.hpp>
#include <duckdb/storage/statistics/node_statistics.hpp>
#include <duckdb/storage/statistics/numeric_stats.hpp>
#include <duckdb/storage/statistics/string_stats.hpp>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace sirius::vortex_scan {
namespace {
using namespace duckdb;

void require_remote_gpu(ClientContext& context)
{
  Value gpu;
  auto state = duckdb::get_sirius_connection_state(context);
  if (!context.TryGetCurrentSetting("gpu_execution", gpu) || gpu.IsNull() ||
      !gpu.GetValue<bool>() || (state && state->is_cpu_fallback_active()))
    throw IOException("S3 Vortex scans require GPU execution and have no CPU fallback");
}

using remote_sources = std::vector<std::shared_ptr<retained_remote_source>>;

// A nonexecuted arena owner keeps the validation dependencies alive even when optimization
// replaces a scan with a constant/empty result. It adds no operator to the execution tree.
class remote_validation_lifetime : public PhysicalOperator {
 public:
  remote_validation_lifetime(PhysicalPlan& plan, std::shared_ptr<remote_sources> sources)
    : PhysicalOperator(plan, PhysicalOperatorType::INVALID, {}, 0), sources(std::move(sources))
  {
  }
  std::shared_ptr<remote_sources> sources;
};

class remote_validation_state : public ClientContextState {
 public:
  bool CanRequestRebind() override
  {
    pending.clear();
    return false;
  }
  void QueryBegin(ClientContext&) override
  {
    pending.clear();
    checked.clear();
  }
  void QueryEnd() override
  {
    pending.clear();
    checked.clear();
  }

  void attach(PhysicalPlan& plan, std::shared_ptr<remote_sources> const& sources)
  {
    auto& root = plan.Root();
    if (root.type == PhysicalOperatorType::PREPARE) {
      auto& prepared = root.Cast<PhysicalPrepare>().prepared;
      if (prepared->physical_plan) attach(*prepared->physical_plan, sources);
    }
    // Each root needs its own lifetime token: a PREPARE's outer root can die while
    // its stored inner plan remains live, and arena addresses may be reused.
    auto token = std::make_shared<remote_sources>(*sources);
    plan.Make<remote_validation_lifetime>(token);
    plans[&root] = token;
  }
  void validate(ClientContext& context, PhysicalOperator const& root)
  {
    auto found = plans.find(&root);
    if (found != plans.end()) {
      if (auto sources = found->second.lock()) {
        require_remote_gpu(context);
        for (auto const& source : *sources) {
          auto const& generation = source->generation();
          if (checked.contains(generation)) continue;
          require_file_access(context, source->path());
          source->validate();
          checked.insert(generation);
        }
      }
    }
    for (auto const& child : root.GetChildren())
      validate(context, child.get());
  }

  struct snapshot {
    std::string path;
    std::weak_ptr<retained_remote_source> source;
    std::weak_ptr<const ::vortex::FileMetadata> metadata;
  };
  remote_sources pending;
  // Only an exact serialized generation may reuse these weak references. Ordinary binds
  // always reopen remotely; this avoids turning LogicalOperator::Copy into another bind.
  std::unordered_map<std::string, snapshot> bindings;
  std::unordered_set<std::string> checked;
  std::unordered_map<PhysicalOperator const*, std::weak_ptr<remote_sources>> plans;
};

void require_supported_schema(ArrowSchema const& schema, bool is_root = true)
{
  std::string_view format(schema.format);
  auto extension =
    ArrowSchemaMetadata(schema.metadata).GetOption(ArrowSchemaMetadata::ARROW_EXTENSION_NAME);
  if (!extension.empty()) {
    throw NotImplementedException("sirius_read_vortex: unsupported Arrow extension '%s'",
                                  extension);
  }
  if (format == "tdm") {
    // DuckDB's Arrow reader narrows milliseconds / 86400000 to int32 days
    // without checking the DATE range.
    throw NotImplementedException(
      "sirius_read_vortex: Date64 requires a checked conversion to DuckDB DATE");
  }
  // Accept only CPU mappings covered by the scan tests. MAP, UNION and VARIANT
  // must not reach dtype accessors whose FFI variant query panics on them.
  constexpr auto supported_formats = std::to_array<std::string_view>(
    {"n", "b",  "c", "C", "s",  "S",   "i",   "I",   "l",   "L",   "f",  "g", "u",
     "U", "vu", "z", "Z", "vz", "tdD", "tts", "ttm", "ttu", "ttn", "+s", "+l"});
  bool timestamp = format.starts_with("tss:") || format.starts_with("tsm:") ||
                   format.starts_with("tsu:") || format.starts_with("tsn:");
  if (std::find(supported_formats.begin(), supported_formats.end(), format) ==
        supported_formats.end() &&
      !timestamp && !format.starts_with("d:") && !format.starts_with("+w:")) {
    throw NotImplementedException("sirius_read_vortex: unsupported Arrow format '%s'",
                                  std::string(format));
  }
  if (schema.dictionary) {
    throw NotImplementedException("sirius_read_vortex: unsupported dictionary schema");
  }
  if (format.starts_with("d:")) {
    auto comma = format.find(',');
    int scale  = 0;
    if (comma == std::string_view::npos) { throw IOException("Invalid Vortex decimal schema"); }
    auto parsed = std::from_chars(format.data() + comma + 1, format.data() + format.size(), scale);
    if (parsed.ec != std::errc{}) { throw IOException("Invalid Vortex decimal scale"); }
    if (scale < 0) {
      throw NotImplementedException(
        "sirius_read_vortex: DuckDB cannot represent negative decimal scales");
    }
  } else if (format == "+s") {
    if (!is_root && schema.n_children == 0) {
      throw NotImplementedException("sirius_read_vortex: DuckDB cannot represent empty structs");
    }
    case_insensitive_set_t names;
    std::unordered_set<std::string> root_names;
    for (int64_t i = 0; i < schema.n_children; ++i) {
      std::string name(schema.children[i]->name ? schema.children[i]->name : "");
      if (is_root) {
        if (!root_names.insert(name).second) {
          throw NotImplementedException(
            "sirius_read_vortex: Vortex cannot select duplicate root field names: '%s'", name);
        }
      } else {
        if (!name.empty() && !names.insert(name).second) {
          throw NotImplementedException(
            "sirius_read_vortex: DuckDB cannot represent duplicate or case-insensitively equal "
            "struct field names: %s",
            name);
        }
        auto* first = schema.children[0]->name;
        if (name.empty() != (!first || first[0] == '\0')) {
          throw NotImplementedException(
            "sirius_read_vortex: DuckDB cannot represent structs that mix empty and non-empty "
            "field names");
        }
      }
    }
  } else if (format.starts_with("+w:")) {
    uint64_t width = 0;
    auto parsed    = std::from_chars(format.data() + 3, format.data() + format.size(), width);
    if (parsed.ec != std::errc{} || parsed.ptr != format.data() + format.size() || width == 0 ||
        width > ArrayType::MAX_ARRAY_SIZE) {
      throw NotImplementedException(
        "sirius_read_vortex: fixed-size list width must be between 1 and %llu",
        ArrayType::MAX_ARRAY_SIZE);
    }
  }
  for (int64_t i = 0; i < schema.n_children; ++i) {
    require_supported_schema(*schema.children[i], false);
  }
}

void map_schema(ClientContext& context, bind_data& data)
{
  if (!data.dtype.struct_fields()) {
    throw NotImplementedException("sirius_read_vortex requires a struct root");
  }
  auto const readable = ::vortex::readable(data.dtype);
  if (!readable) { throw NotImplementedException("sirius_read_vortex: %s", readable.reason); }
  ArrowSchemaWrapper schema;
  try {
    schema.arrow_schema = data.dtype.to_arrow(*data.session);
  } catch (::vortex::VortexException const& error) {
    // The schema export has an error boundary, including for nested UNIONs
    // and extensions without an Arrow conversion.
    throw NotImplementedException("sirius_read_vortex: unsupported Vortex schema: %s",
                                  error.what());
  }
  if (data.dtype.nullable()) {
    // Arrow RecordBatch has no root validity. Vortex's stream exporter cannot
    // convert a nullable root into the batches consumed by DuckDB.
    throw NotImplementedException(
      "sirius_read_vortex: Arrow record batches cannot represent nullable struct roots");
  }
  require_supported_schema(schema.arrow_schema);
  ArrowTableSchema table;
  ArrowTableFunction::PopulateArrowTableSchema(context, table, schema.arrow_schema);
  data.types = table.GetTypes();
  data.names = table.GetNames();
  for (auto const& column : table.GetColumns()) {
    column.second->ThrowIfInvalid();
  }
  if (data.types.empty()) {
    throw NotImplementedException("sirius_read_vortex requires at least one column");
  }
}

// Authorization is independent of namespace lookup: a retained descriptor may
// outlive its directory entry, but never outlives the user's access policy.
void require_path_policy(duckdb::ClientContext& context, std::string const& path)
{
  auto& fs     = FileSystem::GetFileSystem(context);
  auto& config = DBConfig::GetConfig(context);
  if (!config.CanAccessFile(path, FileType::FILE_TYPE_REGULAR)) {
    throw PermissionException(
      "Cannot access file '%s' - file system operations are disabled by configuration", path);
  }
  if (fs.IsDisabledForPath(path)) {
    throw PermissionException("File system for '%s' has been disabled by configuration", path);
  }
}
}  // namespace

std::string require_file_access(duckdb::ClientContext& context, std::string const& path)
{
  auto& fs      = FileSystem::GetFileSystem(context);
  auto expanded = fs.ExpandPath(path);
  require_path_policy(context, expanded);
  if (remote_path(expanded)) return expanded;
  std::string resolved;
  try {
    resolved = ::vortex::local_file_path(expanded);
  } catch (::vortex::VortexException const& error) {
    if (error.code() == ::vortex::ErrorCode::InvalidArgument) {
      throw InvalidInputException("sirius_read_vortex: %s", error.what());
    }
    throw IOException("sirius_read_vortex: %s", error.what());
  }
  // Check the resolved target for symlink escapes. A rename can still race a path-based open.
  require_path_policy(context, resolved);
  return resolved;
}

void require_bound_file_access(duckdb::ClientContext& context, bind_data const& data)
{
  if (data.remote_source || bridges_io(data.reader_mode)) {
    // Recheck policy on the captured target even if its directory entry was renamed or unlinked.
    require_path_policy(context, data.path);
  } else {
    require_file_access(context, data.path);
  }
}

namespace {

std::shared_ptr<const ::vortex::Session> bind_session()
{
  auto make_session = [] {
    auto result = std::make_shared<::vortex::Session>();
    ::vortex::cudf::register_cuda_layout(*result);
    return result;
  };
  if (!current_pin_integration_options().prepared_scans) return make_session();
  static auto const session = make_session();
  return session;
}

bool matches_path(retained_host_source const& source, std::string const& path)
{
  struct stat current{}, retained{};
  if (::stat(path.c_str(), &current) || ::fstat(source.fd(), &retained)) return false;
  if (current.st_dev != retained.st_dev || current.st_ino != retained.st_ino ||
      current.st_size != retained.st_size || current.st_mtim.tv_sec != retained.st_mtim.tv_sec ||
      current.st_mtim.tv_nsec != retained.st_mtim.tv_nsec ||
      current.st_ctim.tv_sec != retained.st_ctim.tv_sec ||
      current.st_ctim.tv_nsec != retained.st_ctim.tv_nsec)
    return false;
  try {
    source.validate();
    return true;
  } catch (std::runtime_error const&) {
    return false;
  }
}

struct cached_bind_metadata {
  std::string path;
  std::shared_ptr<retained_host_source> retained;
  std::shared_ptr<const ::vortex::FileMetadata> metadata;
  bool prepared_scans;
};

cached_bind_metadata bind_metadata(std::string const& path,
                                   io_mode mode,
                                   read_options options,
                                   ::vortex::Session const& session)
{
  // No DataSource/layout reader survives a query in this cache: those can retain initial
  // tail-read segments and decoded arrays. Bound descriptors and detached footers only.
  static std::mutex mutex;
  static std::vector<cached_bind_metadata> entries;
  auto const prepared = current_pin_integration_options().prepared_scans;
  std::lock_guard lock(mutex);
  for (auto it = entries.begin(); it != entries.end();) {
    if (it->path == path && !matches_path(*it->retained, path)) {
      it = entries.erase(it);
    } else if (it->path == path && it->prepared_scans == prepared) {
      // Detached parsed metadata and raw footer bytes own no reader/segments. Reuse across
      // transport settings so a pin's uring_uncached bind also supplies the first query bind.
      return *it;
    } else {
      ++it;
    }
  }
  auto retained = retained_host_source::open(path);
  auto limits   = cpu_read_assembly_limits(options, bridges_io(mode));
  auto source   = limits ? ::vortex::DataSource::from_read_source(session, retained, *limits)
                         : ::vortex::DataSource::from_read_source(session, retained);
  auto metadata = std::make_shared<::vortex::FileMetadata>(source.file_metadata());
  if (!prepared) metadata = std::make_shared<::vortex::FileMetadata>(metadata->serialized_only());
  retained->validate();
  cached_bind_metadata entry{path, std::move(retained), std::move(metadata), prepared};
  // Preserve raw footers held by active binds or pins so they can reopen the same generation.
  constexpr size_t capacity = 128;
  if (entries.size() >= capacity) {
    auto excess = entries.size() - capacity + 1;
    std::erase_if(entries, [&](auto const& candidate) {
      if (excess == 0 || (!candidate.prepared_scans && candidate.retained.use_count() > 1))
        return false;
      --excess;
      return true;
    });
    if (prepared && entries.size() >= capacity) return entry;
  }
  entries.push_back(entry);
  return entry;
}

unique_ptr<bind_data> open_source(ClientContext& context,
                                  std::string const& path,
                                  io_mode mode,
                                  read_options options,
                                  std::string const& serialized_generation = {})
{
  if (remote_path(path)) {
    auto resolved = require_file_access(context, path);
    if (mode != io_mode::cuda_device)
      throw InvalidInputException("s3:// Vortex scans require cuda_device IO mode");
    require_remote_gpu(context);
    auto sirius = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius) throw IOException("Vortex remote scans require Sirius initialization");
    if (sirius->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE)
      sirius->throw_runtime_unavailable();
    if (!options.assembly_limits) options.assembly_limits = device_read_assembly_limits;
    validate_read_options(options, true);
    auto validation =
      context.registered_state->GetOrCreate<remote_validation_state>("vortex_remote_validation");
    std::erase_if(validation->bindings, [](auto const& entry) {
      return entry.second.source.expired() || entry.second.metadata.expired();
    });
    std::shared_ptr<retained_remote_source> retained;
    std::shared_ptr<const ::vortex::FileMetadata> metadata;
    if (!serialized_generation.empty()) {
      auto found = validation->bindings.find(serialized_generation);
      if (found != validation->bindings.end() && found->second.path == resolved) {
        retained = found->second.source.lock();
        metadata = found->second.metadata.lock();
      }
    }
    bool const reused = retained && metadata;
    if (!reused) {
      auto remote_io = std::dynamic_pointer_cast<cucascade::io::rest::rest_ioctx>(
        sirius->get_scan_manager().io_context_for(resolved));
      retained = retained_remote_source::open(std::move(remote_io), resolved);
    }
    auto session = bind_session();
    auto source =
      reused ? ::vortex::DataSource::from_read_source(
                 *session, retained, *metadata, options.assembly_limits)
             : ::vortex::DataSource::from_read_source(*session, retained, *options.assembly_limits);
    auto result            = make_uniq<bind_data>(resolved, session, std::move(source));
    result->reader_mode    = mode;
    result->reader_options = options;
    result->remote_source  = retained;
    result->remote_read_concurrency_limit =
      sirius->get_config().get_vortex_config().remote_concurrency;
    result->metadata =
      reused ? metadata : std::make_shared<::vortex::FileMetadata>(result->source.file_metadata());
    map_schema(context, *result);
    result->statistics = result->source.file_statistics();
    if (!reused) retained->validate();  // One check per actual bind, after metadata capture.
    result->remote_generation = retained->generation();
    retained->finish_bind();
    validation->bindings[result->remote_generation] = {resolved, retained, result->metadata};
    validation->pending.push_back(retained);
    return result;
  }
  // Device-placed segments are whole layout blocks, often above the source's 16 MiB per-range
  // read bound (max_read_bytes), so whole-block reads need assembly.
  if (mode == io_mode::cuda_device_cached && !options.assembly_limits)
    options.assembly_limits = device_read_assembly_limits;
  validate_read_options(options, bridges_io(mode));
  auto resolved = require_file_access(context, path);
  auto session  = bind_session();
  auto cached   = bind_metadata(resolved, mode, options, *session);
  if (!current_pin_integration_options().prepared_scans)
    cached.metadata = std::make_shared<::vortex::FileMetadata>(cached.metadata->reparse(*session));
  auto source =
    ::vortex::DataSource::from_read_source(*session,
                                           cached.retained,
                                           *cached.metadata,
                                           cpu_read_assembly_limits(options, bridges_io(mode)));
  auto result = make_uniq<bind_data>(std::move(resolved), std::move(session), std::move(source));
  result->reader_mode    = mode;
  result->reader_options = options;
  if (bridges_io(mode)) result->retained_source = cached.retained;
  result->metadata = std::move(cached.metadata);
  map_schema(context, *result);
  result->statistics = result->source.file_statistics();
  result->validate_source();
  return result;
}

unique_ptr<FunctionData> bind(ClientContext& context,
                              TableFunctionBindInput& input,
                              vector<LogicalType>& return_types,
                              vector<Identifier>& names)
try {
  if (input.inputs.size() != 1 || input.inputs[0].IsNull()) {
    throw InvalidInputException("sirius_read_vortex expects a single non-null file path");
  }
  auto const path             = input.inputs[0].GetValue<std::string>();
  auto const mode             = default_io_mode_for_path(path);
  vortex_config const* vx_cfg = nullptr;
  if (auto sirius = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
      sirius && sirius->is_initialized()) {
    vx_cfg = &sirius->get_config().get_vortex_config();
  }
  auto result = open_source(
    context,
    path,
    mode,
    default_read_options(bridges_io(mode) || remote_path(path), device_reads(mode), vx_cfg));
  return_types = result->types;
  for (auto const& name : result->names) {
    names.emplace_back(name);
  }
  return std::move(result);
} catch (::vortex::VortexException const& error) {
  throw IOException("Cannot bind Vortex file: %s", error.what());
}

void push_filters(ClientContext& context,
                  LogicalGet& get,
                  FunctionData* raw_data,
                  vector<unique_ptr<Expression>>& filters)
{
  auto& data     = raw_data->Cast<bind_data>();
  auto functions = pristine_string_functions(context);
  for (idx_t i = 0; i < filters.size();) {
    auto translated = translate_filter(get, data, *filters[i], &functions);
    if (!translated) {
      ++i;
      continue;
    }
    // Validate against the full file dtype before sending a predicate to Vortex.
    try {
      auto expression = make_filter(*translated, data);
      expression.validate_filter(data.dtype);
    } catch (::vortex::VortexException const& e) {
      // A predicate Vortex cannot bind stays an exact DuckDB residual;
      // deserialization stays strict about previously bound filters.
      SIRIUS_LOG_DEBUG("Vortex predicate retained as a DuckDB residual: {}", e.what());
      ++i;
      continue;
    }
    if (std::find(data.filters.begin(), data.filters.end(), *translated) == data.filters.end()) {
      data.filters.push_back(std::move(*translated));
    }
    // Keep predicates visible to DuckDB's selectivity estimator and retain
    // its exact evaluation through table filters or a LogicalFilter.
    ++i;
  }
}

void serialize(Serializer& serializer,
               duckdb::optional_ptr<FunctionData> raw_data,
               BoundTableFunction const&)
{
  auto const& data = raw_data->Cast<bind_data>();
  serializer.WriteProperty(100, "path", data.path);
  serializer.WriteProperty(101, "names", data.names);
  serializer.WriteProperty(102, "types", data.types);
  serializer.WriteProperty(103, "row_count", data.row_count);
  serializer.WriteProperty(104, "filters", data.filters);
  data.validate_source();
  serializer.WriteProperty(105, "io_mode", std::string(io_mode_name(data.reader_mode)));
  serializer.WriteProperty(106, "source_generation", data.source_generation());
  serializer.WriteProperty(
    107,
    "output_batching",
    std::string(output_policy_name(data.reader_options.output_batching_policy)));
  auto limits = data.reader_options.assembly_limits;
  serializer.WriteProperty(
    108, "max_logical_read_bytes", limits ? limits->max_logical_read_bytes : uint64_t{0});
  serializer.WriteProperty(
    109, "max_live_read_bytes", limits ? limits->max_live_bytes : uint64_t{0});
  serializer.WriteProperty(110, "batch_diagnostics", data.reader_options.batch_diagnostics);
}

unique_ptr<FunctionData> deserialize(Deserializer& deserializer, BoundTableFunction&)
try {
  auto path       = deserializer.ReadProperty<std::string>(100, "path");
  auto names      = deserializer.ReadProperty<vector<std::string>>(101, "names");
  auto types      = deserializer.ReadProperty<vector<LogicalType>>(102, "types");
  auto count      = deserializer.ReadProperty<idx_t>(103, "row_count");
  auto filters    = deserializer.ReadProperty<vector<predicate>>(104, "filters");
  auto raw_mode   = deserializer.ReadPropertyWithDefault<std::string>(105, "io_mode");
  auto mode       = raw_mode.empty() ? default_io_mode_for_path(path) : parse_io_mode(raw_mode);
  auto generation = deserializer.ReadPropertyWithDefault<std::string>(106, "source_generation");
  read_options options;
  auto policy =
    deserializer.ReadPropertyWithExplicitDefault<std::string>(107, "output_batching", "default");
  options.output_batching_policy = parse_output_policy(policy);
  auto logical =
    deserializer.ReadPropertyWithExplicitDefault<uint64_t>(108, "max_logical_read_bytes", 0);
  auto live = deserializer.ReadPropertyWithExplicitDefault<uint64_t>(109, "max_live_read_bytes", 0);
  if (logical || live) options.assembly_limits = ::vortex::HostReadAssemblyLimits{logical, live};
  options.batch_diagnostics =
    deserializer.ReadPropertyWithExplicitDefault<bool>(110, "batch_diagnostics", false);
  auto data = open_source(deserializer.Get<ClientContext&>(), path, mode, options, generation);
  if ((data->remote_source || bridges_io(mode)) &&
      (generation.empty() || generation != data->source_generation())) {
    throw SerializationException("Vortex source generation changed since this plan was bound: %s",
                                 path);
  }
  if (names != data->names || types != data->types || count != data->row_count) {
    throw SerializationException(
      "Vortex file schema or row count changed since this plan was bound: %s", path);
  }
  data->filters = std::move(filters);
  for (auto const& filter : data->filters) {
    make_filter(filter, *data).validate_filter(data->dtype);
  }
  std::function<bool(predicate const&)> contains_string = [&](predicate const& filter) {
    return filter.string_function != string_predicate::none ||
           std::any_of(filter.children.begin(), filter.children.end(), contains_string);
  };
  // Drop string prefilters on restore. The parent can rebind its residual to a different function.
  data->filters.erase(std::remove_if(data->filters.begin(), data->filters.end(), contains_string),
                      data->filters.end());
  return std::move(data);
} catch (::vortex::VortexException const& error) {
  throw IOException("Cannot deserialize Vortex scan: %s", error.what());
}

struct scan_state : GlobalTableFunctionState {
  explicit scan_state(ClientContext& context) : arrow(make_uniq<ArrowArrayWrapper>(), context) {}

  std::optional<::vortex::Scan> scan;
  std::optional<::vortex::ArrowStream> stream;
  ArrowSchemaWrapper schema;
  ArrowTableSchema table;
  ArrowScanLocalState arrow;
  DataChunk scanned;
  vector<idx_t> output_columns;
  vector<idx_t> output_projection;
  vector<unique_ptr<Expression>> residuals;
  unique_ptr<ExpressionExecutor> executor;
  SelectionVector selection{STANDARD_VECTOR_SIZE};
};

unique_ptr<GlobalTableFunctionState> init(ClientContext& context, TableFunctionInitInput& input)
try {
  auto const& data = input.bind_data->Cast<bind_data>();
  if (data.remote_source) throw IOException("S3 Vortex CPU execution is unsupported");
  require_bound_file_access(context, data);
  data.validate_source();
  auto result = make_uniq<scan_state>(context);
  auto fields = data.dtype.fields();
  std::vector<std::string> projection;
  vector<LogicalType> scanned_types;
  for (auto const id : input.column_ids) {
    if (id == COLUMN_IDENTIFIER_EMPTY) {
      result->output_columns.push_back(DConstants::INVALID_INDEX);
      continue;
    }
    if (id == COLUMN_IDENTIFIER_ROW_ID) {
      throw InternalException("Vortex scans do not expose row IDs");
    }
    if (id >= fields.size()) { throw InternalException("Invalid Vortex projection index"); }
    auto const& name = fields[id].name;
    auto it          = std::find(projection.begin(), projection.end(), name);
    if (it == projection.end()) {
      result->output_columns.push_back(projection.size());
      projection.push_back(name);
      scanned_types.push_back(data.types[id]);
    } else {
      result->output_columns.push_back(it - projection.begin());
    }
  }
  if (projection.empty()) {
    // A count-only CPU scan still needs a real column for batch cardinality.
    // Its values are not returned; the empty virtual column is synthesized below.
    projection.push_back(fields.front().name);
    scanned_types.push_back(data.types.front());
  }
  if (input.filters) {
    auto conjunction = make_uniq<BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
    for (auto const& entry : *input.filters) {
      auto const column  = entry.GetIndex().GetIndex();
      auto const* filter = &entry.Filter();
      if (duckdb::ExpressionFilter::IsOptionalFilter(*filter)) { continue; }
      auto position = result->output_columns.at(column);
      if (position == DConstants::INVALID_INDEX) {
        throw InternalException("Vortex filter refers to a virtual column");
      }
      BoundReferenceExpression reference(scanned_types.at(position), position);
      conjunction->GetChildrenMutable().push_back(filter->ToExpression(reference));
    }
    for (auto const& entry : input.filters->GetMultiColumnFilters()) {
      auto const& filter = ExpressionFilter::GetExpressionFilter(*entry, "Vortex scan");
      if (ExpressionFilter::IsOptionalFilter(filter)) { continue; }
      auto expr  = filter.expr->Copy();
      auto remap = [&](auto&& self, Expression& node) -> void {
        if (node.GetExpressionClass() == ExpressionClass::BOUND_REF) {
          auto& ref       = node.Cast<BoundReferenceExpression>();
          auto const slot = filter.column_indexes.at(ref.Index()).GetIndex();
          auto position   = result->output_columns.at(slot);
          if (position == DConstants::INVALID_INDEX) {
            throw InternalException("Vortex multi-column filter refers to a virtual column");
          }
          ref.IndexMutable() = position;
        }
        ExpressionIterator::EnumerateChildren(
          node, [&](unique_ptr<Expression>& child) { self(self, *child); });
      };
      remap(remap, *expr);
      conjunction->GetChildrenMutable().push_back(std::move(expr));
    }
    if (!conjunction->GetChildrenMutable().empty()) {
      result->residuals.push_back(std::move(conjunction));
      result->executor = make_uniq<ExpressionExecutor>(context, result->residuals);
    }
  }
  result->output_projection = input.projection_ids;
  if (result->output_projection.empty()) {
    for (idx_t i = 0; i < result->output_columns.size(); ++i) {
      result->output_projection.push_back(i);
    }
  }
  result->scanned.Initialize(context, scanned_types);
  ::vortex::ScanOptions options;
  options.ordered                = true;
  options.output_batching_policy = data.reader_options.output_batching_policy;
  options.projection             = ::vortex::expr::root().select(projection);
  if (!data.filters.empty()) {
    std::vector<::vortex::Expression> expressions;
    for (auto const& filter : data.filters) {
      expressions.push_back(make_filter(filter, data));
    }
    options.filter = ::vortex::expr::and_all(expressions);
  }
  result->scan.emplace(data.source.scan(options));
  return std::move(result);
} catch (::vortex::VortexException const& error) {
  throw IOException("Cannot initialize Vortex scan: %s", error.what());
}

char const* arrow_error(ArrowArrayStream* stream)
{
  auto* message = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
  return message ? message : "unknown error";
}

bool next_chunk(ClientContext& context, scan_state& state)
try {
  state.arrow.Reset();
  state.arrow.array_states.clear();
  while (true) {
    if (!state.stream) {
      auto partition = state.scan->next_partition();
      if (!partition) { return false; }
      state.stream.emplace(std::move(*partition).into_arrow_stream());
      if (state.schema.arrow_schema.release) {
        state.schema.arrow_schema.release(&state.schema.arrow_schema);
      }
      auto* stream = state.stream->raw();
      if (stream->get_schema(stream, &state.schema.arrow_schema) != 0) {
        throw IOException("Vortex Arrow schema: %s", arrow_error(stream));
      }
      state.table = ArrowTableSchema{};
      ArrowTableFunction::PopulateArrowTableSchema(context, state.table, state.schema.arrow_schema);
      if (state.table.GetTypes() != state.scanned.GetTypes()) {
        throw IOException("Vortex stream schema differs from the bound projection");
      }
    }
    auto chunk   = make_shared_ptr<ArrowArrayWrapper>();
    auto* stream = state.stream->raw();
    if (stream->get_next(stream, &chunk->arrow_array) != 0) {
      throw IOException("Vortex Arrow scan: %s", arrow_error(stream));
    }
    if (!chunk->arrow_array.release) {
      state.stream.reset();
      continue;
    }
    if (chunk->arrow_array.length == 0) { continue; }
    state.arrow.chunk = std::move(chunk);
    return true;
  }
} catch (::vortex::VortexException const& error) {
  throw IOException("Cannot read Vortex scan: %s", error.what());
}

void execute(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& state = input.global_state->Cast<scan_state>();
  while (true) {
    if (state.arrow.chunk_offset >= static_cast<idx_t>(state.arrow.chunk->arrow_array.length) &&
        !next_chunk(context, state)) {
      return;
    }
    auto size = std::min<idx_t>(STANDARD_VECTOR_SIZE,
                                state.arrow.chunk->arrow_array.length - state.arrow.chunk_offset);
    state.scanned.Reset();
    state.scanned.SetChildCardinality(size);
    ArrowTableFunction::ArrowToDuckDB(state.arrow, state.table.GetColumns(), state.scanned);
    state.arrow.chunk_offset += size;
    if (state.executor) {
      auto count = state.executor->SelectExpression(state.scanned, state.selection);
      if (!count) { continue; }
      state.scanned.Slice(state.selection, count);
      size = count;
    }
    for (idx_t i = 0; i < state.output_projection.size(); ++i) {
      auto column = state.output_columns.at(state.output_projection[i]);
      if (column == DConstants::INVALID_INDEX) {
        output.data[i].Reference(Value::BOOLEAN(true), count_t(size));
      } else {
        output.data[i].Reference(state.scanned.data[column]);
      }
    }
    output.SetChildCardinality(size);
    return;
  }
}

unique_ptr<NodeStatistics> cardinality(ClientContext&, FunctionData const* data)
{
  auto const& bound = data->Cast<bind_data>();
  bound.validate_source();
  return make_uniq<NodeStatistics>(bound.row_count, bound.row_count);
}

std::optional<Value> statistic_value(::vortex::Scalar const& value, LogicalType const& type)
{
  if (value.is_null()) { return {}; }
  switch (type.id()) {
    case LogicalTypeId::BOOLEAN: return Value::BOOLEAN(value.get<bool>());
    case LogicalTypeId::TINYINT: return Value::TINYINT(value.get<int8_t>());
    case LogicalTypeId::SMALLINT: return Value::SMALLINT(value.get<int16_t>());
    case LogicalTypeId::INTEGER: return Value::INTEGER(value.get<int32_t>());
    case LogicalTypeId::BIGINT: return Value::BIGINT(value.get<int64_t>());
    case LogicalTypeId::UTINYINT: return Value::UTINYINT(value.get<uint8_t>());
    case LogicalTypeId::USMALLINT: return Value::USMALLINT(value.get<uint16_t>());
    case LogicalTypeId::UINTEGER: return Value::UINTEGER(value.get<uint32_t>());
    case LogicalTypeId::UBIGINT: return Value::UBIGINT(value.get<uint64_t>());
    case LogicalTypeId::FLOAT: return Value::FLOAT(value.get<float>());
    case LogicalTypeId::DOUBLE: return Value::DOUBLE(value.get<double>());
    case LogicalTypeId::VARCHAR: return Value(std::string(value.get<std::string_view>()));
    case LogicalTypeId::DATE: return Value::DATE(date_t(value.get<int32_t>()));
    case LogicalTypeId::TIMESTAMP: return Value::TIMESTAMP(timestamp_t(value.get<int64_t>()));
    case LogicalTypeId::TIMESTAMP_SEC:
      return Value::TIMESTAMPSEC(timestamp_sec_t(value.get<int64_t>()));
    case LogicalTypeId::TIMESTAMP_MS:
      return Value::TIMESTAMPMS(timestamp_ms_t(value.get<int64_t>()));
    case LogicalTypeId::TIMESTAMP_NS:
      return Value::TIMESTAMPNS(timestamp_ns_t(value.get<int64_t>()));
    case LogicalTypeId::DECIMAL: {
      auto width = DecimalType::GetWidth(type);
      auto scale = DecimalType::GetScale(type);
      switch (type.InternalType()) {
        case PhysicalType::INT16: return Value::DECIMAL(value.get_decimal<int16_t>(), width, scale);
        case PhysicalType::INT32: return Value::DECIMAL(value.get_decimal<int32_t>(), width, scale);
        case PhysicalType::INT64: return Value::DECIMAL(value.get_decimal<int64_t>(), width, scale);
        case PhysicalType::INT128: {
          auto bytes     = value.get_decimal_bytes();
          uint64_t lower = 0, upper = 0;
          for (std::size_t i = 0; i < 8; ++i) {
            lower |= uint64_t{bytes[i]} << (8 * i);
            upper |= uint64_t{bytes[i + 8]} << (8 * i);
          }
          return Value::DECIMAL(hugeint_t(std::bit_cast<int64_t>(upper), lower), width, scale);
        }
        default: return {};
      }
    }
    default: return {};
  }
}

unique_ptr<BaseStatistics> statistics(ClientContext&, FunctionData const* raw_data, column_t column)
try {
  auto const& data = raw_data->Cast<bind_data>();
  data.validate_source();
  if (column >= data.types.size() || !data.statistics || data.types[column].IsNested()) {
    return nullptr;
  }
  auto const& type = data.types[column];
  auto result      = make_uniq<BaseStatistics>(BaseStatistics::CreateUnknown(type));
  auto nulls       = data.statistics->get(column, VX_FILE_STAT_NULL_COUNT);
  if (nulls && data.row_count) {
    auto count = nulls->get<uint64_t>();
    if (!count) { result->Set(StatsInfo::CANNOT_HAVE_NULL_VALUES); }
    if (count == data.row_count) { result->Set(StatsInfo::CANNOT_HAVE_VALID_VALUES); }
  }
  // DuckDB orders NaN above finite values. Vortex bounds are usable only when
  // the exact NaN count proves none are present; signed zeros compare equal.
  if (type.id() == LogicalTypeId::FLOAT || type.id() == LogicalTypeId::DOUBLE) {
    auto nans = data.statistics->get(column, VX_FILE_STAT_NAN_COUNT);
    if (!nans || nans->get<uint64_t>() != 0) { return result; }
  }
  if (type.id() == LogicalTypeId::VARCHAR && StringType::GetCollation(type).empty()) {
    auto lower     = data.statistics->get_bound(column, VX_FILE_STAT_MIN);
    auto upper     = data.statistics->get_bound(column, VX_FILE_STAT_MAX);
    auto as_string = [](::vortex::Scalar const& scalar) {
      auto text = scalar.get<std::string_view>();
      return string_t(text.data(), NumericCast<uint32_t>(text.size()));
    };
    if (data.row_count && !result->CanHaveNull() && lower && upper &&
        lower->get<std::string_view>() == upper->get<std::string_view>()) {
      StringStats::FromConstant(*result, as_string(*lower));
    } else {
      if (lower) {
        StringStats::SetMin(*result, as_string(*lower), StringStatsType::TRUNCATED_STATS);
      }
      if (upper) {
        StringStats::SetMax(*result, as_string(*upper), StringStatsType::TRUNCATED_STATS);
      }
    }
    return result;
  }
  for (auto stat : {VX_FILE_STAT_MIN, VX_FILE_STAT_MAX}) {
    auto scalar = data.statistics->get(column, stat);
    if (!scalar) { continue; }
    auto value = statistic_value(*scalar, type);
    if (!value) { continue; }
    if (result->GetStatsType() == StatisticsType::NUMERIC_STATS) {
      if (stat == VX_FILE_STAT_MIN) {
        NumericStats::SetMin(*result, *value);
      } else {
        NumericStats::SetMax(*result, *value);
      }
    }
  }
  return result;
} catch (::vortex::VortexException const& error) {
  throw IOException("Cannot read Vortex statistics: %s", error.what());
}

std::string predicate_string(predicate const& filter, bind_data const& data)
{
  if (!filter.children.empty()) {
    if (filter.type == ExpressionType::OPERATOR_NOT) {
      return "NOT (" + predicate_string(filter.children.front(), data) + ")";
    }
    std::string result = "(";
    for (idx_t i = 0; i < filter.children.size(); ++i) {
      if (i) { result += filter.type == ExpressionType::CONJUNCTION_AND ? " AND " : " OR "; }
      result += predicate_string(filter.children[i], data);
    }
    return result + ")";
  }
  auto const name = "\"" + StringUtil::Replace(data.names.at(filter.column), "\"", "\"\"") + "\"";
  if (filter.string_function != string_predicate::none) {
    auto function = filter.string_function == string_predicate::prefix ? "prefix" : "contains";
    return std::string(function) + "(" + name + ", " + filter.values.at(0).ToSQLString() + ")";
  }
  if (filter.type == ExpressionType::OPERATOR_IS_NULL) { return name + " IS NULL"; }
  if (filter.type == ExpressionType::OPERATOR_IS_NOT_NULL) { return name + " IS NOT NULL"; }
  if (filter.type == ExpressionType::COMPARE_IN || filter.type == ExpressionType::COMPARE_NOT_IN) {
    auto result = name + (filter.type == ExpressionType::COMPARE_IN ? " IN (" : " NOT IN (");
    for (idx_t i = 0; i < filter.values.size(); ++i) {
      if (i) { result += ", "; }
      result += filter.values[i].ToSQLString();
    }
    return result + ")";
  }
  return name + " " + ExpressionTypeToOperator(filter.type) + " " +
         filter.values.at(0).ToSQLString();
}

InsertionOrderPreservingMap<std::string> explain(TableFunctionToStringInput& input)
{
  auto const& data = input.bind_data->Cast<bind_data>();
  InsertionOrderPreservingMap<std::string> result;
  result["File"] = data.path;
  for (idx_t i = 0; i < data.filters.size(); ++i) {
    result["Vortex Filter " + std::to_string(i + 1)] = predicate_string(data.filters[i], data);
  }
  return result;
}
}  // namespace

bind_data::bind_data(std::string path, ::vortex::Session session, ::vortex::DataSource source)
  : bind_data(
      std::move(path), std::make_shared<::vortex::Session>(std::move(session)), std::move(source))
{
}

bind_data::bind_data(std::string path,
                     std::shared_ptr<const ::vortex::Session> session,
                     ::vortex::DataSource source)
  : path(std::move(path)),
    session(std::move(session)),
    source(std::move(source)),
    dtype(this->source.dtype()),
    row_count(0)
{
  auto count = this->source.row_count();
  if (count.type() != ::vortex::EstimateType::Exact) {
    throw duckdb::IOException("Vortex file must provide an exact row count: %s", this->path);
  }
  row_count = count.value();
}

duckdb::unique_ptr<duckdb::FunctionData> bind_data::Copy() const
{
  validate_source();
  auto copy                           = duckdb::make_uniq<bind_data>(path, session, source);
  copy->reader_mode                   = reader_mode;
  copy->reader_options                = reader_options;
  copy->retained_source               = retained_source;
  copy->remote_source                 = remote_source;
  copy->remote_generation             = remote_generation;
  copy->remote_read_concurrency_limit = remote_read_concurrency_limit;
  copy->metadata                      = metadata;
  copy->names                         = names;
  copy->types                         = types;
  copy->filters                       = filters;
  copy->statistics                    = statistics;
  return std::move(copy);
}

bool bind_data::Equals(duckdb::FunctionData const& other) const
{
  auto const& data = other.Cast<bind_data>();
  return reader_mode == data.reader_mode && reader_options == data.reader_options &&
         source_generation() == data.source_generation() && path == data.path &&
         names == data.names && types == data.types && row_count == data.row_count &&
         filters == data.filters;
}

void bind_data::validate_source() const
{
  if (remote_source) {
    if (remote_generation.empty() || remote_source->generation() != remote_generation)
      throw duckdb::IOException("Vortex remote source generation identity changed");
    return;
  }
  if (bridges_io(reader_mode)) {
    if (!retained_source)
      throw duckdb::IOException("Vortex bridge has no retained source generation");
    retained_source->validate();
  }
}

std::string bind_data::source_generation() const
{
  return remote_source     ? remote_source->generation()
         : retained_source ? retained_source->generation()
                           : std::string{};
}

void finalize_remote_sources(duckdb::ClientContext& context,
                             duckdb::PreparedStatementData& prepared,
                             duckdb::PreparedStatementMode mode)
{
  auto state = context.registered_state->Get<remote_validation_state>("vortex_remote_validation");
  if (!state || !prepared.physical_plan) return;
  std::erase_if(state->plans, [](auto const& entry) { return entry.second.expired(); });
  if (!state->pending.empty()) {
    auto sources = std::make_shared<remote_sources>(std::move(state->pending));
    state->pending.clear();
    state->attach(*prepared.physical_plan, sources);
  }
  // PREPARE stores a plan; its execution check belongs to EXECUTE, including when the
  // stored plan has no scan left. Regular statements check after planning, before any task.
  if (mode == duckdb::PreparedStatementMode::PREPARE_AND_EXECUTE &&
      prepared.physical_plan->Root().type != duckdb::PhysicalOperatorType::PREPARE)
    state->validate(context, prepared.physical_plan->Root());
}

void validate_remote_execution(duckdb::ClientContext& context,
                               duckdb::PreparedStatementData& prepared)
{
  auto state = context.registered_state->Get<remote_validation_state>("vortex_remote_validation");
  if (state && prepared.physical_plan) state->validate(context, prepared.physical_plan->Root());
}

duckdb::unique_ptr<bind_data> bind_pin_source(duckdb::ClientContext& context,
                                              std::string const& path)
{
  if (remote_path(path))
    throw duckdb::NotImplementedException(
      "pin_table of s3:// Vortex objects is not supported; use unpinned scans");
  read_options options;
  options.assembly_limits = device_read_assembly_limits;
  // Pinning reads whole segments, which can exceed the default 512 MiB logical read limit.
  struct stat file_stat{};
  if (::stat(path.c_str(), &file_stat) == 0 && file_stat.st_size > 0) {
    auto const logical = std::min<uint64_t>(uint64_t(file_stat.st_size), 4ull << 30);
    options.assembly_limits->max_logical_read_bytes =
      std::max(options.assembly_limits->max_logical_read_bytes, logical);
    options.assembly_limits->max_live_bytes =
      std::max(options.assembly_limits->max_live_bytes, logical);
  }
  return open_source(context, path, io_mode::uring_uncached, options);
}

duckdb::TableFunction table_function()
{
  using namespace duckdb;
  TableFunction function("sirius_read_vortex", {LogicalType::VARCHAR}, execute, bind, init);
  function.projection_pushdown = true;
  function.filter_pushdown     = true;
  function.filter_prune        = true;
  function.pushdown_expression = [](ClientContext&, LogicalGet const&, Expression&) {
    return true;
  };
  function.pushdown_complex_filter = push_filters;
  function.cardinality             = cardinality;
  function.statistics              = statistics;
  // Let DuckDB represent COUNT(*) without requesting the first physical column.
  // GPU planning can then choose a supported row-count carrier from the schema.
  function.get_virtual_columns = [](ClientContext&, duckdb::optional_ptr<FunctionData>) {
    virtual_column_map_t columns;
    columns.emplace(COLUMN_IDENTIFIER_EMPTY, TableColumn("", LogicalType::BOOLEAN));
    return columns;
  };
  function.serialize   = serialize;
  function.deserialize = deserialize;
  function.to_string   = explain;
  return function;
}

void register_table_function(duckdb::DatabaseInstance& instance)
{
  using namespace duckdb;
  auto transaction = CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = Catalog::GetSystemCatalog(instance);
  CreateTableFunctionInfo info(table_function());
  info.on_conflict = OnCreateConflict::IGNORE_ON_CONFLICT;
  catalog.CreateTableFunction(transaction, info);
}
}  // namespace sirius::vortex_scan
