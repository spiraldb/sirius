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

// test
#include "scan/decode_test_utils.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "vortex_scan/vortex.hpp"

#include <catch.hpp>

// cudf
#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>

// rmm
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

// standard library
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using sirius::test::decode::download;

/// Fail the test with the Vortex error message, freeing the error.
void require_ok(int rc, vx_error* error)
{
  std::unique_ptr<vx_error, decltype(&vx_error_free)> owned{error, vx_error_free};
  if (owned) {
    auto const message = vx_error_message(owned.get());
    FAIL("vortex error: " << std::string(message.ptr, message.len));
  }
  REQUIRE(rc == 0);
}
void require_ok(vx_error* error) { require_ok(0, error); }

/// Fail the test with the Arrow device stream's last error if `rc` is nonzero.
void require_stream_ok(int rc, ArrowDeviceArrayStream& stream)
{
  if (rc == 0) { return; }
  char const* message = stream.get_last_error ? stream.get_last_error(&stream) : nullptr;
  FAIL("arrow device stream error " << rc << ": " << (message ? message : "(none)"));
}

vx_view view_of(std::string const& s) { return {s.data(), s.size()}; }

template <typename T, auto Free>
struct vx_deleter {
  void operator()(T const* ptr) const { Free(ptr); }
};
using array_ptr = std::unique_ptr<vx_array const, vx_deleter<vx_array, vx_array_free>>;

/// Releases an Arrow C struct through its own callback.
template <typename T>
struct arrow_releaser {
  void operator()(T* ptr) const
  {
    if (ptr->release != nullptr) { ptr->release(ptr); }
    delete ptr;
  }
};
template <typename T>
using arrow_ptr = std::unique_ptr<T, arrow_releaser<T>>;

/// Owns an exported device batch. The consumer stream must be synchronized before release:
/// Vortex frees batch buffers without ordering against the consumer's stream.
struct device_batch {
  ArrowDeviceArray value{};
  ::cuda::stream_ref stream;
  explicit device_batch(::cuda::stream_ref s) : stream{s} {}
  device_batch(device_batch const&)            = delete;
  device_batch& operator=(device_batch const&) = delete;
  ~device_batch()
  {
    if (value.array.release != nullptr) {
      static_cast<void>(cudaStreamSynchronize(stream.get()));
      value.array.release(&value.array);
    }
  }
};

std::int64_t constexpr kRows     = 100'000;
std::size_t constexpr kBlockRows = 16'384;
double constexpr kValueStep      = 0.5;

/// Write a two-column (int64 `id`, float64 `value = id * 0.5`) CUDA-readable Vortex file in
/// fixed row blocks, so a layout-boundary scan returns several batches.
void write_fixture(vx_session const* session, std::string const& path)
{
  std::vector<std::int64_t> ids(kRows);
  std::vector<double> values(kRows);
  for (std::int64_t i = 0; i < kRows; ++i) {
    ids[i]    = i;
    values[i] = static_cast<double>(i) * kValueStep;
  }

  vx_validity non_null{};
  non_null.type   = VX_VALIDITY_NON_NULLABLE;
  vx_error* error = nullptr;
  array_ptr id_array{vx_array_new_primitive(PTYPE_I64, ids.data(), ids.size(), &non_null, &error)};
  require_ok(error);
  REQUIRE(id_array != nullptr);
  array_ptr value_array{
    vx_array_new_primitive(PTYPE_F64, values.data(), values.size(), &non_null, &error)};
  require_ok(error);
  REQUIRE(value_array != nullptr);

  std::unique_ptr<vx_struct_column_builder,
                  vx_deleter<vx_struct_column_builder, vx_struct_column_builder_free>>
    builder{vx_struct_column_builder_new(&non_null, 2)};
  REQUIRE(builder != nullptr);
  vx_struct_column_builder_add_field(builder.get(), view_of("id"), id_array.get(), &error);
  require_ok(error);
  vx_struct_column_builder_add_field(builder.get(), view_of("value"), value_array.get(), &error);
  require_ok(error);
  array_ptr table{vx_struct_column_builder_finalize(builder.release(), &error)};
  require_ok(error);
  REQUIRE(table != nullptr);

  // Aborts the sink if a push fails, so no half-written file handle outlives the test.
  std::unique_ptr<vx_array_sink, decltype(&vx_array_sink_abort)> sink{
    vx_cuda_array_sink_open_file_block_rows(
      session, view_of(path), vx_array_dtype(table.get()), kBlockRows, &error),
    vx_array_sink_abort};
  require_ok(error);
  REQUIRE(sink != nullptr);
  vx_array_sink_push(sink.get(), table.get(), &error);
  require_ok(error);
  vx_array_sink_close(sink.release(), &error);
  require_ok(error);
}

}  // namespace

// Cases here are tagged [vortex] only, so [scan] counts stay comparable with builds that
// lack the option.

TEST_CASE("vortex - GPU scan imports into cudf", "[vortex]")
{
  // vx_cuda_session_new binds CUDA device 0.
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  sirius::test::scoped_temp_directory dir;
  auto const path = dir.directory + "/smoke.vortex";

  vx_error* error = nullptr;
  std::unique_ptr<vx_session, decltype(&vx_session_free)> session{vx_cuda_session_new(&error),
                                                                  vx_session_free};
  require_ok(error);
  REQUIRE(session != nullptr);
  write_fixture(session.get(), path);

  arrow_ptr<ArrowDeviceArrayStream> input{new ArrowDeviceArrayStream{}};
  int const rc =
    vx_cuda_scan_path_arrow_device_stream(session.get(), view_of(path), input.get(), &error);
  require_ok(rc, error);

  arrow_ptr<ArrowSchema> schema{new ArrowSchema{}};
  require_stream_ok(input->get_schema(input.get(), schema.get()), *input);

  // Declared before the batches so the batches (and their stream sync) are destroyed first.
  rmm::cuda_stream stream;
  std::vector<std::unique_ptr<cudf::table>> tables;
  std::vector<std::unique_ptr<device_batch>> batches;
  while (true) {
    auto batch = std::make_unique<device_batch>(stream);
    require_stream_ok(input->get_next(input.get(), &batch->value), *input);
    if (batch->value.array.release == nullptr) { break; }
    REQUIRE(batch->value.device_type == ARROW_DEVICE_CUDA);
    REQUIRE(batch->value.device_id == 0);
    // from_arrow_device waits on the batch's sync_event on `stream` before reading it.
    auto view = cudf::from_arrow_device(schema.get(), &batch->value, stream);
    REQUIRE(view->num_columns() == 2);
    tables.push_back(std::make_unique<cudf::table>(*view, stream));
    batches.push_back(std::move(batch));
  }

  REQUIRE(tables.size() > 1);
  std::int64_t next_id = 0;
  for (auto const& table : tables) {
    auto const ids    = table->get_column(0).view();
    auto const values = table->get_column(1).view();
    REQUIRE(ids.type().id() == cudf::type_id::INT64);
    REQUIRE(values.type().id() == cudf::type_id::FLOAT64);
    REQUIRE(ids.null_count() == 0);
    REQUIRE(values.null_count() == 0);
    auto const n         = static_cast<std::size_t>(ids.size());
    auto const host_ids  = download<std::int64_t>(ids.data<std::int64_t>(), n, stream.value());
    auto const host_vals = download<double>(values.data<double>(), n, stream.value());
    for (std::size_t i = 0; i < n; ++i, ++next_id) {
      REQUIRE(host_ids[i] == next_id);
      REQUIRE(host_vals[i] == static_cast<double>(next_id) * kValueStep);
    }
  }
  CHECK(next_id == kRows);
}

TEST_CASE("vortex - scan of a missing file reports a Vortex error", "[vortex]")
{
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{0}};
  sirius::test::scoped_temp_directory dir;
  auto const path = dir.directory + "/missing.vortex";

  vx_error* error = nullptr;
  std::unique_ptr<vx_session, decltype(&vx_session_free)> session{vx_cuda_session_new(&error),
                                                                  vx_session_free};
  require_ok(error);
  REQUIRE(session != nullptr);

  arrow_ptr<ArrowDeviceArrayStream> input{new ArrowDeviceArrayStream{}};
  int const rc =
    vx_cuda_scan_path_arrow_device_stream(session.get(), view_of(path), input.get(), &error);
  std::unique_ptr<vx_error, decltype(&vx_error_free)> owned{error, vx_error_free};
  REQUIRE(rc != 0);
  REQUIRE(owned != nullptr);
  REQUIRE(vx_error_message(owned.get()).len > 0);
  CHECK(vx_error_get_code(owned.get()) == VX_ERROR_CODE_IO);
  // A failed scan leaves the output stream untouched.
  REQUIRE(input->release == nullptr);
}
