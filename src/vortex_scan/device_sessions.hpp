/*
 * Copyright 2026, Sirius Contributors.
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

#include <cucascade/memory/common.hpp>
#include <duckdb/common/exception.hpp>

#include <map>
#include <memory>

namespace vortex {
class Session;
}

namespace sirius::vortex_scan {

using device_sessions = std::map<int, std::shared_ptr<const ::vortex::Session>>;

// The task's memory-space identity is authoritative. Never choose an entry by position or
// implicitly initialize CUDA when the configured device has no session.
inline std::shared_ptr<const ::vortex::Session> select_device_session(
  device_sessions const& sessions, cucascade::memory::Tier tier, int device_id)
{
  if (tier != cucascade::memory::Tier::GPU || device_id < 0) {
    throw duckdb::NotImplementedException("Vortex scan requires a valid GPU memory space");
  }
  auto const found = sessions.find(device_id);
  if (found == sessions.end() || !found->second) {
    throw duckdb::NotImplementedException("Vortex CUDA session unavailable for device %d",
                                          device_id);
  }
  return found->second;
}

}  // namespace sirius::vortex_scan
