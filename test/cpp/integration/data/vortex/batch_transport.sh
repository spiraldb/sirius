#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Sirius contributors
# Opt-in fixture generation. Never invoked by ordinary builds.
set -euo pipefail
fixture_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vortex_source_dir=${SIRIUS_VORTEX_SOURCE_DIR:?set SIRIUS_VORTEX_SOURCE_DIR to the qualified Vortex checkout}
vortex_source_dir=$(cd -- "$vortex_source_dir" && pwd)
generator_dir=$(mktemp -d)
trap 'rm -rf -- "$generator_dir"' EXIT
cp "$fixture_dir/batch_transport.rs" "$generator_dir/main.rs"
cp "$vortex_source_dir/Cargo.lock" "$generator_dir/Cargo.lock"
cat > "$generator_dir/Cargo.toml" <<MANIFEST
[package]
name = "generate-batch-transport"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "generate-batch-transport"
path = "main.rs"
[dependencies]
vortex = { path = "$vortex_source_dir/vortex", default-features = false, features = ["files"] }
[workspace]
MANIFEST
cargo run --offline --manifest-path "$generator_dir/Cargo.toml" -- "${1:-$fixture_dir}"
