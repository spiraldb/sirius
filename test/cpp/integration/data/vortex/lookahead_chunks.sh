#!/usr/bin/env bash
# Run via pixi run bash; generation is never part of the ordinary build.
set -euo pipefail
fixture_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vortex_source_dir=${SIRIUS_VORTEX_SOURCE_DIR:?set SIRIUS_VORTEX_SOURCE_DIR to the Vortex checkout}
vortex_source_dir=$(cd -- "$vortex_source_dir" && pwd)
generator_dir=$(mktemp -d)
trap 'rm -rf -- "$generator_dir"' EXIT
mkdir "$generator_dir/vortex" "$generator_dir/generator"
git -C "$vortex_source_dir" archive HEAD | tar -x -C "$generator_dir/vortex"
cp "$fixture_dir/lookahead_chunks.rs" "$generator_dir/generator/main.rs"
cp "$generator_dir/vortex/Cargo.lock" "$generator_dir/generator/Cargo.lock"
cat > "$generator_dir/generator/Cargo.toml" <<EOF
[package]
name = "generate-lookahead-chunks"
version = "0.1.0"
edition = "2024"
[[bin]]
name = "generate-lookahead-chunks"
path = "main.rs"
[dependencies]
vortex = { path = "$generator_dir/vortex/vortex", default-features = false, features = ["files"] }
[workspace]
EOF
cargo run --release --manifest-path "$generator_dir/generator/Cargo.toml" -- "$fixture_dir"
