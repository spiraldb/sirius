#!/usr/bin/env bash
# Build the Rust generator outside either repository; no fixture generation runs at build time.
set -euo pipefail

fixture_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
vortex_source_dir=${SIRIUS_VORTEX_SOURCE_DIR:-$fixture_dir/../../../../../third_party/vortex}
vortex_source_dir=$(cd -- "$vortex_source_dir" && pwd)
generator_dir=$(mktemp -d)
trap 'rm -rf -- "$generator_dir"' EXIT
mkdir "$generator_dir/vortex"
git -C "$vortex_source_dir" archive HEAD | tar -x -C "$generator_dir/vortex"
mkdir "$generator_dir/generator"
generator_project="$generator_dir/generator"
cp "$fixture_dir/generate_fixtures.rs" "$generator_project/main.rs"
cp "$generator_dir/vortex/Cargo.lock" "$generator_project/Cargo.lock"
cat > "$generator_project/Cargo.toml" <<EOF
[package]
name = "generate-fixtures"
version = "0.1.0"
edition = "2024"

[[bin]]
name = "generate-fixtures"
path = "main.rs"

[dependencies]
vortex = { path = "$generator_dir/vortex/vortex", default-features = false, features = ["files", "tokio"] }
tokio = { version = "1.52", features = ["rt-multi-thread", "macros"] }

[workspace]
EOF
cargo run --release --manifest-path "$generator_project/Cargo.toml" -- "$fixture_dir"
