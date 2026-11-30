#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd "$here/../../../.." && pwd -P)
: "${R12_RUST_BIN:?set to the directory containing the Linux 1.95.0 cargo/rustc}"
: "${R12_CMAKE_BIN:?set to the directory containing cmake 4.4.5}"
: "${R12_PROTOC_BIN:?set to the directory containing protoc 30.2}"
: "${CARGO_HOME:?set to an isolated Cargo cache populated from Cargo.lock}"
for d in "$R12_RUST_BIN" "$R12_CMAKE_BIN" "$R12_PROTOC_BIN" "$CARGO_HOME"; do
  [[ $d = /* && -d $d ]] || { echo "Expected absolute directory: $d" >&2; exit 1; }
done
[[ $(uname -sm) == 'Linux x86_64' ]]
export PATH="$R12_RUST_BIN:$R12_CMAKE_BIN:$R12_PROTOC_BIN:$PATH"
export RUSTC="$R12_RUST_BIN/rustc" PROTOC="$R12_PROTOC_BIN/protoc"
export CARGO_HOME CARGO_NET_OFFLINE=true CMAKE_BUILD_PARALLEL_LEVEL=3 PCRE2_SYS_STATIC=1
export CARGO_TARGET_DIR="$root/out/rust"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS VLLM_RS_BUILD_VERSION CARGO_BUILD_TARGET
[[ $("$RUSTC" --version) == 'rustc 1.95.0 (59807616e 2026-04-14)' ]]
[[ $(cargo --version) == 'cargo 1.95.0 (f2d3ce0bd 2026-03-21)' ]]
[[ $(cmake --version | sed -n '1p') == 'cmake version 4.4.5' ]]
[[ $("$PROTOC" --version) == 'libprotoc 30.2' ]]
(cd -- "$root" && sha256sum -c --quiet "$here/rust-r12-source.sha256")
mkdir -p -- "$root/out"
mkdir -- "$CARGO_TARGET_DIR"
cd -- "$root/rust"
# The live build used the same locked inputs with a prewarmed private target.
# A clean build must pass the exact binary hash below before it can be used.
cargo build --release --frozen -j 10 --package vllm-cmd --bin vllm-rs
cd -- "$CARGO_TARGET_DIR/release"
printf '%s  vllm-rs\n' 0f4f79cfde3d57dd5319a69724a4d07622c9b1636e35b676bdf216e896f7a709 | sha256sum -c -
