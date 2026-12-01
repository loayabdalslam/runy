#!/usr/bin/env bash
set -euo pipefail

# Build & verify RUNNY v0.5.0 natively on Linux (x86_64 or aarch64)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Running release workspace tests..."
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo test --release

echo "==> Building release binaries (runny & runny-bench)..."
RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}" cargo build --release --bin runny --bin runny-bench

echo "==> Binary version:"
./target/release/runny --version

echo "==> Done! Launch Studio UI with:"
echo "    ./target/release/runny serve --port 8420"
