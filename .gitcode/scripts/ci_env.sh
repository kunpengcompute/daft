#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export UV_INDEX_URL="${UV_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"
export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-${UV_INDEX_URL}}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/opt/uv-cache}"
export UV_HTTP_TIMEOUT=600
export UV_HTTP_RETRIES=5
export UV_PYTHON_DOWNLOADS=never

export RUSTUP_HOME="${RUSTUP_HOME:-/usr/local/rustup}"
export CARGO_HOME="${CARGO_HOME:-/usr/local/cargo}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/opt/daft-target-cache}"
export CARGO_NET_RETRY=5
export PATH="/usr/local/cargo/bin:/root/.local/bin:/root/.bun/bin:${PATH}"

export PYTHON_VERSION="${PYTHON_VERSION:-python3}"
export DAFT_VENV="${DAFT_VENV:-/opt/daft-venv}"
export PYO3_PYTHON="${REPO_ROOT}/.venv/bin/python"
export DAFT_DASHBOARD_SKIP_BUILD=1
export DAFT_ANALYTICS_ENABLED=0
export DAFT_PROGRESS_BAR=0
export RUST_BACKTRACE="${RUST_BACKTRACE:-1}"
export HF_HUB_DISABLE_XET=1

ulimit -n 65535 2>/dev/null || echo "WARN: ulimit -n 65535 failed (hard limit: $(ulimit -Hn))"

if [ ! -e .venv ] && [ -d "${DAFT_VENV}" ]; then
    ln -sfn "${DAFT_VENV}" .venv
fi

echo "repo: ${REPO_ROOT} ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "python: $(python3 --version 2>&1) | rustc: $(rustc --version) | uv: $(uv --version)"
echo "ulimit -n: $(ulimit -Sn) | cargo target: ${CARGO_TARGET_DIR}"
