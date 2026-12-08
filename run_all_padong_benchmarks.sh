#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

chmod +x run_b200_sweep.sh
exec ./run_b200_sweep.sh "$@"

