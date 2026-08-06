#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib.sh"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash scripts/validate_package.sh"
  exit 0
fi
if (($#)); then
  echo "Unexpected arguments: $*" >&2
  exit 2
fi

gsteer_cd_root
python "${GSTEER_ROOT}/scripts/validate_examples.py"
python "${GSTEER_ROOT}/scripts/mock_cached_inference.py"
python "${GSTEER_ROOT}/scripts/evaluate_cached_coverage.py" --primary-threshold 0.55
