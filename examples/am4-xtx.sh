#!/bin/sh
# AM4 / DDR4 with a dedicated 24 GiB RX 7900 XTX. See docs/performance.md.
set -eu

export MOEON_CPU_WORKERS=${MOEON_CPU_WORKERS:-am4}
export MOEON_CPU_TARGET_C=${MOEON_CPU_TARGET_C:-85}
export MOEON_BUSY_CACHE=${MOEON_BUSY_CACHE:-1}
export MOEON_LONG_PREFILL_CPU_ROWS=${MOEON_LONG_PREFILL_CPU_ROWS:-${MOEON_PREFILL_CPU_ROWS:-384}}
export MOEON_BATCH=${MOEON_BATCH:-16384}
export MOEON_HOT=${MOEON_HOT:-174}

exec sh "$(dirname "$0")/xtx-avx2.sh" "$@"
