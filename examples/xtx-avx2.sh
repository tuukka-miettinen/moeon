#!/bin/sh
# Launch from the repository root with a release build, MXFP4_MOE model
# and an optional matching MTP head. All settings apply to this process.
set -eu

export MOEON_SPARSE_EXPERTS=${MOEON_SPARSE_EXPERTS:-1}
export MOEON_CPU_WORKERS=${MOEON_CPU_WORKERS:-8}
export MOEON_CPU_SHARE=${MOEON_CPU_SHARE:-62}
export MOEON_DECODE_CPU_SHARE=${MOEON_DECODE_CPU_SHARE:-auto}
export MOEON_PREFILL_CPU_ROWS=${MOEON_PREFILL_CPU_ROWS:-384}
export MOEON_DECODE_CACHE=${MOEON_DECODE_CACHE:-1}
export MOEON_MTP_VOCAB=${MOEON_MTP_VOCAB:-65536}
export MOEON_MTP_ADAPTIVE=${MOEON_MTP_ADAPTIVE:-1}
export MOEON_TOOL_DRAFT=${MOEON_TOOL_DRAFT:-1}
export MOEON_BLOCKING_SYNC=${MOEON_BLOCKING_SYNC:-1}
export MOEON_CPU_PACING=${MOEON_CPU_PACING:-1}

if [ "${1:-}" = bench ]; then
    shift
    exec "${MOEON_BIN:-target/release/moeon}" bench nemochonk \
        --batch "${MOEON_BATCH:-4096}" --hot "${MOEON_HOT:-176}" "$@"
fi

# Service managers can select the same prompt without changing ExecStart.
command=serve
if [ "${1:-}" = vibe ]; then
    shift
    command=vibe
elif [ "${MOEON_VIBE:-0}" = 1 ]; then
    command=vibe
fi

exec "${MOEON_BIN:-target/release/moeon}" "$command" \
    --batch "${MOEON_BATCH:-4096}" --hot "${MOEON_HOT:-176}" \
    --cache-mib "${MOEON_CACHE_MIB:-512}" "$@"
