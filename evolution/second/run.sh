#!/usr/bin/env bash
# Start one finite job, or attach to its persisted Linux-side control directory.
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")/../.."
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python="${RELAY_PYTHON:-build/vision-venv/bin/python}"
cli="${RELAY_COLAB:-$HOME/.local/bin/relay-colab}"
if [[ $# -gt 1 ]];then
    echo 'Usage: evolution/second/run.sh [campaign directory]' >&2
    exit 2
fi
job="${1:-out/v3/run-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! -f "$job/delivery.json" ]];then
    "$python" -B -m unittest evolution.second.tests.test_protocol evolution.second.tests.test_continuation \
        evolution.second.tests.test_review evolution.second.tests.test_replay evolution.second.audit.test_contract evolution.second.sampling.test_encode_profile \
        evolution.second.tests.test_focus evolution.second.learner.test_joint \
        evolution.second.bridge.test_targets evolution.second.mechanics.test_mechanisms
    "$python" -B -m evolution.second.bridge.verify
    if [[ -z "${RELAY_PARENT+x}" ]];then
        if [[ -f out/v3/campaign02/release/delivery-audit.json && -f out/v3/campaign02/verified.json ]]; then
            RELAY_PARENT=out/v3/campaign02
        elif [[ -f out/v2/campaign01/archive/run/results.json ]]; then
            RELAY_PARENT=out/v2/campaign01
        fi
    fi
    options=(--minimum "${RELAY_MIN_ILVL:-300}")
    if [[ -n "${RELAY_PARENT:-}" ]];then
        options+=(--parent "$RELAY_PARENT")
    fi
    if [[ -n "${RELAY_PACK:-}" ]];then
        options+=(--pack "$RELAY_PACK")
    fi
    "$python" -Bu -m evolution.second.ops.bundle "$job" "${options[@]}"
fi
if [[ "${RELAY_PREPARE_ONLY:-0}" == 1 ]]; then
    echo "Prepared $job"
    exit 0
fi
"$python" -Bu -m evolution.second.ops.cloud "$job" run --cli "$cli"
if [[ -f "$job/archive/run/results.json" ]]; then
    render=()
    if [[ -x build/reset-browser/webkit ]]; then
        render+=(--webkit)
    fi
    "$python" -Bu -m evolution.second.finish "$job" "${render[@]}"
fi
