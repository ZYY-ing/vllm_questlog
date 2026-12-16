#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"

repo=/home/z00949185/hy4-flash/code/vllm-ascend-maind69e5b2-pr25730-1d82b5d
export HY4_P4D4_RUNTIME=/home/z00949185/hy4-flash/code/vllm-ascend-maind69e5b2/.git/hy4-deploy/P4D4
b=/home/z00949185/hy4-flash
dep="$b/code/vllm-ascend-three-pr-gpqa-20261215/.git/hy4-deploy"
old="$b/code/vllm-ascend-main92f-pr26311-2925039-p4d8"
export HY4_P4D4_ASCEND_SOURCE="$repo" HY4_P4D4_VLLM_SOURCE="$dep/upstream-ebf0f0c"
export HY4_P4D4_SPLIT_PR=1 VLLM_VERSION=0.35.0.dev0 VLLM_ENGINE_READY_TIMEOUT_S=2400
source "$HY4_P4D4_RUNTIME/env.sh"
source "$b/code/vllm-ascend-pr24524-cann-baseline/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
source "$old/.git/hy4-build/runtime-stage/packages/vendors/hy4_pr26311_d8_ascend_transformer/bin/set_env.bash"
export PYTHONPATH="$dep/python-deps:$PYTHONPATH"

python3 ./launch_online_dp.py --template ./prefill.sh \
    --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
    --dp-address 127.0.0.1 --dp-rpc-port 15644 --vllm-start-port 8100 \
    --tp-size 1 --pcp-size 1 --pp-size 1 &
prefill_pid=$!
python3 ./launch_online_dp.py --template ./decode.sh \
    --dp-size 4 --dp-size-local 4 --dp-rank-start 0 \
    --dp-address 127.0.0.1 --dp-rpc-port 15645 --vllm-start-port 8200 \
    --tp-size 1 --pcp-size 1 --pp-size 1 &
decode_pid=$!

cleanup() {
    kill "$prefill_pid" "$decode_pid" 2>/dev/null || true
    wait "$prefill_pid" "$decode_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
wait -n "$prefill_pid" "$decode_pid"
