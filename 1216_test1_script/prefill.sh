#!/usr/bin/env bash
set -eo pipefail
: "${HY4_P4D4_RUNTIME:?Run this template through start_pd.sh}"
export VLLM_USE_FASTOKENS=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_HOST_IP=172.27.5.136
export HCCL_IF_BASE_PORT=$((48600 + $4 * 100))
exec python3 "$HY4_P4D4_RUNTIME/bin/vllm" serve /mnt/share/z0949185-donotdelete/hy4flash-w4a4-prefill-ceilx-engram-rtg16 \
  --host 172.27.5.136 --port "$2" \
  --tensor-parallel-size "$7" --prefill-context-parallel-size "$8" --pipeline-parallel-size "$9" \
  --data-parallel-size "$3" --data-parallel-size-local 1 \
  --data-parallel-external-lb --data-parallel-rank "$4" \
  --data-parallel-address "$5" --api-server-count 1 --device-ids "$1" \
  --data-parallel-rpc-port "$6" \
  --served-model-name hy4-flash \
  --tool-call-parser hy_v4 \
  --reasoning-parser hy_v4 \
  --enable-auto-tool-choice \
  --enable-hybrid-kv-cache-manager \
  --quantization ascend \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --max-num-seqs 128 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --enable-expert-parallel \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enforce-eager \
  --seed 1024 \
  --compilation-config '{"mode":0,"cudagraph_mode":"NONE"}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":30000,"engine_id":"hy4-p4d4-p-1795082110","kv_connector_extra_config":{"ascend_local_comm_res_path":"/home/z00949185/hy4-flash/ub_endpoints","prefill":{"tp_size":1,"dp_size":4,"pp_size":1},"decode":{"tp_size":1,"dp_size":4},"extra_config":{"hixl_engine":{"options":{"GlobalResourceConfig":{"comm_resource_config.link_priority":"PEER2PEER"}}}}}}' \
  --additional-config '{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"enable_npugraph_ex":false},"enable_flashcomm1":false,"enable_shared_expert_dp":true}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/home/z00949185/hy4-flash/prof/P4D4/prefill", "torch_profiler_with_stack": false}'
