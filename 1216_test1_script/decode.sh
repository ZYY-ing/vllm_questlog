#!/usr/bin/env bash
set -eo pipefail
: "${HY4_P4D4_RUNTIME:?Run this template through start_pd.sh}"
export VLLM_USE_FASTOKENS=1
export PYTHONHASHSEED=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_HOST_IP=172.27.5.137
export HCCL_IF_BASE_PORT=$((47600 + $4 * 100))
exec python3 "$HY4_P4D4_RUNTIME/bin/vllm" serve /mnt/share/z0949185-donotdelete/hy4flash-w4a8-ceilx-engram-int8g16 \
  --host 172.27.5.137 --port "$2" \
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
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --max-num-seqs 128 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --enable-expert-parallel \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --quantization ascend --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --seed 1024 \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,16,32,64,128],"max_decode_cudagraph_capture_tokens":512}' \
  --speculative-config '{"method":"dfly","num_speculative_tokens":5}' \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":30100,"engine_id":"hy4-p4d4-d-1795082110","kv_connector_extra_config":{"ascend_local_comm_res_path":"/home/z00949185/hy4-flash/ub_endpoints","prefill":{"tp_size":1,"dp_size":4,"pp_size":1},"decode":{"tp_size":1,"dp_size":4},"extra_config":{"hixl_engine":{"options":{"GlobalResourceConfig":{"comm_resource_config.link_priority":"PEER2PEER"}}}}}}' \
   --additional-config '{"enable_mlapo":false,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_flashcomm1":false,"ascend_compilation_config":{"enable_npugraph_ex":false},"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/mnt/share/z0949185-donotdelete/scripts/P4D8-launch-coor/profiles/decode", "torch_profiler_with_stack": false}' \
  --cudagraph-metrics

