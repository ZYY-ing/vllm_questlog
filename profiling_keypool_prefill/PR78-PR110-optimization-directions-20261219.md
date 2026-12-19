# HY4-Flash KeyPool / PoolKeyIndexer 后续优化（2026-12-19）

## 1. 当前性能和代码版本

36 号机 Ascend950DT，4–7 卡，DP4 TP1 纯 Prefill，max-num-batched-tokens=4096。基线 vLLM v0.35.0 `4cc0dd4c`、vLLM-Ascend main `c7194d2e`。接入版使用 FlashInfer-Ascend PR #78 `1c5f9239` 与 PR #110 `3053efe5`，合并提交 `dde41fdd`。HY4 适配位于 [vLLM-Ascend 分支](https://github.com/ZYY-ing/vllm-ascend/tree/codex/hy4-flashinfer-keypool-pki)（`29abc1e5`）。

[两组完整已解析 profiling（每组 12 个 rank）](https://github.com/ZYY-ing/vllm_questlog/releases/tag/hy4-fi78-fi110-prefill-20261218)。每个 case 测两轮，第二轮采集 1 秒。以下使用四卡采样的相近 Q/K shape，单位 μs。K 表示压缩池数，每池含 4 个 token；基线与接入版的 K 相邻，来自独立在线采样。

| Case | Q | K 基线 → 接入 | 基线 QLI 单算子 | 基线 QLI+Mask+Sort+Expand | FiPoolKeyIndexer | 完整路径耗时降低 |
|---|---:|---:|---:|---:|---:|---:|
| 16K 0% | 2048 | 1023→1024 | 132.37 | 190.91 | 52.47 | 72.51% |
| 16K 0% | 4096 | 2047→2048 | 148.49 | 248.66 | 131.78 | 47.00% |
| 16K 0% | 4096 | 3071→3072 | 231.07 | 331.28 | 186.44 | 43.72% |
| 16K 0% | 4096 | 4095→4096 | 258.13 | 358.54 | 234.85 | 34.50% |
| 128K 90% | 4096 | 31247→31248 | 1575.79 | 1677.36 | 1650.17 | 1.62% |
| 128K 90% | 4096 | 32479→32480 | 1577.83 | 1677.02 | 1590.71 | 5.15% |
| 130K 96% | 4096 | 33071→33072 | 1703.37 | 1805.22 | 1644.18 | 8.92% |

| Case | 基线完整 KeyPool 路径（含 Cast、投影、池化、RMS 统计） | 接入 FiKeyPool 本体 | 接入完整路径 | 耗时降低 |
|---|---:|---:|---:|---:|
| 130K 96% | 44.14 | 27.87 | 39.49 | 10.53% |
| 128K 90% | 44.44 | 27.79 | 39.51 | 11.11% |
| 16K 0% | 44.52 | 27.86 | 39.63 | 10.99% |

两个算子的进一步优化应优先关注 PKI 的长 KV 评分与归并，以及前置 FP8 数据准备。长 KV 扫描的 K 池数较短 KV 增加约 16 倍，融合后处理节省的固定开销被 Q×K 评分和 TopK 时间稀释。

## 2. PKI 优化方向

### 2.1 硬件计数器定位

| Q | K | FiPoolKeyIndexer μs | AIC MAC | AIC MTE2 | AIC Fixpipe | AIV Vector |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 2048 | 131.78 | 33.89% | 37.29% | 40.01% | 68.28% |
| 4096 | 3072 | 186.44 | 40.18% | 45.79% | 47.63% | 72.46% |
| 4096 | 4096 | 234.85 | 43.77% | 50.11% | 52.03% | 74.92% |
| 4096 | 33072 | 1644.18 | 53.37% | 61.51% | 62.79% | 83.96% |

K=33072 的 AIC MAC/MTE2/FIXPIPE 时间分别为 877.22/1010.90/1031.88 μs，AIV Vector 1344.43 μs，AIV Scalar 400.91 μs。不同流水计数可重叠，时间不能直接相加。相近 K 的基线 QLI AIV MTE3 为 695.83 μs，PKI 降至 13.36 μs，已显著减少中间结果出 GM。长 KV 仍应重点排查 Vector 评分及选择、Cube 到 Vector 搬运、核间同步。

### 2.2 P0：融合 Q/K FP8 准备（vLLM-Ascend 侧）

`attention.py::pack_c8_li_rows()` 使用 Abs/Amax/Cast/ClampMin/Div/Log2/Ceil/Exp2/Cast/Div/Cast 等多个 kernel 计算 per-row power-of-two scale 及 E4M3 payload。DP0 130K 实测同一次 PKI 前，K=33264 的准备 74.907 μs、Q=4096 的准备 93.577 μs，合计 168.484 μs。

- 先评估复用 `encode_indexpool_fp8.py::_pack_c8_queries`，用单次 Triton kernel 完成 scale 和 payload 写入。固定 BF16 输入、FP8 E4M3 编码及 power-of-two scale，核对量化边界。
- 更长期可让上游已有的 Hadamard/RoPE/FP8 编码直接产生 PKI 所需 payload+scale，减少反量化到 BF16 再重建 FP8 的中间数据流。需要兼容当前缓存语义、P/D KV 传输以及其他 Indexer 路径。

原始证据位于接入版 130K case DP0 的 `ASCEND_PROFILER_OUTPUT/kernel_details.csv`，Task ID 1422998–1423019，随后的 FiPoolKeyIndexer Task ID 1423020。

### 2.3 P1：扩大 Q tile、提高 K 复用（FlashInfer AscendC）

`pool_key_indexer.cpp` / `pool_key_indexer_general.h` 当前使用 8 行 Q 计算组，K tile 为 128 个池。长 KV 路径多次读 K tile 并进行 Cube→Vector handoff。

- 比较 Q tile=8/16/32，增加 K tile 在 L1 中的复用，评估 GM→L1、Cube→Vector 搬运和双缓冲流水，明确 UB/L1 容量限制。
- 分别测量 Score128、Quantile、SelectStable 和 Carry511 的耗时，针对 Vector 高占比及 FIXPIPE/MTE2 进行调优；比较分阶段计数、等待及整体 kernel 时间。

### 2.4 P1：优化 Streaming TopK 和归并

`pool_key_indexer_metadata.cpp` 的单请求 Prefill 已分为 Compact（历史池≤6144）、Wide（≤9216）与 Streaming（>9216）。Streaming 使用 9216 池窗口及 Carry511，约 33K 池需要约四个窗口。

- 扫描不同窗口大小、Score128 与选择流程的流水，以及局部 TopK 与全局候选合并的重复访问。
- 保持完整 K 扫描、BF16 分数舍入、稳定同分池号顺序、因果 mask、当前组保留及 -1 padding 的语义。
- 扩大窗口前检查 UB 中同时存活的 score、scale、dot、局部候选和全局候选缓冲。

### 2.5 P2：Q/K 双维调度

已有末波动态 K 分片。Q=4096 时，共 512 个 8 行计算组，在 32 个 core group 上整除，尾波 spare=0。少 Q、长 K 及不满尾波的 shape 更适合继续调优 split-K。

满载 Q4096 的 K 分片应与更大的 Q tile、精确全局 TopK 归并配套评估，比较核利用率和归并开销。建议同时覆盖 Q=1/7/11/15/16/17/603/4096 与 K=1024/2048/4096/6144/9216/16384/32768/65536。

## 3. KeyPool 优化方向

### 3.1 #110 无缓存路径已经启用

`vllm_ascend/ops/hy4_keypool.py:20–33` 的 `pool_complete_groups()` 省略 `state_cache`、`start_pos`、`cache_block_table`，#110 的 `key_pool/operator.py:83–88` 默认三者为 None。Host `key_pool_tiling.cpp:867–873` 进入 `TileNoCache()`，设置 workspace=0，并跳过缓存分支的 BATCH_MODE_SCHEDULE。HY4 继续在模型侧组装跨 chunk 的完整池并写入 pooled key 缓存。

接入版 130K DP0 kernel_details.csv 中 FiKeyPool 一条实测为 45.760 μs，Input Shapes `1,4096,128;128,128;128,128;4,128;;;;;;;`，后三个缓存参数及其他可选参数均无 shape，输出 `1,1024,128`。四卡同 shape 的 FiKeyPool 平均 27.87 μs、最大 48.13 μs，对比 #25528 旧缓存路径平均 111.31 μs、最大 2331.51 μs。当前采样中毫秒级长尾消失，与调度分支变化一致；跨 Stream 等待的精确因果需要固定并发负载对照。

### 3.2 P1：融合 RMSNorm 与后续编码

#110 无缓存接口已经支持 `rms_norm_weight`，可以消除 `_index_pool_mean_square` 和 Rsqrt，130K 合计约 6.68 μs。当前使用 FP32 pooled key、inverse norm，然后执行 RoPE 及 FP8 编码。传 RMS 权重后 #110 输出 BF16，需要核对提前舍入对 RoPE、FP8 scale/payload 的影响。必要时扩展 FP32 normalized 输出或将 RMSNorm/RoPE/FP8 编码一并融合。

### 3.3 P2：两次 FP32 投影和 Cast

`no_cache.h::Project` 按 16 行（4 个池）tile，Key、Gate 权重各加载一次 L1，循环中两次 Mmad、两次 Fixpipe 及跨核同步。比较预拼权重为 [256,128] 的宽 N GEMM、增加 ROWS、双缓冲和 FP32 投影中的搬运开销。验证 FP32 累加与现有 HF32 设置。

前置 BF16→FP32 Cast 约 4.94 μs，可评估在内核中完成类型转换，减少 FP32 中间张量 GM 往返。核数策略需同时验证 Engram 并行时 FiKeyPool P99、最大耗时及全网性能。

## 4. 整网收益估算

HY4 42 层包含 12 个 Sparse Attention 层。假设相同 4096-token step 的关键路径完全受设备时间改善影响，130K 等效基线 step 约 322 ms。

| 优化假设 | 每 step 节省 | 理想 QPS 增量 |
|---|---:|---:|
| 长 KV PKI 1644 μs 再下降 10% ×12 层 | 1.97 ms | 约 0.62% |
| Q/K 准备 168 μs 节省一半 ×12 层 | 1.01 ms | 约 0.32% |
| FiKeyPool RMS 统计 6.68 μs ×12 层 | 0.080 ms | 约 0.025% |

上述为假设估算，真实收益需要比较相同请求和调度步的关键路径、QPS 与 TTFT。三组实测未采集 profiling 的 QPS 分别提升 1.60%、0.84%、0.62%。

Decode 的后续方向是索引转换、padding mask、`_gather_paged_field`、`_prepare_c8_candidates` 等中间数据流。历史 decode trace 的 Gather 94.241 μs，直接分页访问 KV 的 QSFA 需要支持真实页表和物理行跨度，需单独评测。

## 5. 精度风险与验收矩阵

- #110 随机 FP32 池化数据的最大绝对误差约 2.1×10^-7（128/512/1024 个池）。下一步捕获真实模型输入，比较 RMSNorm/RoPE 后的 E4M3 payload、scale 和 P/D cache 传输前后内容。
- #78 PKI 对相同 FP8 QLI 输入的上述 10 组 shape，候选集合召回均为 100%，因果范围、有效 token 数以及当前组保留通过核对。生产路径取消 16-token 分块、512 行宽分派限制后，原 BF16/FP32 fallback 也切换为 FP8 PKI。随机长 KV 的 11/15 行尾块，对原 FP32 评分的平均候选召回分别为 95.86%/95.56%，存在已观测的语义差异。
- 如需保持原高精度 fallback 语义并消除碎片算子，评估 PKI 新增 BF16/FP32 评分内核或精确候选重排路径；仅对近似 TopK 候选重打分需证明遗漏边界，否则只能得到近似结果。当前 #78 的公开绑定仅支持 FP8 Q/K。
- 建议对照 KeyPool、PKI 及分派策略分别开启，固定同一模型/代码/服务及请求 seed，覆盖短、长上下文和非 16 对齐尾块，比较逐层候选集合、logprob、greedy token、GPQA 最终答案。
- 36 的 8 卡 4P4D 全量 GPQA Diamond 三轮均完成，594/594 请求成功，无输出长度截断。P 为 4–7 卡 W4A4，D 为 0–3 卡 W4A8，C16，temperature=0.9，max_out_len=131072。三轮原始 AISBench 判分为 174/180/179（87.88%/90.91%/90.40%），按同一选项提取函数对最终 `content` 评分为 180/181/178（90.91%/91.41%/89.90%），共 539/594（90.74%）。历史三轮最终答案 178/179/182（同为 539/594），目前未观察到整体精度下降。历史使用 seed=1024，本轮配置未指定 seed，因此仍需固定 seed 的算子消融来归因。唯一输入超过 2048 tokens 的题 ID 127 三轮最终内容均正确。KeyPool 会聚合 batch 内完整池，即使单题输入较短也可能触发，pooled key 随后传入 Decode 缓存；这一路径及长 KV 尾块精度仍需单独验证。
- 原始控制与汇总日志目录为 `/home/z00949185/hy4-flash/scripts/P4D4-lauch-coor_newpaser/runs/keypool-fi110-p4d4-gpqa-20261219/`（`gpqa.log`、`gpqa-summary.json`）。各轮原始结果与输出位于 `/home/z00949185/hy4-flash/scripts/P4D4/runs/gpqa-fi110-p4d4-20261219-r{1,2,3}/` 的 `aisbench-native.log` 与 `outputs/*/results/*/GPQA_diamond.json`、`outputs/*/predictions/*/GPQA_diamond.jsonl`。

## 6. 复核路径

在 [Release](https://github.com/ZYY-ing/vllm_questlog/releases/tag/hy4-fi78-fi110-prefill-20261218) 下载基线与接入版压缩包。按各 case 与 DP rank 进入 `ASCEND_PROFILER_OUTPUT`。

- `kernel_details.csv` 使用 Name、Input Shapes、Duration(us)、Task ID、Stream ID、aicore_time(us)、aic_mac_ratio、aic_mte2_ratio、aic_fixpipe_ratio、aiv_vec_ratio、aiv_mte3_time(us)。
- `op_statistic.csv` 用于全 shape 的单算子平均值；同 Q/K 分桶及融合路径应回到 kernel_details.csv。
- `trace_view.json` 用于确认 Engram overlap、设备任务及关键路径。
- [2026-12-17 旧缓存路径 KeyPool 长尾分析](README.md)。

