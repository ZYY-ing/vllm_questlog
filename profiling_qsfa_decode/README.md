# HY4 Decode QSFA 新 CANN 覆盖率、Trace 分析及优化方案

## 1. 测试范围与结论

本报告对应 2026-12-16 在 37 号机采集的 4P8D 纯 Decode C64 profiling，运行目录 `main394f8c7-pr25730-pr26311-4p8d-dfly`。vLLM-Ascend 为当时 main394f8c7 叠加 PR #25730 和 #26311 的部署源码快照，vLLM 部署提交为 `1be46e696af10f94b90ed2a71126dc36a5824e3d`。本次结论依据该次部署的实际代码、模型配置和 8 卡设备 trace。

- P 权重：`hy4flash-w4a4-prefill-ceilx-engram-rtg16`，D 权重：`hy4flash-w4a8-ceilx-engram-int8g16`。
- 输入 133120、输出 1024、256 请求、并发 64、prefix cache repeat rate 1、seed 1024、AISBench DP 参数 16。
- D 侧 8 rank，FP8 KV Cache，FP8 Indexer KV，FULL_DECODE_ONLY 图，DFly `num_speculative_tokens=5`。
- Profiling 窗口约 2.43 秒，每 rank 8 个运行请求，窗口内无新请求进入。每次 attention 图形状为 48 个实际图 Query 槽位（8 请求 × 6 槽位，包含可能的 padding）。
- 新算子覆盖了主模型 12 层稀疏 attention 的全部采样调用。主模型 30 层 SWA 和 DFly 草稿模型 5 层 attention 仍调用旧 CANN V2。因此总体调用次数覆盖率为 25.53%，QSFA 累计设备 kernel 耗时覆盖率为 28.64%。

## 2. Trace 实测结果

| 模块 | 使用的设备算子 | Query / KV / indices 形状 | 次数（8卡） | 次数占比 | 单次耗时中位数 | 累计耗时 | QSFA 时间占比 |
|---|---|---|---:|---:|---:|---:|---:|
| 主模型 SWA | KvQuantSparseFlashAttentionV2 | [48,1,64,576] / [48,512,1,656] / [48,1,1,512] | 7,680 | 63.83% | 35.994 µs | 276.916 ms | 42.71% |
| 主模型 IndexPool 稀疏 attention | Hy4KvQuantSparseFlashAttention | [48,1,32,576] / [48,2048,1,656] / [48,1,1,2048] | 3,072 | 25.53% | 60.351 µs | 185.679 ms | 28.64% |
| DFly 草稿 attention | KvQuantSparseFlashAttentionV2 | [48,1,32,576] / [264,64,1,656] / [48,1,1,2054] | 1,280 | 10.64% | 145.070 µs | 185.781 ms | 28.65% |
| 合计 | | | 12,032 | 100% | | 648.377 ms | 100% |

这三类形状在 8 个 rank 上重复一致。实际权重配置中 `text_config.num_hidden_layers=42`，SWA 30 层、稀疏 attention 12 层，DFly 草稿模型 5 层。按每 rank 32 轮等效完整 attention 层调用核算：

- SWA：30 × 32 × 8 = 7,680。
- 主模型稀疏 attention：12 × 32 × 8 = 3,072。
- 草稿 attention：5 × 32 × 8 = 1,280。

以上是对设备侧事件的归因和次数交叉核对。32 轮并不代表生成 32 个输出 token，DFly 每轮接受的 token 数取决于验证结果。

8 卡全部 kernel 的累计 Duration 为 9,406.160 ms，QSFA 为其中的 6.89%；旧 SWA + 旧 DFly QSFA 占全部 kernel 累计 Duration 的 4.92%。累计 Duration 统计会包含并行 stream 与多卡叠加，不能直接转换为端到端延迟或吞吐收益。当前 trace 只有候选服务的耗时，尚没有这两条路径替换后同形状的对照实测。

## 3. Decode 每一轮中三类 QSFA 的实际步骤

### 3.1 主模型滑窗 SWA（64 头、512 候选）

SWA 也是一种局部稀疏连接方式。对于 Query 位置 p，只允许读取逻辑位置 [max(0,p-511), p] 的 KV；远处的历史不进入 attention。512 是每个 Query 最多参与 QK / Softmax / PV 计算的 KV token 数。短上下文的有效候选少于 512，其余索引是 -1 或通过有效长度屏蔽。它不是 512 个请求，也不是 IndexPool 打分选出的 512 个随机历史位置。

QSFA 接受显式候选索引，有量化 KV 解码及 sparse attention 计算能力。因此即使 SWA 的可见区域内部连续且稠密，也可以用 QSFA 表达整段历史中的局部可见子集。本部署正是复用了带 learnable sink 的 CANN QSFA V2 算子实现 SWA。

实际步骤：

1. Decode 图完成投影、归一化、RoPE、吸收态 Q 及 KV 更新后，进入主模型 `_forward_decode_graph`。
2. 层没有 IndexPool（`layer.indexer is None`），64 个 local heads，window=512，FP8 Cache，DFly 每请求 6 个 Query。
3. 由 Query 的逻辑位置构造 512 个窗口候选，按 block table 从缓存 gather 为逐 Query 的连续 packed C8 KV。
4. `attend_compact_c8` 把每个验证槽位重排为一个等效 batch，传入 Q [48,1,64,576]、KV [48,512,1,656]、indices [48,1,1,512]、有效长度及 64 个 sink。
5. 因 head=64、K=512 不满足新算子条件，公共分发入口执行旧 CANN V2。随后执行 value projection（head_bmm）及输出。

此路径的候选规则非常简单，连续的 6 个窗口最多共享 517 条历史物理位置（512+6-1）。当前 trace 的 KV 却是 48×512 条，后续可以评估跨同请求的窗口复用，从源头减少重复 gather 和预解码。

### 3.2 主模型 IndexPool 稀疏 attention（32 头、2048 候选）

用于长历史信息选择。主模型先生成 Indexer Query / 权重，更新增量 IndexPool，再按分页索引池对历史分组打分并选择候选，展开候选 token，执行 gather。权重配置 `compressed_indexer_compress_ratio=4`、`compressed_indexer_group_topk=512`、`compressed_indexer_candidate_topk=2048`；这与最终候选张量宽度 2048 对应。

`batch_sparse` 分支取出被选中的 packed KV，`_compact_c8_context` / `attend_compact_c8` 将其整理为 [48,2048,1,656]，并将 [48,32,576] 的 Query 转为 [48,1,32,576]。注意这里 IndexPool 本身可能是分页的，但交给 QSFA 的 KV 已经是连续 BSND，因此命中新 CANN。

2048 是候选槽位上限，存在 -1 空洞时不能简单将有效项计数作为连续截断位置，否则可能丢掉空洞之后的合法候选。当前适配保留索引空洞，完全空 Query 的输出仍清零，并保留 learnable sink。QSFA 负责选定候选后的 attention；IndexPool 选择、KV gather、归一化及前后的投影都是外部步骤。

### 3.3 DFly 草稿模型 attention（32 头、分页 KV、2054 候选）

这一类发生在 DFly 草稿生成 forward，由 `DFlyAttention` 执行。与主模型对 6 槽位的验证 attention 分属两个阶段。配置为：

- `dfly_num_hidden_layers=5`。
- `dfly_target_index_layer` 与 `dfly_target_kv_layers` 均为 [25,29,33,37,41]。
- `dfly_target_index_topk=2048`，`dfly_context_local_window=null`。
- `draft.query_width=num_speculative_tokens+1=6`。

草稿模型复用对应主模型层的历史候选索引与 KV，并将本轮自身生成的局部 KV 拼到历史后方。CPU/Python 侧 metadata 分配的候选宽度为：

```text
target_index_topk + (context_local_window or 0) + draft.query_width
= 2048 + 0 + 6 = 2054
```

这里的 2054 是每个 Query 的索引容量；草稿位置按因果可见性仅看到相应前缀，-1 和有效长度保留该限制。直接裁掉最后 6 槽会改变模型语义。

#### 什么是分页 KV

分页（PA_BSND）将 KV 的 token 维划成固定大小的块。按逻辑位置找 KV 时，先查 block table 得到实际物理块，再用块内 offset 定位。逻辑上连续的 token 不必在物理内存中连续。

本路径还有一个关键细节：设备 trace 的 PA_BSND 输入是草稿 attention **自己构建的临时分页 staging buffer**，来自 gather 后的共享历史加本轮草稿 KV。它并非直接把整个原始 128K 历史缓存传给 QSFA。

`_forward_c8_shared_history` 对每个请求只 gather 一份共同历史，拼接 6 条草稿 KV；`compact_draft_c8_rows` 对最后一个 Query 的有效候选进行压紧，并给 6 个 Query 构造各自的因果前缀和有效长度。`draft_c8_attention` 将这份 staging buffer 按 64 token/块分页。同请求的 6 个 Query 通过 block table 共用这 33 块物理行。

```text
每请求候选容量 2054
ceil(2054 / 64) = 33 块
每请求分配长度 = 33 × 64 = 2112，58 条物理 padding
8 请求 × 33 块 = 264 块
KV = [264,64,1,656]，block_table = [48,33]
Q = [48,1,32,576]，indices = [48,1,1,2054]
```

因此虽然 Query head=32，实际 KV 是 PA_BSND、候选宽度 2054、附带 block_table，三项均超出当前新 CANN 条件。最终走旧 CANN V2。分页共享能避免为了适配 BSND 将 6 个 Query 共用的历史重复物化 6 次。

## 4. 新 CANN 的真实分发条件

公共入口位于 `vllm_ascend/ops/triton/hy_v4_flash/mla_utils.py` 的 `c8_sparse_attention` / `_use_hy4_qsfa`，调用仓内自定义算子 `torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention`。不满足条件时继续使用原有带 sink 的 CANN V2。

| 条件 | 新 CANN 支持范围 |
|---|---|
| 硬件、dtype | Ascend A5/is_950，NPU BF16 Q，FP8 E4M3FN packed KV，INT32 indices，FP32 sink |
| Query | 4D BSND，第 3/4 维为 32,576（512 MLA latent + 64 RoPE） |
| KV | 4D BSND，第 3/4 维为 1,656（512 FP8 latent 字节 + 128 BF16 RoPE 字节 + 16 scale 字节）；与 Q 同 batch |
| 索引及 sink | indices [B,Sq,1,2048]；sink [32]，存在且按 head |
| layout | query/KV 均 BSND；sparse_block_size=1；没有 block_table、没有 actual_seq_lengths_query |
| Decode | 1≤B≤768；Sq=1；KV 序列维=2048；提供 INT32 actual_seq_lengths_kv [B] |
| Prefill | B=1；512≤Sq≤8192；2048≤Sk≤INT32_MAX；未提供 actual_seq_lengths_kv |

这次开启 DFly，每 rank 8×6=48 个验证槽分别展成一个 BSND batch。故主模型稀疏路径实际 Sq=1、B=48，满足 Decode 条件。以上也在 csrc 的 host tiling 中对关键形状进行约束；未完成 kernel 实现与数值验证前，仅放宽 Python 或 host 检查不能安全扩展覆盖。

Learnable sink 给 softmax 分母额外贡献一个按头的 logit（其 value 为零），新路径须保留这一语义及缩放、C8 解码、无效索引、因果有效长度、空 Query 输出的行为。

## 5. 后续优化方案与优先级

### 5.1 优先扩展主模型 SWA：64H / 512K 连续 BSND

- 保持现有逻辑窗口、索引生成、sink 及输出 mask，复用新 kernel 的 C8 解码、QK/online softmax/PV、Cube/Vector 调度框架。
- 扩展 torch 绑定、host shape 检查、tiling 与设备 kernel：64 个 Q heads、512 个 KV 候选、64 项 sink；为短候选和 64 heads 单独调整 tile/block 分配、UB/L1 空间、流水重叠及负载。采用独立 tiling 分支维护现有 32H/2048K 的行为。
- 先在原来的连续 KV 布局上进行 64H/512K 单算子 A/B。若数据搬运成为热点，再考虑融合窗口 gather/metadata，或对同请求 6 个相邻窗口复用其 ≤517 行共享历史，避免重排开销掩盖算子收益。
- SWA 调用次数占 63.83%，但单次只有约 36 µs，实际优化预算应基于 276.916 ms 的累计设备时间及其关键路径占用，评估覆盖率和整层收益。

### 5.2 扩展 DFly 草稿 attention：32H / 2054K PA_BSND

- 优先实现适配共享历史的分页 C8 读取能力。host 增加 block_table、block_size、候选宽度/实际长度约束并识别 PA_BSND；设备 kernel 根据候选逻辑索引和页表定位物理地址，支持页边界、最后不足 tile 的尾部以及可变有效长度。
- 针对同请求 6 个 Query 重用历史数据，保留每个 Query 的因果前缀、-1 mask、空 Query、FP32 sink 与 BF16 精度边界。2054 需要覆盖 2048 后的尾部，不能直接按 2048 裁剪。
- 可以先制作连续 BSND 2054K 的数值原型，作为功能参考。若简单全量 materialize，每请求共享历史将重复展开到 6 个 Query，需计算额外的内存和 gather 成本；正式实现优先共享 staging buffer 或直接分页读取。
- DFly 仅占调用次数 10.64%，但中位数约 145 µs，累计时间与已覆盖的主模型 sparse kernel 几乎相同（185.781 ms）。若能保留分页共享并提高 kernel 效率，这是值得独立评估的优化目标。

### 5.3 已命中主模型 sparse 路径的进一步优化

保留 32H/2048K 现有新算子，单独统计 IndexPool 更新/打分、gather_packed_c8_rows、compact metadata、QSFA 和 head_bmm 的耗时及图内重叠。优先优化实际耗时占比高的数据搬运。若直接读取分页目标 KV 能减少重复 gather，需比较额外随机读开销，不能只依据 QSFA 核心计算的加速判断。

### 5.4 收益预算与验证顺序

旧 SWA、旧 DFly 两条路径共 8,960 次和 462.697 ms，占本采样 QSFA 设备累计时间 71.36%、全部 kernel 累计时间 4.92%。在相同调用次数下，假设二者各自 kernel 时长减半，累计 kernel 时间理论节省约 231.35 ms，即本次全部 kernel 累计时间的 2.46%。实际端到端结果还取决于 stream 重叠、KV gather、通信和 DFly 接受长度变化。这个数字只是基于实测耗时的节省预算，两条新实现尚未完成，也没有可引用的实测 A/B 收益。

建议顺序：

1. 单算子同输入对比旧 CANN（含 sink）与新增形状的自定义算子，覆盖短上下文、长上下文、-1 空洞、全无效、不同有效长度、分页边界、尾部 6 个候选、单 token 与 DFly 6 槽、B=1/2/4/8/16 等实际调度组合；同时检查 BF16 输出、绝对/相对误差及逐元素异常。
2. 在同一个可复现源码基线上做 4P8D 纯 D 对照，依次只打开 SWA、只打开 DFly、两者都打开。保持两侧权重、DFly=5、图配置、128K 级输入及固定 prefix replay 不变；C64 复测 2–3 次，再补 C128。每组记录 stable stage 吞吐、TPOT、请求成功数、每轮 DFly 平均接受长度、实际图形状和 8 rank trace。
3. 只有新算子真正命中、整层耗时和端到端收益稳定且 GPQA 全量结果没有显著退化后，才考虑扩大默认分发。GPQA 应保持原 AISBench 配置、prompt、答案提取和评分器。额外用固定输入、相同候选位置的数值对照区分算子舍入差异与采样波动。
4. 回归 P 侧及原 32H/2048K 分支，覆盖原短 Prefill fallback 和长 Prefill 新算子，防止公共 tiling/dispatch 改动影响既有路径。

## 6. 可回溯证据

37 号机原始采集目录：

```text
/home/z00949185/hy4-flash/scripts/P4D8/runs/main394f8c7-pr25730-pr26311-4p8d-dfly/
```

- `profiles/rank-*/.../ASCEND_PROFILER_OUTPUT/kernel_details.csv`：本报告的 Type、Input Shapes、Duration(us) 汇总来源。8 份 CSV 都参与统计，共 1,007,444 条 kernel 记录。
- `profiles/rank-*/.../ASCEND_PROFILER_OUTPUT/trace_view.json`：设备时间线。
- `qsfa-hit-evidence.json`、`profile-paths.json`、`capture-window.json`：分发次数、rank 目录及采集窗口。
- `throughput/aisbench-command.json`：实际压测参数；`capture-identity.json`：部署源码、权重标识。
- 原始 profiles 已归档为本地单个 `profiles.rar`（353885335 字节，1,152 文件，SHA-256 `C472319957FECDE5DF8A46E73E2552545745E6B64025E9D0C5A5F8133E30DE37`）。

部署源码位于 `/home/z00949185/hy4-flash/code/vllm-ascend-main394f8c7-pr25730-pr26311`。下列为该快照的实际函数和代码位置：

| 文件（vLLM-Ascend 相对路径） | 相关函数、位置 |
|---|---|
| `vllm_ascend/models/hy_v4_flash/attention_backend.py` | `_forward_decode_graph`（1048 起），SWA 1091 起，`batch_sparse` 1203 起、1340 起；`_compact_c8_context`（941 起） |
| `vllm_ascend/ops/triton/hy_v4_flash/c8_sparse_attention.py` | `attend_compact_c8`（512 起），连续 BSND、空洞保留与掩码 |
| `vllm_ascend/ops/triton/hy_v4_flash/mla_utils.py` | `c8_sparse_attention`（46 起），`_use_hy4_qsfa`（81 起） |
| `vllm_ascend/models/hy_v4_flash/dfly.py` | 141 行，DFly query_width = num_speculative_tokens + 1 |
| `vllm_ascend/worker/v2/spec_decode/dfly/attention_metadata.py` | `DFlyAttentionMetadataBuilder` 28–32 行，候选容量计算 |
| `vllm_ascend/models/hy_v4_flash/dfly_attention.py` | `draft_c8_attention`（46–81），`DFlyAttention._forward_paged`（235 起），`_forward_c8_shared_history`（278–297） |
| `vllm_ascend/ops/triton/hy_v4_flash/compact_draft_c8_rows.py` | 草稿共享历史、因果前缀、有效长度和索引压紧 |
| `csrc/attention/hy4_kv_quant_sparse_flash_attention/op_host/hy4_kv_quant_sparse_flash_attention_tiling.cpp` | 32–40 行附近的核心 shape 和 P/D 限制 |
| `csrc/attention/hy4_kv_quant_sparse_flash_attention/op_kernel/` | A5 BSND kernel、KV 预解码、Cube/Vector service 及 cache policy |

相关上游 PR：[25730](https://github.com/vllm-project/vllm-ascend/pull/25730)、[26311](https://github.com/vllm-project/vllm-ascend/pull/26311)，原始新 QSFA 优化提交 [925065ec](https://github.com/aaaakai/vllm-ascend/commit/925065ecf99d6ee7648bccdc8b1210725fb4f303)。本报告的行号、数据及分发条件均以本次实际部署快照为准。
