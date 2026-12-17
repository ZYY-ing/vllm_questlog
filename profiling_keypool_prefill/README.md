# HY4 Prefill KeyPool 长尾及 Engram 跨 Stream 调度冲突分析（2026-12-17）

## 1. 测试背景与实测结论

36 号机 Ascend950DT，物理 4–7 卡，DP4、TP1、CANN 9.3.0.P253，HY4 W4A4 Prefill 权重 `hy4flash-w4a4-prefill-ceilx-engram-rtg16`。`max-num-batched-tokens=4096`，C32、320 请求、生成器输入长度 133120、输出 1 token、正式阶段前缀命中率约 96%。两组各三轮，第三轮采集 1 秒 profiling，四卡均解析成功。

两组使用相同 vLLM v0.35.0（`4cc0dd4cb95e7cbe783e2532778520cfda95b914`）与 Ascend main（`42858fd61a6c71484646e4731781484792231b23`）。接入组在 Ascend main 上应用 [vLLM-Ascend PR #25528](https://github.com/vllm-project/vllm-ascend/pull/25528)（`c47d861a1f50ac832a87ab5c1549fd8b278fba2c`）及 [FlashInfer-Ascend PR #78](https://gitcode.com/Ascend/flashinfer-ascend/pull/78)（`f64c96c66b1ab8681c827f9e9ecda81c61d7f78d`），HY4 模型适配位于 Ascend 仓的 `attention.py` 与 `hy4_keypool.py`。

| 指标 | 基线 | KeyPool + PKI 接入 | 变化 |
|---|---:|---:|---:|
| 无 profiling 前两轮 QPS 均值 | 9.4873 | 8.8600 | -6.61% |
| 无 profiling 前两轮输入 token/s | 1,263,153 | 1,179,623 | -6.61% |
| 无 profiling 前两轮平均 TTFT (ms) | 3382.05 | 3610.60 | +6.76% |
| 三轮 QPS 均值 | 9.3869 | 8.7847 | -6.42% |

共 1920/1920 请求成功。两个 PR 的整网单独贡献尚未通过消融测试拆分。PKI 的独立回退仍需处理，本记录重点分析 KeyPool 长尾。

## 2. KeyPool 替换关系及设备耗时

PR #25528 将两个投影、APE、Softmax 与加权 Pooling 接入 A5 FP32 KeyPool。原路径还在 `_index_pool_weighted_stats` 内计算 RMSNorm 均方统计，接入后由 `_index_pool_mean_square` 完成。调用额外需要 Arange 和 Zero 准备分页表、起始位置。后续 RMSNorm、RoPE 和 FP8 编码沿用模型逻辑。

本表统计四卡、相同输入 4096 token（1024 个压缩组）下的 192 次调用，单位 µs，按每次连续设备 kernel 加总。

| 接入前 | 接入后 |
|---|---|
| K MatMul 9.676 + Gate MatMul 9.222 + Add 5.679 + Softmax 6.813 + `_index_pool_weighted_stats` 5.425 + Rsqrt 2.446 | Arange 2.407 + Zero 2.270 + `KeyPool` 88.143 + `_index_pool_mean_square` 6.340 + Rsqrt 2.460 |
| 完整路径平均 39.261 | 完整路径平均 101.621（+158.83%） |
| 完整路径中位数 38.960 | 完整路径中位数 34.843（-10.57%） |

原 KeyPool 独立测试使用 PyTorch 参考计算，4096 token 为 90.40 → 87.20 µs。这个独立测试的参考计算和计时边界与实际模型的 CANN + Triton 路径不同，整网评估以这里的设备 trace 和端到端测试为准。

## 3. 长尾事件与 Engram 时间轴关联

192 次 KeyPool 调用的输入形状均为 `[1,4096,128]`，压缩比 4，输出 `[1,1024,128]`，核配置一致。按与 Engram Triton kernel `_read_adaptive_mapped_rows` 的时间区间是否重叠分组：

| 分组 | 次数 | KeyPool Duration 平均 (µs) | AI Core time 平均 (µs) | 完整 KeyPool 路径平均 (µs) |
|---|---:|---:|---:|---:|
| 无重叠、正常调用 | 176 | 23.681 | 23.319 | 34.884 |
| 与 Engram 重叠的长尾调用 | 16 | 797.233 | 23.353 | 835.727 |
| 全部 | 192 | 88.143 | | 101.621 |

16 次长尾仅占调用数 8.33%，占 KeyPool 累计 Duration 的 75.37%。每 rank 的第 1、13、25、37 次 KeyPool 都发生长尾，恰好每 12 次重复。无重叠的 176 次 KeyPool Durations 范围为 21.993–26.168 µs，长尾范围为 115.156–1492.284 µs。四卡全部 16 次长尾均与 Engram 重叠，176 次正常调用均没有与该算子重叠。

模型 42 层中有 12 层 Sparse Attention。这个周期与每个 Prefill chunk 的第一个 KeyPool 调用一致，具体 layer id 仍需通过额外层级标记确认。

### 可在 DP0 trace 中精确复核的实例

| 算子 | Stream | Task ID | 原始开始时间（ns） | 原始结束时间（ns） | Duration (µs) |
|---|---:|---:|---:|---:|---:|
| `_read_adaptive_mapped_rows` | 49 | 2205811 | 1797486795261818904 | 1797486795263677820 | 1858.916 |
| `KeyPool` | 59 | 2205871 | 1797486795262780007 | 1797486795263701256 | 921.249 |

KeyPool 任务开始时 Engram 还有 897.813 µs 才结束，KeyPool 在 Engram 结束后 23.436 µs 完成。该 KeyPool 的 `aicore_time(us)=23.340`。16 次长尾中，KeyPool 在 Engram 结束后约 22–25 µs 完成，与正常 KeyPool 的计算时间一致。

```text
Stream 49  Engram  [------------------------->]
Stream 59  KeyPool            [----等待-----][计算]
                               约 898 µs    约 23 µs
```

这表明长尾主要发生在设备核调度阶段。KeyPool 自身的有效计算时间约 23 µs，并未随壁钟 Duration 等比例增加。详细 Task ID、Stream ID、原始 CSV 行号与耗时见 [KeyPool-long-tail-overlap.csv](KeyPool-long-tail-overlap.csv)（16 条）。

## 4. 为什么 KeyPool 容易出现跨 Stream 竞争

实际 profiling 核配置：

| 算子 | Accelerator Core | Block Num | Mix Block Num |
|---|---|---:|---:|
| `_read_adaptive_mapped_rows` | AI_VECTOR_CORE | 32 | 0 |
| KeyPool | MIX_AIC | 32 | 64 |
| QuantLightningIndexerV2 | MIX_AIC | 32 | 64 |
| 普通 MatMul | AI_CORE | 32 | 0 |

KeyPool A5 源码 `csrc/attention/key_pool/op_kernel/key_pool.cpp` 使用 `KERNEL_TYPE_MIX_AIC_1_2`。在 `op_host/arch35/key_pool_tiling.cpp`，`usedCoreNum` 默认取 `aicNum_`（本例 32），并通过 `SetBlockDim` 设置启动核数。对 tokenSize ≤256 的 128 维输入已有 8 核限制；当前 4096 token 不命中该分支。

同一个 tiling 函数设置了 `context->SetScheduleMode(BATCH_MODE_SCHEDULE)`，其中 `BATCH_MODE_SCHEDULE = 1`。`op_kernel/arch35/key_pool_kernel.h` 中 Cube 与 Vector 处理流程存在 `CrossCoreWaitFlag` / `CrossCoreSetFlag` 以及核间同步。根据 [CANN SetScheduleMode 文档](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/maintenref/basicdataapi/atlasopapi_07_00248.html)，Batch Mode 在所需核数量全部可用时启动批次，用于多流核间同步场景的死锁规避。

当前 Engram 已占用 32 个 Vector Block，而 KeyPool 申请 32 Cube / 64 Vector Block。即使部分核心空闲，Batch Mode 也需要等待满足本次申请的核资源。这个调度行为与 16 个长尾事件的完整时间关系一致。直接将 ScheduleMode 改为 0 存在核间同步死锁风险，应保留 Batch Mode。

### 其他算子也可能受到影响

原 `QuantLightningIndexerV2` 的 tiling 同样调用 `SetScheduleMode(1)`。基线 DP0 有多个样本表现出相同的调度等待，例如 Task ID 2251736：

- `QuantLightningIndexerV2` Duration 1766.456 µs，`aicore_time` 605.590 µs。
- 此时并行 Engram 剩余约 1160.75 µs，和额外等待基本一致。

对于普通 Cube-only MatMul，Engram 的 Vector 任务有并行机会。KeyPool 的正常耗时仅约 23 µs，数百微秒的等待尤其容易放大其平均值。基线 `_index_pool_weighted_stats` 的相同形状样本中，与 Engram 重叠的 16 次平均 6.43 µs、未重叠的 176 次平均 5.33 µs，说明原路径可以在这个并行窗口中推进较多计算。

FlashInfer `FiPoolKeyIndexer` 在本次 DP0 的三个 Engram 重叠实例中，Duration 与 AI Core time 接近。其宿主 tiling `csrc/kernels/attention/pool_key_indexer/op_host/indexer.cpp` 设置了 BlockDim=32，源码中没有 KeyPool 那样的显式 Batch Mode 设置；实际运行时调度策略仍需进一步核对。不要将这一现象直接推广为所有混合算子都适合取消 Batch Mode。

## 5. Engram 调度入口和可行优化

HY4 权重 `text_config.engram_layer_ids=[2,12,22,32]`。`vllm_ascend/models/hy_v4_flash/native_model.py` 的 `_prefetch_engram()` 在 Prefill forward 开始时创建/复用专用 NPU Stream，等待主 Stream 的前置输入完成，计算哈希，然后依次 `embedding.prefetch_rows()` 预取四层的表数据。每一次预取独立 `ready.record(stream)`，`PrefetchedEngramRows.__getitem__()` 在对应层消费数据时让主 Stream `wait_event(ready)`。

### 方案 A：限制 KeyPool 使用的 Cube/Vector 核数（首选算子优化）

保留 Batch Mode，尝试 FP32、D=128、ratio=4 的 4096 token 场景使用 16 Cube / 32 Vector Block，与 Engram 的 32 Vector Block 并行，或扫 8/16/24/32 Cube 的性能和重叠特征。

改动应贯穿 `op_host/arch35/key_pool_tiling.cpp` 中的 `usedCoreNum`、任务划分、coreGroup、workspace 大小以及设备端同步逻辑。核数上限需要和所有相关 tiling 参数保持一致；不能只缩小最终 BlockDim。保留数值验证和 kernel 延迟测试。当前 32 Cube／64 Vector 配置下，单独减少 Engram 的核数仍可能让 KeyPool 等待；限制混合算子的申请量才给同时调度留下空间。

### 方案 B：Engram 按层预取，调整发起位置

将集中预取改为按消费层分批预取，哈希准备可以共用。优先验证第 2 层的表，在第一层 Sparse Attention 前后的纯 Cube 计算窗口中选择一个发起点；第 12/22/32 层的表在接近消费层的 Cube-only MLP 阶段提前发起。复用已存在的 `PrefetchedEngramRows` 和逐层 Event 等待机制。

通过主/预取 Stream 的 Event 调整启动位置，避免早早排入全部四个 Engram gather 任务。第 2 层的消费期限最紧，要评估可用于隐藏预取的实际 Cube 计算窗口。如果把 Engram 从 KeyPool 移到 PKI、QSFA 或其他需要 Batch Mode 的混合核算子前，等待可能转移位置。因此需要用完整 forward 时间以及各层实际 wait_event 来判定收益。

### 方案 C：只对发生重叠的第一层使用原 Pooling 路径（快速降低长尾的实验）

先通过层号/调用标记确认长尾对应的第一个 Sparse Attention 层。然后在 `FlashIndexPool.encode_keys()` 中针对该层继续使用原 CANN Linear + Triton Pooling，其他层保持 KeyPool。原路径的实测调用平均 39.261 µs，正常无长尾的 KeyPool 完整路径为 34.884 µs（降低 11.15%）。这一方式有望保留 Engram 并行和后续层融合收益，并可用作后续核数优化的对照组。

### 关于直接同步

在 KeyPool 前插入对 Engram 的 `wait_event` 可以使 KeyPool 在核空闲后启动，从而缩短其 profiling Duration。原有等待时间会进入同步操作，端到端收益取决于是否同时隐藏了这段预取或计算时间。同步可用来验证调度相关性，性能优化需要结合前述核数限制或调度重排。

## 6. 后续实验与验收

目前已定位原因，优化方案尚未实施。

- 单卡微基准：对比 KeyPool 单独执行和与同形状 Engram gather 并行执行，确认 Duration、AI Core time、核数及数值一致性；对各核数配置扫吞吐。
- 四卡 A/B：先做 KeyPool-only、PKI-only 消融，再测试上述分层回退、核数限制与 Engram 调度方案。固定 DP4、4096 chunk、C32、130K/1、96% HBM 前缀命中，前两轮不采集，第三轮采集 1 秒。
- 比较 KeyPool 长尾次数、与 Engram 的重叠时间、Engram 每层消费 event 等待、其他 MIX_AIC 算子等待、完整 Prefill forward 延迟、QPS 和 TTFT。以端到端性能为验收依据。
- PKI 另行处理：DP0 下 `q_len=4096`、近似 33.2K KV pool 的第一组 `QuantLightningIndexerV2` + `_mask_group_ids` + Sort + `_expand_group_rows` 合计 1775.50 µs，接入 `FiPoolKeyIndexer` 为 3616.83 µs（+103.71%）。它是整网回退的另一项关键因素。

## 7. 原始数据定位

本机解析文件为 `D:/model_work/hy4-flash/profres/FiPoolKeyindexr-20261217/{baseline,keypool}/dp*/ASCEND_PROFILER_OUTPUT/`。原始归档 SHA256 为 `a0dfa40f9ce172d6197589ecd52037745a60809e56f7faad8a82e2a3e62c71e7`。

- `op_statistic.csv` 查询 `OP Type`、`Count`、`Avg Time(us)`。DP0 的 KeyPool 单算子平均 61.881 µs（48 次），FiPoolKeyIndexer 为 2121.132 µs（84 次，各种 Q shape）。
- `kernel_details.csv` 查询 `Name`、`Task ID`、`Stream ID`、`Input Shapes`、`Duration(us)`、`aicore_time(us)`、`Start Time(us)`。在 `trace_view.json` 中展开 Stream 49 和 Stream 59 即可复核上述重叠案例。
- [KeyPool 长尾事件摘要](KeyPool-long-tail-overlap.csv) 保留 16 条事件对应的 kernel CSV 路径和行号。
- [PR 算子平均耗时对照](PR-comparison-average.csv) 提供 DP0 逐算子设备耗时和融合路径同形状对比。
