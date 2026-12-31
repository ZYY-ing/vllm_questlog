# HY4 Decode：Q8 批内一个 padding 请求使整批 PKI 放弃历史分片

**八卡 Decode 时，DP 对齐了图的 batch 宽度，但每张卡的真实请求数可以不同。** 以 300K/C80 的一轮回放为例：如果各卡最多有 10 条请求，统一选用 B=10 的图，那么有 10 条真实请求的卡正好填满，只有 9 条的卡要补 1 个空请求槽。两张卡传给 `FiPoolKeyIndexer` 的 query shape 都是 `[10,8,16,128]`。第二维 8 是每条请求的验证位置数（anchor 加 7 个候选）。

**为什么只补一行，整次调用就变慢？** 在 32 个 Cube 核上，B=10 满批时，每条长请求的 KV 历史可以分成 3 片并行扫描。补入的空行历史太短，无法分片。FlashInfer 逐条检查，却只为本卡的这一次调用保留一个分片开关：空行检查失败，同卡其余 9 条长请求也失去分片并行。同 shape 部件实测从 **103 µs 增到 302 µs**。决定整批开关的位置见 [FlashInfer !236 合入版本的逐请求循环（L711 起）](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer_blocks.h#L711)；单行检查和最终分派见第 2 节。

## 1. 现象与复现

环境为 Ascend 950、32 个 Cube 核、8 卡纯 Decode，投机 7 步加 anchor，Q=8。线上 300K/C80 的 PKI query 形状为 `[10,8,16,128]`，键布局为 `PA_BBND`，每页 16 个 pool，压缩比 4，输出宽度 2048。跨 rank 图回放统一选图宽，各 rank 的真实请求数可不同。

**最小对照**：在同一设备捕获同一个 Q8 图。先给 B 个请求全部填入长历史，再只将末行改为上游真实的全 padding 输入，保持其余请求和物理张量形状不变。每组按实际长度重新生成 PKI metadata，再回放计时。上游 HY4 对全空行使用合法右边界 Q=8，因此传入 `seqused_k=2`、`cmp_residual_k=0`；这里的 2 是 pool 数。真实的 307200-token 历史约对应 76800 个 pool。

| 同一张图的 PKI query shape | 无空请求，单次 PKI 耗时 | 补 1 个空请求，单次 PKI 耗时 | 增加耗时 | 耗时比 |
|---|---|---|---:|---:|
| `[10,8,16,128]` | 10 条长请求，约 103 µs | 9 长 + 1 空，约 302 µs | +199 µs | 2.93× |
| `[12,8,16,128]` | 12 条长请求，约 74 µs | 11 长 + 1 空，约 139 µs | +65 µs | 1.88× |

八卡实测也出现同一规律。C80 补丁前的 23 个完整轮次共 184 个 rank·轮，图宽均为 10：实际 B=10 的 77 个全部走快档，实际 B=9 或 8 的 107 个全部走慢档。DP0 完整 trace 中两个耗时档约为 211 和 561 µs。部件测试与服务取样的绝对耗时不宜直接比较。

这个差异还会表现为通信长尾。在 C80 异常调用中，同一次 PKI 在八卡之间的耗时极差中位数为 **364 µs**，下一次 `MoeDistributeDispatchV3` 开始时间极差为 **361 µs**，结束时间极差仅 **13 µs**。先完成选页的卡在 Dispatch 等待其他卡。

## 2. 源码定位与原因

下列链接固定到 !236 的主干合入提交 `3ffd64e`。

1. **Host 按物理形状准备工作区。** 对 Q≥8、B=9～16、核数≥28 的形状，`adaptiveQ8` 使 host 为可能的分片归并准备 workspace。捕图时只知道形状，最终分派还要读设备端计划。[pool_key_indexer_host.cpp，adaptiveQ8](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_host/pool_key_indexer_host.cpp#L61)
2. **设备端按整批决定是否采用 adaptive 分片。** 在本例的 Q8 block plan 中，`adaptive` 初值为 `q8Batch && t.cores >= wire::BalancedCoreGroups`。代码逐请求调用 `CanShardQ8`，任意一个请求不满足就将整批的 `adaptive` 置为 false。B=10 时，28 核尝试每请求 2 片，32 核尝试 3 片。[pool_key_indexer_blocks.h，分片数与逐请求检查](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer_blocks.h#L711)
3. **空行不能填满局部候选列表。** `CanShardQ8` 要求各片能提供足够的历史，其中 `budget = Slots - 1 = 511`，还要满足末片起点和局部索引范围。只有 2 个 pool 的行无法通过。对本例 B=10/12，其他专用分片分支也不适用，最终执行 `Schedule<true>`，同批长请求随之失去分片。[pool_key_indexer_q8_schedule.h，CanShardQ8](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer_q8_schedule.h#L15) · [pool_key_indexer_blocks.h，最终分派](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer_blocks.h#L735)

!236 之前，较小批的 four-way 路径已有逐行检查。!236 新增了这里讨论的较宽批次 adaptive 分片。28 核与 32 核均受这项整批判断影响；旧 28 核 C80 的 DP0 采集恰好全为 B=10 满批，尚无 28 核同形状补空对照可量化其慢化比例。

## 3. 给 FlashInfer 的修改建议

**建议保留每个请求的安全检查，把调度决策从整批降到请求粒度。** 在同一个 launch 内，为可分片的长请求生成多个 pool 范围和对应的归并任务；让短请求走原有不分片计算。由计划分配各请求的任务槽、workspace 和同步参与者，保证归并只消费该请求已完成的分片。满批且所有请求都可分片时，保留已有快速分派。

**须区分真实短请求与全 padding。** 仅凭 `seqused_k=2`、residual 为 0 不能认定请求无效。若现有 metadata 无法区分，应按真实短请求计算；若希望直接跳过空行，应先定义明确的有效行信息和输出契约。避免读取未映射 KV 页。长请求的 top-k 顺序、并列分数处理、索引范围以及真实短请求的输出应与原算子逐项对照。

## 4. 已验证的旁证与验收建议

vLLM-Ascend 侧做过仅用于验证原因的适配：对整条全空的请求槽，在 PKI 私有输入中复用一条有效请求的 query、权重、可见位置和真实页表，输出仍按原始 mask 写回 -1。18 组设备对照的选页 ID 一致。含输入准备的 B=10 单空行用例从 **319.62 降至 131.80 µs**。但 B=12 满批从 **86.87 增至 101.04 µs**，说明上游复制存在额外成本。另测过分成两次 PKI 调用，以及增加 B=9/11 的捕图档位，均未取得整服收益。

C80 服务对照中，改后 24 个完整轮次共 192 个 rank·轮，实际 B=8/9/10 分别为 64/102/26 个，均走快档。首层之后同一次 Dispatch 任一卡超过 300 µs 的次数从 90 降至 0；32 核两轮输出吞吐从 9849 升至 10438 token/s。每轮第一次 Dispatch 仍有独立的晚到问题。上述结果支持调度归因，不能替代 FlashInfer 原生修改的正确性和性能验证。

建议验收时在 28/32 核上覆盖 Q=8、B=9～16，并回归既有 B≤8 路径。对每个图宽分别测全长、一个及多个空行、全空、真实短行、长短混排和部分有效 query；改变短行位置，覆盖分片边界、跨页和近似并列分数。同一组固定输入同时比较有效行选页 ID、无效行契约、满批耗时、混批耗时和跨 rank 耗时差。服务层再以相同采集口径复核稀疏层后的 Dispatch 长尾。

## 第二个问题

**为什么每次 PKI 前都多跑了一个 MemSet？** 在 28 核的 C80 和 C96 Decode 采样中，FlashInfer 为了让多个核安全地合并结果，每次调用前都让 CANN 把一个 2,304 字节的状态缓冲区清零。这个动作在时间线上单独显示为 `MemSet_all_high_performance_0`，每次平均占用约 **2.67 µs**。本节讨论的是这次额外启动，与前文 32 核上补空行导致的分片退化分开统计。

### 现象

七步投机 Decode，Q=8。按 DP0 的 kernel_details.csv 统计，检查每次 FiPoolKeyIndexer 紧前方的任务。C 是全局并发，B 是当前卡实际传入 PKI 的批大小。

| 输入长度 / 并发 | 本卡 B | PKI 调用次数 | 前置 MemSet 次数 |
|---|---:|---:|---:|
| 133120 / C32 | 4 | 444 | 0 |
| 307200 / C80 | 10 | 336 | 336 |
| 133120 / C96 | 12 | 336 | 336 |

例如 C80 的第一组记录，同一条流 167 上依次执行 `_pack_c8_queries → MemSet（2.774 µs）→ FiPoolKeyIndexer（313.904 µs）`。PKI 有两个输出：`indices [10,8,2048]` 保存选中的位置，`status [36,16]` 保存同步计数和错误码。**清零的是第二个输出 status**，大小为 36 × 16 × 4 字节。

### 为什么要清零？对应哪几行代码？

以 C80 为例，按执行顺序看 FlashInfer !236 合入版本：

1. **判断能否分片。** 本卡有 10 条请求，每条 8 个查询位置，使用 28 个核组。满足 `adaptiveQ8` 条件，Host 就按“可能需要多个核合并结果”准备。捕图时只知道输入形状，回放时才知道每条请求的实际长度。所以即便某一轮最终没有分片，图里也可能已经安排了清零。[pool_key_indexer_host.cpp 第 50–66 行](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_host/pool_key_indexer_host.cpp#L50)
2. **请求 CANN 清零。** 这里的硬件同步分支要求 32 个核组、64 个向量核和指定机型。28 核组走软件同步，`softSync = canMerge && !hardSync` 为真。第 79 行调用 `SetNeedAtomic(true)`，第 126 行给 `status` 声明初值 0。两处合起来，CANN 就在主核前插入了这次 MemSet。[硬件同步条件，第 239–241 行](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/common/pool_key_indexer_plan.h#L239) · [pool_key_indexer_host.cpp 第 71–79 行](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_host/pool_key_indexer_host.cpp#L71) · [输出声明，第 124–126 行](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_host/pool_key_indexer_host.cpp#L124)
3. **靠计数器决定谁合并。** 假设有 4 个参与者。每个参与者写完自己的候选结果，就给同一个计数器加 1。计数器从 0 开始，第 4 个到达的人看到加之前的值是 3，就知道大家都写完了，可以合并。如果初值残留了 1，第 3 个人就会看到 3，此时第 4 份结果可能还没写完。合并结束后，代码再把计数器重置为 0。[pool_key_indexer.cpp 第 68–79 行，ClaimMerge](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer.cpp#L68) · [pool_key_indexer_blocks.h 第 620–637 行，Q8 合并和复位](https://gitcode.com/Ascend/flashinfer-ascend/blob/3ffd64e35bfa06d94c1e60dcbe6573f9e80a4869/csrc/kernels/models/hy_v4/pool_key_indexer/op_kernel/pool_key_indexer_blocks.h#L620)

C32 的本卡 B=4，没有进入上述 B=9～16 的自适应分片分支，这组采样也没有看到清零。复现时请同时记录本卡 B、Q、核数和机型。

### 建议 FlashInfer 开发者怎么改、怎么验证

- **先检查能否少触发。** 对照 Host 的 `canMerge` 和设备端实际分派，找出哪些形状在所有合法回放长度下都用不到软件计数器。只对能证明这一点的形状跳过清零。对于同一张图中满批可能分片、补空行可能不分片的情况，不能根据某一次回放决定永久跳过。
- **对确实需要分片的路径，评估能否复用计数器。** 可试验为每个独立执行实例分配专用计数器，首次使用前清零，正常合并后沿用已有的复位逻辑。需要保证并发执行互不干扰，异常退出后再次使用前重新初始化。直接删掉 `SetNeedAtomic` 会失去首次使用时的初值保证。
- **验证收益和正确性。** 在同一张图上交替回放满批、混合长度和带空行的输入，逐轮对比有效行的 Top‑K 索引，检查是否卡住或读到上一轮结果。再比较 MemSet 次数及从 Q 打包结束到 PKI 完成的总耗时。2.67 µs 是清零任务本身的平均耗时，实际节省多少需要改后复测。
