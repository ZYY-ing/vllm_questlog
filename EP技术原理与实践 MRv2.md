# EP 技术原理与实践

本文围绕 MoE、专家并行 EP、专家负载均衡 EPLB、专家 Offload 和路由优化，解释数据怎样流转、配置怎样生效，以及性能问题应从哪里定位。代码走读以 **vLLM-Ascend MRv2** 为准。

**阅读快照：2026-11-26。** vLLM-Ascend [`b54afa62e855`](https://github.com/vllm-project/vllm-ascend/tree/b54afa62e8554caee22715d90ffe6a018d541b42)、vLLM [`6ed3615cf6a3`](https://github.com/vllm-project/vllm/tree/6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8)、SGLang [`48177212585e`](https://github.com/sgl-project/sglang/tree/48177212585eeaabca4db7e434c00a9c8a7ae604)。这些提交用于固定阅读依据，不代表经过验证的安装组合；部署使用对应 Ascend 发行版要求的依赖版本。本文命令为配置模板，未在 NPU 上执行验证。

> 核心区别：**MoE 决定选哪些专家；EP 决定专家放在哪张卡；EPLB 调整专家的物理布局与副本；Offload 决定专家权重是否驻留设备；通信后端负责把 Token 数据送到专家并取回结果。**

# 1. EP 相关技术介绍

## 1.1 基本原理

### 1.1.1 MoE：单卡无 EP 基本流程

MoE 用多个专家 MLP 替代普通 FFN。“专家”是参与条件计算的子网络，不能仅凭名称认定它对应某个固定学科；其分工由训练形成，也不能限定为只处理语法结构。

输入为 `X:[T,H]`，T 是本次计算的 Token 行数，H 是隐藏维度。Router 计算专家分数，为每个 Token 选 Top-K 个路由专家；按专家重排 Token、执行专家 MLP，再按路由权重合并并恢复原顺序。共享专家若存在，通常对所有 Token 执行，其输出按模型定义与路由分支合并。

对常见 SwiGLU 专家，可写成：

```text
gate_e = SiLU(x W_gate,e)
up_e = x W_up,e
Expert_e(x) = (gate_e ⊙ up_e) W_down,e
y_routed = Σ α_e · Expert_e(x)
           e ∈ TopK(x)
y(x) = y_routed + Shared(x)
```

`Shared(x)` 和路由权重的归一化、缩放方式取决于模型，不能视为所有 MoE 的固定形式。GMM1 通常批量执行各专家的 gate/up 投影，随后激活，GMM2 执行 down 投影。GMM 指 Grouped Matrix Multiplication：不同专家对应不同权重、不同数量的 Token 行。

![单卡 MoE：路由、专家计算与共享分支](assets/ep-mrv2/moe-flow.svg)

例如每层有 256 个路由专家、Top-8，则一个 Token 只调用其中 8 个，但部署仍需保存全部专家以服务不同 Token。**激活参数量不等于显存驻留权重，也不等于激活张量大小。**

这里的 Router 先计算逻辑专家分数，再按模型规定进行分组、Top-K 和权重处理。优化这一阶段可融合 Gate/Top-K、减少中间张量，但必须保留模型的评分、归一化、缩放与专家选择规则。训练中的负载均衡损失、模型中的 correction bias，与下面介绍的部署期 EPLB 是不同机制。

### 1.1.2 EP：建立通信组、分配与加载专家

EP 将不同专家放在不同 rank，rank 通常对应一个设备进程。初始化时先建立通信组，确定全局专家到 rank/本地槽位的映射，再加载该 rank 需要的专家权重及量化元数据。推理时跨卡发送的是 Token 激活及路由信息，权重通常留在专家所在卡。

**EP 与 TP 的切分对象不同**：纯 EP 将不同完整专家分给不同 rank；TP 将一个矩阵的计算分给多个 rank。EP 不会自动把 Attention、Embedding、共享专家等非路由专家权重也除以 EP，其他部分的切分或复制取决于它们自己的并行配置。

下面以 **All-to-All 分发/回收后端**说明一次前向。初始化建立专家布局；随后每批 Token 复用该布局，按路由结果交换数据。图中各阶段是逻辑分工，实际实现可以融合。

![EP 初始化、All-to-All 分发、专家计算与结果回收](assets/ep-mrv2/ep-alltoall-flow.svg)

标准 MoE 部署常将 EP 组建立在 DP×TP 维度上，例如 DP32、TP1、256 个专家无冗余，每卡每层放 `256/32=8` 个完整专家。若部署EPLB存在冗余专家时，均匀布局下槽位数为 `(E+R)/EP`；R 是**每层全局冗余预算**。 Attention 可以按 DP 处理不同请求，专家部分由同一批设备共同执行。具体组大小以框架配置和初始化结果为准。[上游 EP 部署说明][up-ep]

### 1.1.3 EPLB：专家负载优化

EP 均分专家数量不代表均分计算量：不同专家的 Token 热度不同，某张卡可能因热点专家成为慢卡。EPLB 收集执行负载，调整专家放置；允许冗余时，还可以复制热点逻辑专家，让多个物理副本分担执行。

对一层 MoE，可用“本 rank 上各物理专家收到的有效任务数之和”近似描述 rank 负载。分布式执行往往要等待慢 rank，因此需要优化的是负载及耗时偏斜，而不只是专家数量。实际瓶颈还受 GEMM 形状和通信拓扑影响，任务数相同也不保证耗时相同。

两种手段要区分：**重排**把热点与冷门专家重新搭配到不同 rank，不能拆开一个不可分的专家任务流；**冗余**增加同一逻辑专家的物理副本，再在副本间分配任务，可以缓解单个超热专家，但增加显存。没有冗余预算时，EPLB 仍可重排，但消除热点的能力受限。

```text
逻辑专家 E7 很热
调整前：E7 只有一个物理副本
        集中在 rank 0
调整后：E7 在多个 rank 有副本
        Token 分配给其中一个副本
```

EPLB 不应把模型选中的 E7 换成另一个逻辑专家。它改变物理执行位置，不修改模型已训练好的专家语义。冗余副本必须保持同一逻辑专家的权重一致。

MRv2 的闭环是：

1. **采集**有效执行负载，按窗口形成统计，排除 padding 和重复来源。
2. **决策**计算专家及冗余副本的新布局；短期噪声不一定值得触发迁移。
3. **搬运**异步传输变化专家的实际权重，以及 kernel 使用的 scale 等耦合元数据。
4. **提交**在安全边界安装权重并更新 placement、刷新物理路由 lookup，之后才复用接收缓冲。不能先让 Token 路由到尚未就绪的新槽位。

因此，**普通 EP Forward 搬运 Token 激活，EPLB 布局调整搬运专家权重**。异步不等于零开销：统计、传输、临时缓冲和提交同步都可能增加成本。窗口太短容易追逐噪声，太长则跟不上负载变化；收益必须覆盖这些成本。[MRv2 架构][a-design]

`enable_force_eplb` 强制生成均衡路由，仅用于性能上限分析，会改变真实专家选择，不能用于正式服务或准确性评估。[官方 EPLB 指南][a-guide]

### 1.1.4 专家 Offload：用传输换取设备容量

将专家权重存放主机内存，设备只保留有限常驻槽位；计算仍在设备上执行。它解决“权重容量不够”，EPLB 解决“设备负载不均”，二者管理的对象和目标不同。这里的 Offload 也不是 KV Cache 卸载或 CPU 专家计算。

基本闭环是：**逻辑路由 → 检查专家是否驻留 → 保留命中、选择可替换槽位 → 加载缺失权重及 scale → 更新槽位映射 → 执行专家计算**。槽位只是存储位置，不能因为缺少权重就改用另一个逻辑专家；异步传输也必须在计算读取前完成。

例如本层有 8 个专家、设备 4 个槽位，当前驻留 E0～E3，本批需要 E1、E4：保留 E1，将 E4 加载到一个本批不需要的槽位，随后将逻辑 E4 映射到该槽位计算。下一批若继续使用 E4，就可能避免重复加载。这里优化的是物理驻留与搬运，Top-K 逻辑选择不变。

**整批所需专家的并集可能远大于单 Token 的 Top-K。** 即使 Top-2、小于 4 个槽位，多个 Token 合起来也可能选中全部 8 个专家。并发或 Prefill 增大后，命中率、搬运量和峰值工作集都可能明显变化，不能仅凭 Top-K 估计容量。

**当前 Ascend 专用专家 Offload 是单 worker 能力，不是 EP/EPLB 的可叠加开关。** 快照源码限制 Ascend 950、TP/DP/PP 等均为 1、关闭 EP/EPLB，量化仅接受 W4A8-MXFP、W8A8-MXFP。普通 Decode 所需专家集合能装入槽位时走常驻路径；Prefill 或超槽位时使用跨层复用的“一个完整专家层”设备池。其专家权重预算需考虑“各层常驻槽位总量 + 一层全专家池”，还要另计计算与传输缓冲，不能只算常驻槽位，也不应误解为全部层专家同时完整驻留。[配置校验][a-offcfg]、[执行实现][a-offmgr]

若单次缺失权重为 B 字节、有效传输带宽为 BW，仅搬运的理想耗时下限约为 `B/BW`；真正被隐藏的部分才不落在关键路径。专家复用差、加载频繁或主机带宽不足时，Offload 可能显著拉高延迟。收益应同时衡量可部署容量、主机内存、命中率、传输耗时和端到端性能。

## 1.2 发展历史与技术演进

| 阶段 | 代表工作 | 解决的核心问题 |
| --- | --- | --- |
| 稀疏条件计算 | [Sparsely-Gated MoE，2017](https://arxiv.org/abs/1701.06538) | 用少量激活专家扩大模型容量——MoE思想 |
| 大规模切分 | [GShard，2020](https://arxiv.org/abs/2006.16668) | 将大型 MoE 自动分布到多设备——EP分布式计算 |
| 简化路由与训练 | [Switch Transformer，2021](https://arxiv.org/abs/2101.03961) | 研究简化路由、通信及训练稳定性——Top-1 路由&负载均衡 |
| 推理专用系统 | [DeepEP](https://github.com/deepseek-ai/DeepEP)、vLLM、SGLang | 优化 Dispatch/Combine、专家 GMM、Prefill/Decode 执行路径 |
| 在线布局与分层存储 | MRv2 EPLB、专家分页/Offload | 应对负载变化、专家热点与显存容量限制 |

这些方向互相补充：EP 解决分布存储与计算，通信融合减少传输和调度成本，EPLB 减少负载偏斜，Offload 扩大可用存储层次。

## 1.3 适用场景与技术收益

| 场景 | 优先考虑 | 收益与代价 |
| --- | --- | --- |
| 权重无法放入少量卡 | EP、适配量化 | 减少每卡专家权重，增加通信 |
| 多卡专家任务长期偏斜 | EPLB | 减少慢 rank 等待，付出统计与迁移开销 |
| 大 Token 批次的通信/激活压力 | SP、合适的 Dispatch 后端 | 减少重复数据与部分中间存储，受模型路径限制 |
| 设备容量不足、主机内存充裕 | 支持的专家 Offload | 容量扩大，但传输未命中可能拉高延迟 |

容量和负载要分开算：均匀专家存储近似为 `专家总字节数/EP`；全局 T 个 Token、Top-K=k 的路由任务数为 `T×k`，均衡时 rank 接收任务行数约为 `Q_r=T×k/EP`。热点时应看 `max(Q_r)`。接收任务行不一定等于网络传输行：后端可能合并同一 Token 发往同一 rank 的任务。峰值还包含量化、padding、通信缓冲与 GMM 中间结果。

# 2. 使用和配置

## 2.1 配置方式

### 2.1.1 EP
官方文档：[vllm EP 部署说明][up-ep]
```bash
# 基础 EP：Attention 为 DP2 × TP2
# 专家覆盖 EP4
vllm serve vllm-ascend/Qwen3-30B-A3B-W8A8 \
  --quantization ascend \
  --data-parallel-size 2 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --max-model-len 2048
```

### 2.1.2 EPLB
官方文档：[vllm-ascend EPLB 指南][a-guide]、[大规模 EP 中文文档](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/user_guide/feature_guide/large_scale_ep.html)

约束：

1）仅适用于支持专家并行且其 MoE 量化方法暴露完整专家权重移动布局的 MoE 模型

2）采用冗余策略开销为NUM_MOE_LAYERS * BYTES_PER_EXPERT * (NUM_TOTAL_EXPERTS + NUM_REDUNDANT_EXPERTS) ÷ NUM_EP_RANKS，需要保证足够显存

3）num_redundant_experts 必须使 (num_experts + num_redundant_experts) 能被专家并行规模整除。

4）支持投机解码需要看草稿模型是否支持EPLB

5）昇腾A2 不支持冗余专家。在 A2 上，两种 runner 中都必须将 num_redundant_experts 设置为 0。 Atlas A3系列产品或 Ascend 950PR&950DT系列支持。

6）部分量化格式不支持MRv2 EPLB（比如W4A8 MXFP、W4A16、W4A16 MXFP） 详见上文官方文档-权重量化格式

7）昇腾 MRv2 始终异步运行 use_async=true。false 会被规范化为 true 并给出警告。

常用配置：
```bash
vllm serve vllm-ascend/Qwen3-30B-A3B-W8A8 \
  --quantization ascend \
  --data-parallel-size 2 \
  --tensor-parallel-size 2 \
  --enable-expert-parallel \
  --max-model-len 2048
  --enable-eplb \
  --eplb-config.num_redundant_experts 4
```

**更多配置**（详见上文官方文档）：

分为以下几类：

--eplb-config：window_size|step_interval|use_async|...

--additional_config.eplb_config：load_collection_phase 控制当 STAIR 策略激活时哪些批次阶段计入负载窗口|stair_config STAIR 策略相关配置 

---additional-config.enable_force_eplb：性能上限分析

重要参数说明：
| 参数 | 配置值 | 含义 |
| --- | --- | --- |
| window_size  | 正整数 | 用于记录专家负载的最近步数 |
| step_interval | 正整数 | 专家重排之间的间隔。如果该值超过 window_size，则仅使用最近 window_size 步的指标 |
| num_redundant_experts | 非负整数 | 冗余物理专家的数量 |
| use_async | 同上 | Ascend MRv2 仅异步，false 会规范为 true |
| policy | stair、default | 计算专家分布方案的算法 stair为昇腾专用 |
| load_collection_phase |all prefill decode| --eplb-config.policy配置为stair时，控制当 STAIR 策略激活时哪些批次阶段计入负载窗口 |
| enable_force_eplb |true false | --additional-config内配置 强制使用确定性的轮询专家路由，以测量 EPLB 的性能上限|

通信器：负责完成专家权重搬运的器件，跟日常 MoE 执行时 dispatch/combine 搬运 token不同。
昇腾默认选择 STAIR 策略，当每个 EPLB rank 上都可用 HIXL 通信器时会自动使用 HIXL，否则回退到 Gloo。
|通信器|当前 EPLB 中的主要传输路径|特点|
| --- | --- | --- |
|HIXL|源 NPU 显存 → 目标 NPU 显存，接收端发起读取|支持设备内存直接传输
|Gloo|源 NPU → CPU 暂存 → Gloo 传输 → 目标 CPU 暂存 → 目标 NPU|多了 CPU 暂存和拷贝开销

### 2.1.3 EP offload
相关代码：[配置校验][a-offcfg]、[执行实现][a-offmgr]

约束：

1）仅支持 Ascend 950（A5），专家量化方案须为 W4A8-MXFP 或 W8A8-MXFP。

2）TP、DP、PP、PCP、DCP	全部为 1，必须关闭 EP、EPLB 和 DBO

3）支持 eager；图模式要求 compilation mode=NONE、cudagraph_mode=FULL_DECODE_ONLY，不支持 piecewise 或混合图。

4）不能叠加通用 CPU 权重卸载或预取。关闭 Sleep、LoRA、KV Transfer、RL 权重重载、mix_placement、enable_force_eplb、enable_fused_mc2、multistream_overlap_shared_expert 及旧版动态 EPLB。

5）专家量化方案只支持以下两种：W4A8-MXFP，W8A8-MXFP

6）开启后必须设置驻留槽位数，满足  `Top-K ≤ 槽位数 < 专家总数`

7）内存必须覆盖驻留槽位和额外全专家池：设备显存需要容纳各层驻留专家、额外的一个可复用单层全专家池，以及其他权重、KV Cache、激活等；CPU 内存需要保存卸载专家的权重。


```bash
vllm serve vllm-ascend/Qwen3-30B-A3B-W8A8 \
  --quantization ascend \
  --enforce-eager \
  --additional-config '{
    "expert_offload_config": {
      "enabled": true,
      "num_device_experts": 16
    }
  }'
```

这里的 16 是示例容量，不是建议值。先确认全专家池峰值能够容纳，再根据实际热度和主机内存预算选择槽位数。

## 2.3 常见问题排查方法

| 现象 | 先查什么 | 下一步 |
| --- | --- | --- |
| <code>EPLB is not supported</code> | 模型、量化格式、真实权重视图 | 对照量化支持矩阵；不要只看文件名 W4/W8 |
| 开启后没有布局变化 | 窗口/间隔、负载采集阶段、流量是否足够长 | 查 <code>Ascend async EPLB cycle committed</code>，区分未触发与已触发但无需迁移 |
| 专家数均匀但一张卡很慢 | 实际 routed rows、专家热度、链路耗时 | 同时看计算和通信，不能只数专家 |
| 专家权重迁移后输出异常 | 专家权重、量化参数和位置映射是否一致 | 检查提交顺序和量化真实存储；做贪心/精度回归 |
| 通信超时 | EP 组、各 rank 的后端选择和调用顺序、网络 | 查 HCCL/设备连通性；先复现基础 EP，再加特性 |
| OOM | 权重、冗余、AG 全局输入、最大接收量、迁移缓冲 | 使用最忙 rank 的峰值；Offload 额外检查全专家池 |
| EPLB 变慢 | 原本是否存在明显负载不均、迁移是否频繁、是否使用 Gloo | 关闭额外调试日志，恢复默认统计参数，对比开关 EPLB 的性能 |


# 3. 代码原理

## 3.1 MRv2 的模块边界

| 模块 | 核心职责与上下游 | 固定源码 |
| --- | --- | --- |
| <code>Ascend<br>Mo<br>ERunner</code> | 接模型输入，组织路由/共享分支、转换和必要归约；调用 RoutedExperts | [源码][a-runner] |
| <code>Ascend<br>Routed<br>Experts</code> | prepare → 选专家 → 量化方法 apply → 记录负载 → finalize | [源码][a-routed] |
| Router | 将 logits 变成逻辑 Top-K，接 EPLB 适配映射到物理 ID | [源码][a-router] |
| <code>Mo<br>EComm<br>Method</code> | 将 PrepareAndFinalize、Dispatcher 和 MLP 组织成执行策略 | [源码][a-comm] |
| <code>Prepare<br>And<br>Finalize</code> | 通信前后补齐、收集、归约、恢复布局 | [源码][a-prepare] |
| <code>Mo<br>EToken<br>Dispatcher</code> | Token 分发与回收，提供组合元数据和专家任务计数 | [源码][a-dispatch] |
| <code>apply_<br>moe_<br>mlp</code> | 调用量化方案的 GMM1、激活/量化、GMM2 hooks | [源码][a-mlp] |
| <code>Ascend<br>Shared<br>Experts</code> | 共享分支准备与执行，按事件与路由分支重叠 | [源码][a-shared] |
| <code>Ascend<br>EPLBController</code> | 接 MRv2 批次阶段、构造 Ascend 状态，接上游生命周期 | [源码][a-controller] |

![MRv2 MoE 组件与 EPLB 控制关系](assets/ep-mrv2/component-map.svg)

此图表达依赖关系，不是要求所有对象在每层独占一份。通信实例按执行配置注册与复用。

## 3.2 一次 Forward 的核心接口走读

普通分阶段路径如下；FUSED_MC2 可以覆盖 `fused_experts`，将多个阶段下沉到融合算子，不保证出现同样数量的独立 kernel。

图中缩写：Runner 对应模型与 AscendMoERunner；Routed 对应 AscendRoutedExperts；Prepare 对应 PrepareAndFinalize；Comm 对应 MoECommMethod；Dispatcher 对应 TokenDispatcher。

![Forward 输入准备与路由](assets/ep-mrv2/forward-route.svg)

![Forward 专家执行与返回](assets/ep-mrv2/forward-execute.svg)

关键输入输出：`topk_ids/topk_weights:[T,k]` 描述专家选择；Dispatch 后行数由本 rank 接收任务决定；GMM 中间维度由专家 FFN 决定；Combine 需要保存的原 Token 位置、路由权重等元数据。不能只按一个 `[T,H]` 推断整层峰值。

`AscendMoERunner._forward_impl` 允许共享分支按事件重叠；若 MegaMoE 已融合共享专家，就跳过独立共享分支，避免重复执行。归约是否已在后端完成也会影响最后的处理，不能无条件再加一次 AllReduce。

## 3.3 通信方法的选择与资源开销

`AscendMoERunner.__init__` 调用 `setup_moe_comm_method` 注册实现。`select_moe_comm_method` 依据硬件策略、EP、Token 数和功能约束返回枚举，不创建实现对象。MRv2 上下文建立时选类型；`AscendRoutedExperts.forward_impl` 再按本层 `moe_config` 取得对应实例并写入 `_EXTRA_CTX.moe_comm_method`。该快照的 `_EXTRA_CTX` 是 forward context 的代理，不是可跨批次任意修改的独立全局配置。[选择器][a-select]、[实例注册][a-comm]

| 路径 | 数据流特征 | 主要资源风险 |
| --- | --- | --- |
| AllGather | 收集组内输入，计算本卡专家贡献，再归约 | 聚合后的 hidden states、logits 和中间缓冲 |
| AllToAll | 按专家目的地发送任务并回收 | 接收量偏斜、通信与重排成本 |
| MC2 | 使用 Ascend 优化分发/回收路径 | 算子容量、拓扑和格式约束 |
| FUSED_MC2 | 将更多通信/专家阶段融合 | 仅适配的量化与功能组合；不能保证总是更快 |

## 3.4 SP 怎样改变 Token 所有权

模型侧包装将 T 补到 TP 大小 P 的倍数，再沿 Token 维取块：`T_sp=ceil(T/P)`，每 rank 为 `[T_sp,H]`。MRv2 的模型公共实现见 [sequence_parallel.py][a-sp]；上游 Runner 的 `_sequence_parallel_context` 使用 SP 尺寸元数据，供后续通信识别各来源边界，它本身不负责再次切 Tensor。[上游 Runner][v-runner]

以 DP2×TP2、EP4 为例，两个 replica 分别有 ABCD、EFGH。SP 后四卡分别持有 AB、CD、EF、GH；EP AllGather 收集全局输入，专家计算后 EP ReduceScatter 汇总贡献并将结果分回 AB、CD、EF、GH。实际补齐和恢复由 prepare/finalize 处理，不能将这张示意图当成每个后端固定的 collective 序列。

ReduceScatter 的“求和”是汇总**同一个 Token 的部分计算贡献**，再按 Token 分片；不是将不同 Token 相加。SP 的目标是让一些阶段保持分片布局，避免不必要地恢复重复的完整输入。TP=1 时不产生沿 TP 的进一步切分。

## 3.5 EPLB 的控制、执行与迁移

上游 `EPLBController/EplbState/async_worker` 维护统计窗口、策略调用、placement 和迁移事务；Ascend 增加 STAIR 策略、设备物理映射、执行负载记录、量化权重视图及 HIXL/Gloo 适配。

![EPLB 异步迁移、映射刷新与缓冲复用顺序](assets/ep-mrv2/eplb-sequence.svg)

三个必须保持的顺序：**路由只选一次逻辑专家；新 lookup 只能在对应权重提交后生效；迁移缓冲只能在主线程完成提交与 lookup 更新后复用。** 否则可能出现“Token 被送到新位置，但那里还是旧权重”。

`AscendEplbLayerState.record_load` 对不同通信路径接收任务计数或有效 Top-K 信息，剔除 padding/重复来源；`refresh_expert_replica_routing_table` 更新稳定设备 lookup。量化方法提供 kernel 真正读取的权重和 scale 视图，不能只迁移模型中名字相似的 Parameter。[Ascend 状态实现][a-state]、[上游状态][v-state]、[异步worker][v-async]

`load_collection_phase` 在批次级判断；混合批次含 Prefill 时按 Prefill 分类。未命中阶段的 rank 仍需按相同顺序推进状态机和 collective，避免分布式失配。

## 3.6 专家 Offload 与路由优化的代码入口

`ExpertOffloadMoEMethod.apply` 调用 `LayerOffloadBinding.prepare` 得到执行权重视图、映射后的槽位 ID 及执行通信对象，再复用原量化计算，最后恢复原上下文。`HostExpertStore` 保存主机权重，`ExpertOffloadManager` 协调驻留槽位、全专家池与图生命周期。[Offload 方法][a-offmethod]、[管理器][a-offmgr]

普通 Decode 下，命中专家保留，缺失专家填入本次不需要的槽位；该实现不是通用 LRU。Prefill/超槽位任务转入全专家池，不能假定与 SGLang 分波分页相同。它保持原逻辑路由，不以忽略冷专家来节省内存。

路由优化的走读顺序为 Gate/Top-K → EPLB 物理 ID 映射 → Dispatch 重排 → Combine 恢复。分别验证模型语义、映射一致性和搬运正确性；优化一个阶段时，不要把其他阶段的工作无意执行两次。

# 4. 补充：其他开源推理框架的实现方式

## 4.1 SGLang 的专家并行

SGLang 将通信后端与专家计算后端分开配置：`--moe-a2a-backend` 选择分发后端，`--moe-runner-backend` 选择计算后端。可用组合随硬件和量化变化；DeepEP 的吞吐与低延迟路径分别面向不同任务规模，不意味着所有 Prefill/Decode 都必须走固定一种。[官方 EP 文档](https://docs.sglang.io/docs/advanced_features/expert_parallelism)、[固定源码目录][s-moe]

| 对比点 | vLLM-Ascend MRv2 | SGLang |
| --- | --- | --- |
| 专家执行编排 | Runner、RoutedExperts、MoECommMethod | 模块化 Dispatcher 与 MoE Runner |
| 通信适配 | AG/A2A/MC2/融合路径 | 按设备支持 DeepEP、Ascend 等后端 |
| 权重布局管理 | 上游 EPLB 状态 + Ascend 适配 | 有自身专家分布/负载均衡实现；参数不可互抄 |
| 专家分页 | 950 单 worker 专用 Offload | Paged Experts 主机存储 + GPU 槽位 |

## 4.2 专家分页与 Offload 的实现差异

SGLang Paged Experts 将本步选中专家按槽位容量分波，缺失专家从主机加载，用模型原生专家 kernel 计算后合并。快照文档限制单 GPU，并拒绝 TP/DP/EP、EPLB 和投机解码等组合；不能据此推导已支持“多卡 EP + 分页专家”。它与 Ascend 当前全专家池回退路径不同。[固定版本 Paged Experts 文档][s-paged]

## 4.3 DeepEP 的定位

[DeepEP](https://github.com/deepseek-ai/DeepEP) 是专家并行通信库，提供优化的 Dispatch/Combine；它不是完整模型服务框架，也不独自承担 Router、专家权重加载、EPLB 和请求调度。比较时应拆成三层：**服务/批次调度、专家执行编排、底层通信与 GEMM**，再判断收益来自哪一层。

图示使用 SVG 展示，点击图片可查看原始尺寸；[可编辑图源](assets/ep-mrv2/)保留在仓库中。

<details>
<summary>参考入口与阅读范围</summary>

- 配置与模型限制：[中文 EPLB](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html)、[英文 EPLB][a-guide]；出现差异时，以固定代码与安装版本为准。
- MRv2 事务与组件职责：[固定架构文档][a-design]。
- 用户提供的[源码课堂目录](https://eplb-mrv2-course-6d92.sharpcairn1.chatgpt.site/topics)和[华为社区设计分享](https://jx.huawei.com/community/comgroup/postsDetails?postId=f6de8986e0594f7fb4e4a96452c04491&type=freePost)作为扩展入口；正文中的实现判断均落到可核验的官方文档与固定源码。

</details>

[up-ep]: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/
[a-guide]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md
[a-design]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/docs/source/developer_guide/Design_Documents/model_runner_v2_eplb.md
[a-runner]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/fused_moe.py
[a-routed]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/routed_experts.py
[a-router]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/router/grouped_topk_router.py
[a-comm]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/moe_comm_method.py
[a-prepare]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/prepare_finalize.py
[a-dispatch]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/token_dispatcher.py
[a-mlp]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/moe_mlp.py
[a-shared]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ops/fused_moe/shared_experts.py
[a-controller]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/worker/v2/eplb.py
[a-state]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/distributed/eplb/eplb_state.py
[a-select]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ascend_forward_context.py
[a-sp]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/models/common/ops/sequence_parallel.py
[a-config]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/ascend_config.py
[a-offcfg]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/distributed/expert_transfer/expert_offload_config.py
[a-offmgr]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/distributed/expert_transfer/expert_offload_manager.py
[a-offmethod]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/vllm_ascend/distributed/expert_transfer/expert_offload_method.py
[a-test]: https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/tests/e2e/pull_request/four_card/test_qwen3_mrv2_eplb.py
[v-runner]: https://github.com/vllm-project/vllm/blob/6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8/vllm/model_executor/layers/fused_moe/runner/moe_runner.py
[v-state]: https://github.com/vllm-project/vllm/blob/6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8/vllm/distributed/eplb/eplb_state.py
[v-async]: https://github.com/vllm-project/vllm/blob/6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8/vllm/distributed/eplb/async_worker.py
[s-moe]: https://github.com/sgl-project/sglang/tree/48177212585eeaabca4db7e434c00a9c8a7ae604/python/sglang/srt/layers/moe
[s-paged]: https://github.com/sgl-project/sglang/blob/48177212585eeaabca4db7e434c00a9c8a7ae604/docs/docs/advanced_features/paged_experts.mdx
