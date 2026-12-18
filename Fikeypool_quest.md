# 针对代码 <https://gitcode.com/Ascend/flashinfer-ascend/pull/78> 中FiPoolKeyIndexer的接入替换QuantLightningIndexerV2算子的优化问题

## 问题1：

### 现象：

QuantLightningIndexerV2和FiPoolKeyIndexer后面会有fallback处理

| Name | Input Shapes |
| --- | --- |
| `QuantLightningIndexerV2` | `"1,3088,16,128;1,33281,1,128;1,3088,16;1,3088,16;1,33281,1;;;;1;1;;;1024;"` |
| `_mask_group_ids` | `"3088,511"` |
| `aclnnSort_SortAiCoreForDavid_Sort` | `"3088,511"` |
| `_expand_group_rows` | `"3088,511;3088,4"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"33285,128"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"15,16,128"` |
| `aclnnMatmul_TransposeAiCore_Transpose` | `"15,16,128;3"` |
| `aclnnMatmul_MatMulV3Common_MatMulV3` | `"240,128;33285,128"` |
| `_fuse_partial_index_scores` | `"16,15,33285;15,16;15"` |
| `aclnnTopkV2_TopkV2AiCoreForDavid_TopKV2` | `"15,33285;"` |
| `_mask_partial_topk_indices` | `"15,511;15,511"` |
| `aclnnSort_SortAiCoreForDavid_Sort` | `"15,511"` |
| `_expand_partial_index_candidates` | `"15,511;15"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"15,2048"` |
| `aclnnCat_ConcatD_ConcatD` | `"3088,2048;15,2048"` |
| `Hy4KvQuantSparseFlashAttention` | `"1,3103,32,576;1,133141,1,656;1,3103,1,2048;32;"` |

| Name | Input Shapes |
| --- | --- |
| `FiPoolKeyIndexer` | `"1,592,16,128;1,33282,1,128;1,592,16;1,592,16;1,33282,1;1,1;2176;1,1;1,1;1,1"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"33285,128"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"11,16,128"` |
| `aclnnMatmul_TransposeAiCore_Transpose` | `"11,16,128;3"` |
| `aclnnMatmul_MatMulV3Common_MatMulV3` | `"176,128;33285,128"` |
| `_fuse_partial_index_scores` | `"16,11,33285;11,16;11"` |
| `aclnnTopkV2_TopkV2AiCoreForDavid_TopKV2` | `"11,33285;"` |
| `_mask_partial_topk_indices` | `"11,511;11,511"` |
| `aclnnSort_SortAiCoreForDavid_Sort` | `"11,511"` |
| `_expand_partial_index_candidates` | `"11,511;11"` |
| `aclnnInplaceCopy_CastAiCore_Cast` | `"11,2048"` |
| `aclnnCat_ConcatD_ConcatD` | `"592,2048;11,2048"` |
| `Hy4KvQuantSparseFlashAttention` | `"1,603,32,576;1,133140,1,656;1,603,1,2048;32;"` |

### 原因：

原 HY4 代码统一定义了：

```python
QUERY_CHUNK = 16
```

它是模型 Attention 的分块粒度，QLI 的 dispatch、batch 合并和因果可见长度计算都基于这个粒度。例如：

```python
visible = first_visible + rows - 16
```

例如

QuantLightningIndexerV2这次 Prefill 请求共有 3103 个 Query

当前 HY4 接入代码按照 16 个 Query token 的倍数分组：

- 前 3088 = 193 × 16 个 token，使用 FiPoolKeyIndexer。
- 剩余 15 个 token，进入原来的 partial Prefill Indexer 路径

FiPoolKeyIndexer这次 Prefill 请求共有 603 个 Query token。

当前 HY4 接入代码按照 16 个 Query token 的倍数分组：

- 前 592 = 37 × 16 个 token，使用 FiPoolKeyIndexer。
- 剩余 11 个 token，进入原来的 partial Prefill Indexer 路径。

## 问题2：shape对不上

### 现象：

通过分析接入前后的kernel_detail.csv 发现两个算子的shape对不上 而且是动态变化的

| Name | Input Shapes |
| --- | --- |
| `QuantLightningIndexerV2` | `"1,992,16,128;1,32199,1,128;1,992,16;1,992,16;1,32199,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,3088,16,128;1,33281,1,128;1,3088,16;1,3088,16;1,33281,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,4096,16,128;1,33224,1,128;1,4096,16;1,4096,16;1,33224,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,4096,16,128;1,33224,1,128;1,4096,16;1,4096,16;1,33224,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,3840,16,128;1,32911,1,128;1,3840,16;1,3840,16;1,32911,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,3840,16,128;1,32911,1,128;1,3840,16;1,3840,16;1,32911,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,2608,16,128;1,32603,1,128;1,2608,16;1,2608,16;1,32603,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,1376,16,128;1,32295,1,128;1,1376,16;1,1376,16;1,32295,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,2704,16,128;1,33281,1,128;1,2704,16;1,2704,16;1,33281,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,1376,16,128;1,32295,1,128;1,1376,16;1,1376,16;1,32295,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,1376,16,128;1,32295,1,128;1,1376,16;1,1376,16;1,32295,1;;;;1;1;;;1024;"` |
| `QuantLightningIndexerV2` | `"1,2704,16,128;1,33281,1,128;1,2704,16;1,2704,16;1,33281,1;;;;1;1;;;1024;"` |

| Name | Input Shapes |
| --- | --- |
| `FiPoolKeyIndexer` | `"1,592,16,128;1,33282,1,128;1,592,16;1,592,16;1,33282,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,3488,16,128;1,32824,1,128;1,3488,16;1,3488,16;1,32824,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,1824,16,128;1,33281,1,128;1,1824,16;1,1824,16;1,33281,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,2256,16,128;1,32516,1,128;1,2256,16;1,2256,16;1,32516,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,1008,16,128;1,32204,1,128;1,1008,16;1,1008,16;1,32204,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,3072,16,128;1,33284,1,128;1,3072,16;1,3072,16;1,33284,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,4096,16,128;1,33231,1,128;1,4096,16;1,4096,16;1,33231,1;1,1;2176;1,1;1,1;1,1"` |
| `FiPoolKeyIndexer` | `"1,4096,16,128;1,33231,1,128;1,4096,16;1,4096,16;1,33231,1;1,1;2176;1,1;1,1;1,1"` |

### 原因：

服务拉起脚本配置的max_batch_token=4096 是每个 DP worker 一次调度的 token budget，调度器可以用多个请求共同填满这个预算。

此次 profiling 的实际请求分配如下：

| DP0 采到的一步 | 基线 QLI | 接入后 PKI |
| --- | --- | --- |
| 本步两个请求各分到多少个新 token | 993 + 3103 = 4096 | 603 + 3493 = 4096 |
| 第一个请求如何执行 | 992 进 QLI，余 1 走尾段 | 592 进 PKI，余 11 走尾段 |
| 第二个请求如何执行 | 3088 进 QLI，余 15 走尾段 | 3488 进 PKI，余 5 走尾段 |

为什么会进行以上拆分的直接原因是：一个请求可能只差几百个 token 就做完 Prefill，而这一轮还能算 4096 个。vLLM 会把剩余名额分给另一个请求。

拿你看到的 592 举例。接入后的 DP0 在这一轮处理了两个请求：

| 请求 | 这一轮开始前已处理 | 这一轮处理 | 这一轮结束时 |
| --- | --- | --- | --- |
| A | 132537 | 603 | 133140，到达这条 prompt 的末尾 |
| B | 127808 | 3493 | 131301，后面还有 token 待处理 |

请求 A 只剩 133140 − 132537 = 603 个 token。这一轮总预算是 4096，另一个请求 B 用了 4096 − 603 = 3493 个。然后才轮到 HY4 调算子：A 的 603 个 token 中，592 个能凑成完整的 16 行块，剩下 11 个走尾段。所以你在 FiPoolKeyIndexer 那一行看到的是 592。

为什么基线拆成另一组数？ 基线那一秒采到的请求进度不同。其中一条已经处理到 130038，距它的 prompt 末尾 133141 还差 3103 个，于是这一轮两个请求各用了 3103 和 4096 − 3103 = 993 个。这个 993 再按 16 行分派，就得到你在 QuantLightningIndexerV2 里看到的 992

所以，变化的是采样时请求还剩多少 token。两次独立压测都固定了每轮预算 4096，但没有固定采样时每条请求已算到哪里。一次碰到剩 603 的请求，另一次碰到剩 3103 的请求，分配自然不同。

如果用的输入128k的测试case 能被4096整除 每次的shape会更稳定，前提是每条请求实际需要做 Prefill 的 token 数能被 4096 整除。

## 问题3：kernel_detail.csv中的input shape 怎么阅读？

例如 FiPoolKeyIndexer的 `"1,592,16,128;1,33282,1,128;1,592,16;1,592,16;1,33282,1;1,1;2176;1,1;1,1;1,1"`

| 序号 | CSV 中的 shape | 设备入参 | 在这次调用中的含义 |
| --- | --- | --- | --- |
| 1 | `1,592,16,128` | `query` | FP8 Query。1 个请求 × 592 个新 Query token × 16 个索引头 × 每头 128 维。 |
| 2 | `1,33282,1,128` | `pool_key` | FP8 池化 Key。1 个请求 × 33282 个完整 Key 池 × 1 个 Key 头 × 128 维。每 4 个原始 token 组成一个池。 |
| 3 | `1,592,16` | `weights` | FP32 打分权重。每个 Query 的每个索引头一个权重，用于合并各头的分数。 |
| 4 | `1,592,16` | `q_descale` | FP32 Query 反量化系数。每个 Query、每个索引头一个系数。 |
| 5 | `1,33282,1` | `k_descale` | FP32 Key 反量化系数。每个完整池、每个 Key 头一个系数。 |
| 6 | `1,1` | `block_table` | 页表参数位。这次传入连续布局的 Key，runner 填一个 [1,1] 占位张量，内核在此模式下不读取页表。 |
| 7 | `2176` | `metadata` | 长度固定为 2176 个 INT32 元素的一维张量，存放位置与调度计划。这个数字与 Query token 数无关。 |
| 8 | `1,1` | `tail_words` | 存放 pool_tail_k，即末尾未凑满一个 4-token 池的 token 数，取值 0～3。1,1 描述存储形状。 |
| 9 | `1,1` | `q_words` | 可选有效 Q 长度的参数位。本次适配省略显式 actual_seq_q，runner 复用尾数张量占位，有效 Q 长按输入维度取 592。 |
| 10 | `1,1` | `k_words` | 可选有效 K 池数的参数位。本次省略显式 actual_seq_k，同样复用占位，有效 K 池数按输入维度取 33282。 |

上面的信息需要结合数据类型、算子接口定义和实际传入的 Layout ；例如参考 https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/API/aolapi/context/ops-transformer/torchapi_quant_lightning_indexer.md 接口文档可对照
