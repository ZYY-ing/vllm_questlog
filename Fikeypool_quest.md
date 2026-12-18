问题1：
QuantLightningIndexerV2  和  FiPoolKeyIndexer 后面会有fallback 处理

原 HY4 代码统一定义了：
QUERY_CHUNK = 16
它是模型 Attention 的分块粒度，QLI 的 dispatch、batch 合并和因果可见长度计算都基于这个粒度。例如：
visible = first_visible + rows - 16

问题2：shape对不上  
