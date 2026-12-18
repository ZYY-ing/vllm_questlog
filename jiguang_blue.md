如果此时TTFT已满足要求，测试结束，记录数据即可
若此时TTFT不满足要求，继续往下降请求频率，反复测试直到TTFT达标即可，这里可以二分着调试，
如 2.4 --> 1.2(仍不满足，继续降请求频率) -->0.6；
2.4 --> 1.2(满足，可以往上加请求频率) -->1.8，
直到达成TTFT约束的80%

环境要求：Linux/WSL2 + Docker（Compose V2）

安装部署：获取代码，配置环境变量并准备镜像，执行一键启动脚本

git clone https://gitcode.com/AECG/AiClusterHub.git
cd AiClusterHub
cp .env.example .env          # 修改数据库密码、JWT密钥等安全配置
./scripts/build-unified-images.sh   # 或向团队索取预构建镜像tar后 ./scripts/load-backend-image.sh
bash ./scripts/start-dev.sh
访问平台：浏览器打开 https://localhost/（自签证书需信任），登录后从侧边栏进入各子应用使用。

生产部署：先执行 ./scripts/build-all-frontend.sh 构建前端，再执行 ./scripts/start-prod.sh 启动。



https://github.com/aaaakai/vllm-ascend/commit/925065ecf99d6ee7648bccdc8b1210725fb4f303



88
48
32
8
90
94
102
64
10
61
83
113
162
186
89
129
33
166
160
80
110
152
126
128
34
35
175
44
4
135
106
177


FiPoolKeyIndexer	FiPoolKeyIndexer	MIX_AIC	"1797576454298829.597	"	72.168	0	24	48	"8,6,16,128;130170,16,1,128;8,6,16;8,6,16;130170,16,1;8,4096;2176"	DT_FLOAT8_E4M3FN;DT_FLOAT8_E4M3FN;FLOAT;FLOAT;FLOAT;INT32;INT32	ND;ND;ND;ND;ND;ND;ND	"8,6,2048;32,16"	INT32;INT32	ND;ND
aclnnInplaceCopy_CastAiCore_Cast	Cast	AI_VECTOR_CORE	"1797576454298901.787	"	3.668	0.082	56	0	"8,6,2048"	INT32	NCL	"8,6,2048"	INT64	NCL
aclnnLtScalar_LessAiCore_Less	Less	AI_VECTOR_CORE	"1797576454298905.477	"	1.23	0.082	1	0	"8,6,1;"	INT64;INT64	NCL;ND	"8,6,1"	BOOL	ND
aclnnInplaceMaskedFillScalar_MaskedFillAiCore_MaskedFill	MaskedFill	AI_VECTOR_CORE	"1797576454298906.729	"	4.391	0.02	24	0	"8,6,2048;8,6,1;"	INT64;BOOL;INT64	NCL;NCL;ND	"8,6,2048"	INT64	ND
_gather_paged_field	_gather_paged_field	AI_VECTOR_CORE	"1797576454298911.142	"	94.241	0.109	56	0	N/A	N/A	N/A	N/A	N/A	N/A
_prepare_c8_candidates	_prepare_c8_candidates	AI_VECTOR_CORE	"1797576454299005.405	"	5.909	0.009	48	0	N/A	N/A	N/A	N/A	N/A	N/A
Hy4KvQuantSparseFlashAttention	Hy4KvQuantSparseFlashAttention	MIX_AIC	"1797576454299011.336	"	58.693	0	24	48	"48,1,32,576;48,2048,1,656;48,1,1,2048;32;48"	DT_BF16;DT_FLOAT8_E4M3FN;INT32;FLOAT;INT32	ND;ND;ND;ND;ND	"48,1,32,512"	DT_BF16	ND
![Uploading image.png…]()



.36/.37 的跨机 KV 传输走 MooncakeConnectorV2 → MemFabric → DEVICE_URMA。P/D 两端共 28 条引擎初始化记录都确认了这个协议。两端都设了 MF_DEVICE_URMA_ENABLE_UBOE=1，但 D 端有 hccn_tool no valid ipaddr 警告，现有日志还不能确认实际物理链路是 UBoE 还是原生 UB。请求转发走 HTTP，日志里的 tcp:// 是 MemFabric 的协调地址。
