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





.36/.37 的跨机 KV 传输走 MooncakeConnectorV2 → MemFabric → DEVICE_URMA。P/D 两端共 28 条引擎初始化记录都确认了这个协议。两端都设了 MF_DEVICE_URMA_ENABLE_UBOE=1，但 D 端有 hccn_tool no valid ipaddr 警告，现有日志还不能确认实际物理链路是 UBoE 还是原生 UB。请求转发走 HTTP，日志里的 tcp:// 是 MemFabric 的协调地址。
