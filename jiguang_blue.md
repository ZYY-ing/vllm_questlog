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
