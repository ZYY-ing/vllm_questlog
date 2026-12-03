# Atlas 850E 上的 Ascend950DT Decode profiling 日志

2026 年 12 月 2 日至 3 日，单机 8 卡 Decode 压测期间，profiling 接口返回 HTTP 200，设备侧未生成 kernel 原始记录。[故障记录](../../ascend950dt-decode-profiling.md)

| 目录 | 来源及内容 |
| --- | --- |
| [network-collection](network-collection/npu_log_collect_20261203174911/) | 12 月 3 日 17:49 执行 `npu_log_collect.sh -l` 后，从宿主机外层包提取的内层归档。实际数据目录为 `network_info_data_20261203174912/`。 |
| [device-errors](device-errors/prof_open-matches.txt) | NPU0、NPU7 的 3 份设备应用日志。两次快照收录了相同的 3 条 `prof_open` 错误，摘录中保留了 6 个源位置和行号。 |
| [msnpureport](msnpureport/startup-matches.txt) | 12 月 2 日 23:10:57 全卡导出。8 张卡均有读取 `crypto_mode` 失败、获取 `cc_mode` 失败和禁用 profiling 驱动的启动记录。 |
| [msprof](msprof/) | 单卡独立探针的控制台日志及设备通道错误日志。 |

在本目录下运行以下命令可复核网络采集包中的 NPU0 报错。

```bash
A=network-collection/npu_log_collect_20261203174911/ascend_log_20261203174911.tar.gz
D=ascend_log_20261203174911/network_info_data_20261203174912
F=2026-12-03-17-50-55/slog/dev-os-0/debug/device-app-729915/device-app-729915_20261203003256831.log
tar -xOzf "$A" "$D/$F" | grep -nF 'Failed to open the prof device file'
```

从 GitHub 下载后可在本目录执行 `sha256sum -c SHA256SUMS` 核对文件。
