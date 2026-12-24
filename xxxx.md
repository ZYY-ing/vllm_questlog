https://github.com/vllm-project/vllm-ascend/actions/runs/51386395347 


1.芯片型号
2.hisi代码分支
3.DC形态日志：/root/ascend/log,msnpureport -f,msnpureport -t 5产物,msnpureport工具打屏日志,host侧/var/log/messages（ubuntu环境）或者/var/log/syslog（euler环境）
4.MDC形态日志：
/home/mdc/var/log/hisi_logs/device-0/，/home/mdc/var/log/debug/，/home/mdc/var/log/debug/TOOLS_*.log，
/home/mdc/var/log/debug/DRV_*.log，/home/var/log/hisi_kernel/driver_kernel.log，/home/mdc/var/log/debug/device-0/device-0_*.log

## 37 号机实测结果（2026-12-03，北京时间）

单机 8 卡 Decode 压测期间，设备侧 profiling 无法取得采集通道。本次按 Atlas 850E 宿主机的 DC 形态采集。**最直接的证据来自 `msnpureport -t 5` 及故障时段的宿主日志**。前者记录了驱动为何禁用，后者记录了探针访问设备通道时的失败。

| 所需信息 | 现场结果 |
| --- | --- |
| 芯片及板型 | 8 张卡均为 Ascend950DT，芯片版本 V120，板型 IT23HMDB_D22，固件 7.0.9.1.b100，驱动 25.6.rc3.1。[逐卡查询](diagnostics/ascend950dt-dc-20261203/info/boards.txt) |
| HiSilicon 代码分支 | 未能从安装包元数据和本次设备导出中确认。可供平台方反查的标识为驱动内部版本 `V100R001C12SPC105B200`、驱动构建日期 `2026-10-31` 和上述固件版本。仍需维护方从对应发布包的构建清单确认分支及提交号。[驱动版本](diagnostics/ascend950dt-dc-20261203/info/version.info) · [构建信息](diagnostics/ascend950dt-dc-20261203/info/build.info) |
| DC 宿主系统 | Huawei Atlas 850E，openEuler 24.03 LTS-SP3。本机写入 `/var/log/messages`，`/var/log/syslog` 不存在。[系统版本](diagnostics/ascend950dt-dc-20261203/info/os-release) |
| MDC 路径 | 宿主机未发现清单中的 `/home/mdc/var/log/hisi_logs/device-0/`、`/home/mdc/var/log/debug/` 或 `/home/var/log/hisi_kernel/driver_kernel.log`，因此没有对应的 TOOLS、DRV、device-0 日志可交付。DC 的 `-f` 产物内含 `hisi_logs/device-0/`。此项路径检查的范围为宿主机。 |

### DC 日志与采集结果

| 来源 | 附件及对应现象 |
| --- | --- |
| `msnpureport -t 5` | [完整产物](diagnostics/ascend950dt-dc-20261203/msnpureport-t5.tar.gz) · [打屏日志](diagnostics/ascend950dt-dc-20261203/info/msnpureport-t5.console.log) · [8 卡关键行及行号](diagnostics/ascend950dt-dc-20261203/info/device-startup-matches.log)。19:05:00 开始，退出码 0，导出 152 个文件。8 张卡均出现 `crypto_mode=` 缺失、`Failed to get cc_mode via soc resmng` 和 `prof drv is disabled`。 |
| `msnpureport -f` | [完整产物](diagnostics/ascend950dt-dc-20261203/msnpureport-f.tar.gz) · [打屏日志](diagnostics/ascend950dt-dc-20261203/info/msnpureport-f.console.log)。19:04:57 开始，退出码 0，导出 795 个文件，包含设备 slog、message 和 hisi_logs，可供平台方交叉排查。[本机工具参数说明](diagnostics/ascend950dt-dc-20261203/info/msnpureport-help.txt) |
| `/root/ascend/log` | [宿主机完整目录](diagnostics/ascend950dt-dc-20261203/host/ascend-log.tar.gz) · [宿主探针关键行](diagnostics/ascend950dt-dc-20261203/info/host-profiler-matches.log) · [容器 z00949185_hy4f 的同名目录](diagnostics/ascend950dt-dc-20261203/host/ascend-log-8d-container.tar.gz)。宿主探针在 12 月 3 日 00:40:49 记录了 NPU0 的 `ret=62` 和 `Failed to GetAllChannels`。 |
| 宿主 syslog | [故障时段的轮转日志](diagnostics/ascend950dt-dc-20261203/host/messages-20261203.gz) · [96 行 profiling 匹配记录](diagnostics/ascend950dt-dc-20261203/host/messages-20261203.profiling.log) · [采集时的当前日志](diagnostics/ascend950dt-dc-20261203/host/messages.gz)。轮转文件里 00:38 的探针记录覆盖设备 0–7。当前文件按相同条件检索为 0 行。 |

37 宿主机原始采集目录为 `/home/z00949185/hy4-flash/logs/dc-profile-support-hS2YVj/`。附件解包前可在附件目录运行 `sha256sum -c SHA256SUMS`。[附件与校验清单](diagnostics/ascend950dt-dc-20261203/)


[root@localhost ~]# npu-smi info -t board -i 1 | egrep -i "software|firmware"
egrep: warning: egrep is obsolescent; using grep -E
	Software Version               : 25.6.rc3.1
	Firmware Version               : 7.0.9.1.b100
