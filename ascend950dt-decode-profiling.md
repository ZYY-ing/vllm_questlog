# Ascend 950DT：8 卡 Decode profiling 缺少 NPU kernel 事件

2026-12-02，HY4 Flash，单机 8 卡 Decode。驱动版本为 `25.6.rc3.1`，NPU0 报告固件 `7.0.9.1.b100`，服务使用 CANN `9.3.0.P257`。

## 现象与交叉验证

| 采集方式 | 测试结果 | Profiling 结果 |
|---|---|---|
| vLLM Torch profiler | AISBench 128/128 条成功。开始采集时，每个 D 实例有 4 个在途请求。8 个实例的 start/stop 均返回 HTTP 200。 | CPU 和 NPU activity 均已启用。生成了 Host 数据和 `trace_view.json`，但设备侧缺少 kernel 原始记录，离线解析报告 kernel 字典为空。 |
| 独立运行 `msprof 26.3.0` | 在 NPU0 上对初值为 1 的向量连续加 1 共 8 次，同步后读回 9.0。 | `msprof` 退出码为 0，但 `device_0/data` 中非空文件为 0，设备任务记录为 0。独立进程也报 `Failed to GetAllChannels`。 |

发生场景	HY4 Flash 单机 8 卡 Decode 推理。AISBench 32 并发压测期间，8 个 D 实例的 start_profile 和 stop_profile 均返回 HTTP 200，但采集结果缺少 NPU kernel 事件。单卡 msprof 独立测试也复现了该问题。
芯片类型	Ascend950DT，芯片版本 V120，板型 IT23HMDB_D22
框架及版本	torch_npu 2.10.0.post7，配套 PyTorch 为 torch 2.10.0+cpu
MindSpore	服务容器中未安装

## 关键日志

使用 `msnpureport report -t 1` 导出设备启动日志。8 张卡的 `system_info/dev-os-*/start_dmesg/start_dmesg_log.log` 都出现了以下顺序。这里摘录 NPU0 的消息，时间为设备启动后的秒数。

```text
8.810574  Get mode from cmdline. (key=cc_mode=; val=0)
8.810587  Find key in cmdline failed! (key=crypto_mode=)
8.810596  Unable to get crypto info from cmdline. (ret=-22)
8.939937  Failed to get cc_mode via soc resmng. (ret=-2)
8.939947  CPU is currently in confidential computing mode, and prof drv is disabled.
```

在线采集开始时，8 个 worker 均查询设备通道失败。NPU0 的 worker 和设备日志分别记录了以下消息。

```text
prof_drv_get_channels: Failed to get channels. (dev_id=0, ret=62)
JobDeviceSoc::StartProf: Failed to GetAllChannels, devIndexId: 0
prof_open: Failed to open the prof device file. (error=2)
```

## 原因与处理状态

设备 OS 的启动参数含 `cc_mode=0`，缺少 `crypto_mode=`。本机配套驱动源码 `dms_cc_info.c` 第 387–390 行显示，DMS 读取 `crypto_mode` 失败时会提前返回，跳过第 407 行向 SoC 资源管理器登记 `cc_mode` 的调用。随后 profiling 驱动读取该值失败，在设备启动阶段就禁用了采集。这也解释了两种采集工具为何都能写出 Host 文件，却拿不到设备 kernel。日志中“confidential computing mode”的提示出现在读取失败之后，不能据此判定机器实际启用了机密计算。

**已定位，尚未修复。** 仍需平台维护方确认该板型的设备启动组件应如何传入 `crypto_mode`，或该版驱动是否应兼容该参数缺省。修复后先用单卡加法验证设备原始数据非空且能看到算子耗时，再复验 8 卡 Decode 的 kernel 时间线。




[ERROR] DRV(757716,acl_profile_probe):2026-12-03-00:40:49.932.967 [prof_event_comm.c:207][ascend][curpid:757716,758744][drv][prof][prof_event_submit_event_sync]Failed to submit event. (ret=62, dev_id=0, remote_pid=0, subevent_id=99).
[ERROR] DRV(757716,acl_profile_probe):2026-12-03-00:40:49.932.971 [prof_urma.c:26][ascend][curpid:757716,758744][drv][prof][prof_urma_get_channels]Failed to send get channel list event. (dev_id=0, ret=62)
[ERROR] DRV(757716,acl_profile_probe):2026-12-03-00:40:49.932.973 [prof_chan_list.c:203][ascend][curpid:757716,758744][drv][prof][prof_update_chan_list]Failed to get channels from adapt. (dev_id=0, ret=62)
[ERROR] DRV(757716,acl_profile_probe):2026-12-03-00:40:49.932.975 [prof_interface.c:128][ascend][curpid:757716,758744][drv][prof][prof_drv_get_channels]Failed to get channels. (dev_id=0, ret=62)
[ERROR] PROFILING(757716,acl_profile_probe):2026-12-03-00:40:49.932.977 [ai_drv_prof_api.cpp:62] (tid:758744) DrvGetChannels get channels failed, deviceId=0
[ERROR] PROFILING(757716,acl_profile_probe):2026-12-03-00:40:49.932.979 [ai_drv_prof_api.cpp:106] (tid:758744) DrvGetChannels failed, devId:0
[ERROR] PROFILING(757716,acl_profile_probe):2026-12-03-00:40:49.932.981 [job_device_soc.cpp:156] (tid:758744) [JobDeviceSoc::StartProf]Failed to GetAllChannels, devIndexId: 0
[ERROR] PROFILING(757716,acl_profile_probe):2026-12-03-00:40:49.932.989 [device.cpp:166] (tid:758744) Device(0) ctrl thread status failed

