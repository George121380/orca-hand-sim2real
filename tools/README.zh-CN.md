[English](README.md) · **中文**

# 调试工具

## `sts3215`：舵机总线驱动和命令行

一个很小、只依赖 `pyserial` 的飞特 STS/SMS 总线舵机驱动，按协议表自己实现，没有封装厂家 SDK。仓库里其他所有和手通信的
工具都用它。

- 普通写入都会读回寄存器校验（不依赖舵机的应答级别设置）；
- 字节流解码能处理噪声、校验错误、分片读取，以及会回显发送内容的转接板；
- 用广播 `SYNC_WRITE` 连续下发目标、用 `SYNC_READ` 读状态：1 Mbps 总线上 17 个位置可以读到 **345 Hz**
  （逐个读只有 59 Hz）；
- 支持多圈模式的符号位置、遥测解码（电流 mA、负载、故障位）；
- 带保护的改 ID（解锁 EEPROM、写入、读回、对应答的那个 ID 重新上锁）。

```bash
pip install -e tools/sts3215
orca-servo scan                     # 扫描 ID 1-17：型号、固件、位置、电压、温度、故障
orca-servo monitor                  # 用 SYNC_READ 实时刷新的状态表
orca-servo info 3                   # 单个舵机的配置寄存器和遥测
orca-servo set-id 1 7               # 总线上只能接这一个舵机
orca-servo off                      # 广播卸力
```

测试用一个模拟舵机运行（`tests/test_sts3215.py`），包括协议文档里的标准报文。

## `bench`：STS3215 在这只手上实际能做到什么

[`bench/actuator_bench.py`](bench/actuator_bench.py) 每次驱动一个手指关节，依次做台阶、全行程（行程的 10% ↔ 90%）和
正弦扫频，以约 1 kHz 记录位置、速度、电流和电压。[`bench/analyze.py`](bench/analyze.py) 计算阶跃和正弦指标，
[`bench/plot.py`](bench/plot.py) 画出下面的图。16 个关节的原始记录都在 [`bench/data/raw`](bench/data/raw)（3.8 MB），
不接手也能重跑分析。

![阶跃响应](../docs/media/actuator_step.png)

![跟踪带宽](../docs/media/actuator_bandwidth.png)

16 个手指舵机的表现几乎一样，限制来自固件而不是负载（空载、12 V、固件 3.10）：

| | |
|---|---|
| 开始动之前的死区时间 | 80 ms（各关节 74–85 ms） |
| 加速度 | 封顶约 5000 ticks/s²，加速度寄存器设多少都一样 |
| 全行程峰值速度 | 1800–1900 ticks/s（侧摆关节行程短，1450–1600） |
| 80% 行程到 90% 位置的时间 | 470–710 ms |
| 最终位置 | 比目标少走 1–6 ticks，没有超调 |
| ±60 ticks 正弦，保留的幅度 | 1 Hz 0.96、2 Hz 0.78、3 Hz 0.30、6 Hz 0.06 |
| ±150 ticks 正弦 | 1 Hz 0.97、2 Hz 0.24 |
| 八根手指同时动 | 速度不变；电源电压从 12.3 V 降到 11.9 V |

幅度越大损失越多，说明舵机是速率受限的，而不是线性滤波器。用"45 ms 延迟 + 加速度和速度上限"的模型就能复现：多出来的
35 ms "死区"只是以 5000 ticks/s² 加速走完最初 3 个 tick 需要的时间。方块策略就是用这个模型训练的
（[`algorithms/cube_reorientation/orca_rl/servo.py`](../algorithms/cube_reorientation/orca_rl/servo.py)）。

```bash
python bench/actuator_bench.py --ranges ../hardware/config/joint_ranges_example.json --out bench/data/raw_new
python bench/analyze.py bench/data/raw_new       # 输出 report.json、per_joint.csv
python bench/plot.py                             # 用 bench/data 画图
```

## 相机录制

[`hand_align/recorder.py`](../algorithms/real2sim_alignment/hand_align/recorder.py) 同时录多台 RealSense，保存 JPEG 时
同时记下主机时间和相机的全局时间戳，事后可以和舵机读数逐帧对上。对齐采集会把它作为子进程启动。
