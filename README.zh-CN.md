[English](README.md) · **中文**

# ORCA Hand 飞特版

用 17 个低成本飞特 STS3215 总线舵机重新搭建的 [ORCA Hand](https://www.orcahand.com) v1（17 自由度腱绳驱动灵巧手），
以及测量这只手、把它和官方 MuJoCo 模型对齐的工具，和在它上面做的学习实验。

<p align="center">
  <img src="docs/media/cube_hero.webp" width="100%" alt="真手把方块翻到随机的目标朝向">
</p>

**x1**

*真手把一个 55 mm 方块翻到随机的目标朝向，原速播放：这一段是某次运行里的第 4 到第 8 个目标，那次运行 65 秒内连续完成 8 个。
策略只在仿真里训练。彩色面：每台相机根据二维码跟踪到的方块位姿；右上角：当前目标，完成时会飞到方块上。
[另一次运行的完整视频](docs/media/cube_real_p16_8goals.mp4)（90 秒 8 个目标）·
[怎么做的](algorithms/cube_reorientation/README.zh-CN.md)。*

## 包含什么

| | | 真手 | 仿真 |
|---|---|---|---|
| [**硬件**](hardware) | 物料清单（约 2,230 元）、9 个适配 STS3215 的打印件、舵机对照表、搭建经验 | 已搭建并在使用 | |
| [**舵机工具**](tools) | 自研 STS3215 驱动和命令行（同步读 345 Hz），16 个手指舵机的台架测量 | 已实测 | |
| [**真机-仿真对齐**](algorithms/real2sim_alignment) | 只用照片求出 16 个关节的"读数→关节角"映射和两台相机位姿 | 轮廓误差 1.4 px（约 0.4 mm） | |
| [**翻转方块**](algorithms/cube_reorientation) | 基于实测舵机模型的 GPU PPO，用规划器串联基本动作 | 90 秒内连续完成 8 个随机目标；平均每分钟 3.6 个 | 每分钟 20.9 个目标，掉落 0.6% |
| [**遥操作与手势**](algorithms/teleop_and_gestures) | 摄像头 → MediaPipe → ORCA 重定向；PPO 手势跟踪 | 未测试 | 实时 19 FPS；手势成功率 100% |
| [**转笔**](algorithms/pen_spinning) | 两次尝试和得到的教训 | 未达成 | 30° 转动成功率 81% |

## 亮点

**用照片标定，手指上不贴任何标记。** 每个舵机走完自己的行程，两台相机同时录像；把未修改的官方模型渲染到照片上，
用光束平差一次求出 16 条关节直线和两台相机位姿（解析雅可比、Huber 损失、14 个工作进程，约 14 分钟）。没参与标定的随机
姿态和标定姿态一样准；同一轮计算还能判断手本身自上次标定以来有没有变化。

![真手与叠加的仿真模型](docs/media/align_random.gif)

*这些随机姿态没有参与标定。彩色线是官方 MuJoCo 模型，姿态由舵机读数经过标定好的关节映射换算得到。*

**舵机模型来自实测，不是猜的。** 80 ms 死区时间、固件限制的 5000 ticks/s² 加速度、1900 ticks/s 最高速度、2 Hz 时
保留 0.78 的幅度。"延迟 + 速率限制"的模型在幅度上与真机相差不超过 0.04；方块策略就是在这个模型上训练的。

![舵机阶跃响应](docs/media/actuator_step.png)

**一个一个找出仿真和真机的差距。** 第一次真机测试大约 13 次运行只完成 3 个基本动作。把真机指令放进仿真重放、逐帧对比之后，
找到了原因：拇指指尖掉了一块硅胶垫；仿真里的策略靠“抛”方块来翻面，而真手做不到；还有策略很少见过的起始朝向。改掉这些之后，
真手 90 秒内连续完成 8 个随机目标，平均每分钟 3.6 个（仿真里是 20.9 个）。方块目录里写了哪些改动有用、哪些没用，以及剩下的
失败原因：方块会慢慢往指尖方向漂。

| 仿真 | 真手（65 秒连续 8 个目标，4 倍速） |
|---|---|
| ![仿真中的方块](docs/media/cube_sim.gif) | ![真手上的方块](docs/media/cube_real_8in65.gif) |

## 目录结构

```
hardware/                       物料清单、打印件（STL）、舵机对照表、寄存器快照
tools/
  sts3215/                      舵机总线驱动 + `orca-servo` 命令行
  bench/                        舵机台架测试、分析脚本、16 个关节的原始记录
algorithms/
  real2sim_alignment/           `hand_align`：采集、轮廓光束平差、报告
  cube_reorientation/           `orca_rl` 训练、导出的策略、真机运行、可打印方块
  teleop_and_gestures/          `orca_feetech`：仿真、RGB 遥操作、PPO 手势
  pen_spinning/                 转笔实验总结
scripts/bootstrap.py            把固定版本的 ORCA 上游（模型、重定向器）下载到 .upstream/
docs/media/                     说明文档用到的图片和视频
tests/                          不需要硬件和 GPU 的单元测试
```

## 快速开始

```bash
git clone https://github.com/George121380/orca-hand-sim2real.git
cd orca-hand-sim2real
python scripts/bootstrap.py                  # 固定版本的 ORCA 官方模型和工具

pip install -e tools/sts3215                 # 和舵机通信
orca-servo scan

pip install pytest numpy opencv-python-headless pyserial
pytest                                       # 41 个测试，不需要硬件
```

`algorithms/` 下每个目录都有自己的说明，写明依赖和命令。测试环境：Ubuntu 22.04（台架电脑，训练用 RTX 4090）和
macOS（仿真、遥操作）。

## 致谢

手的设计、MuJoCo 模型和重定向器来自 [ORCA Hand 项目](https://www.orcahand.com)（[GitHub](https://github.com/orcahand)）。
使用了 [MuJoCo](https://mujoco.org)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)、
[MediaPipe](https://developers.google.com/mediapipe) 和 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)。

## 许可

代码：[MIT](LICENSE)。[`hardware/`](hardware) 中的硬件文件：[CC BY-NC-SA 4.0](hardware/LICENSE)，作为 ORCA Hand
设计的衍生作品。
