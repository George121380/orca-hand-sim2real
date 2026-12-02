[English](README.md) · **中文**

# 掌内翻转方块

手心朝上，把一个每面都贴了 AprilTag 的 55 mm 方块翻到指定的面朝上。策略在仿真里训练，舵机模型来自实测数据，关节映射
来自[真机-仿真对齐](../real2sim_alignment)；之后在真手上运行，用两台相机跟踪方块。

| 仿真（策略 + 规划器，左边是目标姿态） | 第一次真机测试（向手腕方向翻，6.7 秒） |
|---|---|
| ![sim](../../docs/media/cube_sim.gif) | ![real](../../docs/media/cube_real.gif) |

## 方法

- **GPU 仿真**：MuJoCo Warp，4096 只手并行（单张 RTX 4090 约每秒 12 万步），使用 ORCA v1 官方掌心朝上场景，关节范围
  取自实测映射。
- **舵机模型来自实测**（[`orca_rl/servo.py`](orca_rl/servo.py)）：45 ms 死区时间、固件限制的 5000 ticks/s² 加速度和
  1900 ticks/s 速度上限、死区和回差，全部来自 [`tools/bench`](../../tools/bench)。把台架录下的指令在仿真里回放，
  1 / 2 / 3 Hz 的跟踪幅度和真机相差不超过 0.04（[`scripts/servo_check.py`](scripts/servo_check.py)）。
- **非对称 PPO**（[`orca_rl/ppo.py`](orca_rl/ppo.py)）：actor 只看真实系统能拿到的信息——关节读数、上一步的目标、
  以及模拟二维码跟踪器给出的方块位姿（带延迟、噪声和丢帧）；critic 额外看到物体的真实状态。动作是平滑后的绝对关节目标。
- **基本动作 + 规划器**：直接训练 24 个朝向时卡住了——手心朝上时几乎不可能把方块往指尖方向抬。于是让策略学三个基本动作
  （向手腕翻 90°、绕竖直轴转 ±90°），再用广度优先搜索把它们串起来，到达 24 个朝向中的任意一个
  （[`scripts/eval_planner.py`](scripts/eval_planner.py)）。
- **域随机化**：所有没测过的量都随机化——舵机刚度和力矩上限、阻尼、摩擦、方块质量、每个关节的编码器零点和比例、舵机延迟。

## 仿真结果

60 秒随机目标，测试用种子不参与训练，2048 只手，最终策略（[`exports/cube55-prim-final`](exports/cube55-prim-final)）：

| 条件 | 每分钟完成目标 | 每个目标用时（中位数） | 方块掉落 |
|---|---:|---:|---:|
| 标准随机化 | **20.9** | 2.9 s | 0.6 % |
| 名义物理参数，不随机化 | 22.1 | 2.8 s | 0.05 % |
| 力矩上限 1.0 N·m | 20.8 | 2.9 s | 2.2 % |
| 按真机舵机寄存器设置的不均匀力矩（峰值 0.3 N·m） | 18.2 | 3.1 s | 4.0 % |

每个基本动作的成功率约 98%。原始数据见 [`results/`](results)。

策略最敏感的是**各关节力矩不均匀**（真机舵机的 RAM 力矩上限按关节分别是 200、300 或 500）。上一版策略在这种条件下降到
每分钟 12.2 个；用"每个关节力矩随机打折"微调之后回到 18.2。

还有一个没解决的问题：其他参数都取名义值时，力矩上限恰好在 0.60–0.65 N·m 会让 17–39% 的回合掉方块，而 0.55 和
1.0 N·m 几乎不掉。其他参数一随机化，这个现象就被掩盖了。原因还没查清（[`results/force_anomaly`](results/force_anomaly)）。

## 真机上

整条链路已经跑通：两台 RealSense 跟踪方块（两路估计相差 2–3 mm），numpy 版策略和规划器以 20 Hz 运行，舵机模型预测的
关节角和真机相差 1–4°，安全停机正常。但任务成功率还没有迁移过来：**大约 13 次启动的测试里完成了 3 个基本动作**
（向手腕翻可以完成；±90° 转动卡在 30–45°），而同样设置下仿真每分钟能完成约 19 个目标。

我们认为差距来自（按可能性排序）：

1. MuJoCo 用手掌网格的凸包做碰撞，凸包把掌心的凹陷填高了最多 1 cm，仿真里方块的位置比真手上高。
2. 腱绳伸长：受力时手指被推回去，而编码器仍显示"到位"，恰好在需要用力的时候策略的观测是错的。

后续版本用手掌的凸分解和更软的关节（[`scripts/palm_decomp.py`](scripts/palm_decomp.py)），在改过的仿真里达到每分钟 15.4
个，但真机上还没有看到改善。

## 目录

| 路径 | 内容 |
|---|---|
| `orca_rl/` | 环境（`env.py`）、场景构建、舵机模型、手部参数、PPO、方块任务 |
| `scripts/` | `train.py`、`evaluate.py`、`eval_planner.py`、导出、舵机回放、压力测试、遮挡分析 |
| `params/hand_20261130/` | 发布的策略训练时用的关节映射和舵机响应 |
| `exports/cube55-prim-final/` | TorchScript actor、接口说明和训练 checkpoint |
| `deploy/` | 真机运行：numpy 策略、规划器、双相机二维码跟踪、标定、贴纸检查（[说明](deploy/README.md)） |
| `print/` | 55 mm 方块模型和二维码贴纸生成脚本 |

## 运行

```bash
python ../../scripts/bootstrap.py                    # 下载 ORCA 官方模型到 .upstream/
pip install -r requirements-train.txt                # torch、mujoco、mujoco-warp（需要 CUDA GPU）

# 评估发布的策略（60 秒随机目标）
python scripts/eval_planner.py --checkpoint exports/cube55-prim-final/checkpoint.pt --seconds 60 --video 1

# 训练：先学一个 90° 转动，再学三个基本动作
python scripts/train.py --stage yaw90 --worlds 4096 --updates 2000 --entropy 0 --init-logstd -1.2 --max-logstd -0.7 \
    --set '{"action_mode":"abs"}' --out runs/yaw90
python scripts/train.py --stage prim --init runs/yaw90/latest.pt --reset-logstd -1.2 --worlds 4096 --updates 20000 \
    --entropy 0 --max-logstd -0.7 --set '{"action_mode":"abs"}' --out runs/prim
```
