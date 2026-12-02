[English](README.md) · **中文**

# 掌内翻转方块

手心朝上，把一个每面都贴了 AprilTag 的 55 mm 方块翻到指定的面朝上。策略在仿真里训练，舵机模型来自实测数据，关节映射
来自[真机-仿真对齐](../real2sim_alignment)；之后在真手上运行，用两台相机跟踪方块。

| 真手，策略 p16：随机目标，某次运行里的第 4 到第 8 个目标，那次运行 65 秒内连续完成 8 个（[另一次运行的完整视频](../../docs/media/cube_real_p16_8goals.mp4)，90 秒 8 个目标） |
|---|
| <img src="../../docs/media/cube_hero.webp" width="100%" alt="real hand"> |

**x1**

彩色面：每一帧都用二维码重新估计的方块位姿。右上角：同一台相机视角下的目标姿态；完成一个目标时，它会飞到方块上。原速播放。

| 仿真（策略 + 规划器，左边是目标姿态） | 第一次真机测试，2026-12-01（向手腕方向翻，6.7 秒） |
|---|---|
| ![sim](../../docs/media/cube_sim.gif) | ![first real test](../../docs/media/cube_real.gif) |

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

**结果（2026-12-02）。** 目标在全部 24 种朝向里随机选取，策略 p16 两次在 90 秒内**连续完成 8 个目标**，14 次运行平均
每分钟 3.6 个（两个 checkpoint，15.8 分钟完成 56 个）。大部分目标需要向手腕方向翻，所以方块是真的被翻面，而不只是水平转动。
如果目标只限于绕竖直轴转 ±90°，旧一些的策略 90 秒内连续完成 13 个。每一次运行都列在
[`results/real_hand_20261202.md`](results/real_hand_20261202.md)。

第一次真机测试（2026-12-01）大约 13 次运行只完成 3 个基本动作。后来缩小差距的几件事，按作用大小排序：

1. **硬件：掉了一块硅胶垫。** 夜里测试时拇指指尖的硅胶垫掉了。把真机指令放进仿真重放，只去掉这一块垫、其余皮肤件仍按硅胶时，
   仿真和真机最吻合；闭环仿真里少了它，每分钟完成数从 12.4 降到 4.0。第一步是把它装回去。
2. **仿真里的策略在“抛”方块。** 把仿真里一次成功的翻转逐帧拆开看，方块被抬高约 17 mm，在空中 0.2 秒内转了 40°。真手做不到
   这一点：力气稍大方块就飞出去，稍小就被顶起 25–30° 又落回去，这正是之前的策略在真机上的表现。p15 在训练时，方块比静止高度
   高出 13 mm 以上、或转速超过 4 rad/s 就扣分，每一步关节目标最多变化 0.15 rad（和真机一致）。仿真里方块被抬起的时间减半，
   第一次真机运行就在 60 秒内完成了 4 个目标。
3. **没见过的起始朝向。** 训练时每个回合都从同一面朝上开始，其他朝向只有在翻转成功之后才会出现。一次从 ID2 朝上开始的运行里，
   p15 一动不动卡了 85 秒。p16 让回合从全部 24 种朝向开始。
4. **运行时的细节**（[`deploy/`](deploy)）：每一步关节目标最多变化 0.15 rad（原来有的步长达到 0.4–0.5 rad）；方块离当前子目标
   超过 120° 时重新规划，即使它斜靠在手指上；松开舵机之前先回到托住方块的休息姿势，方块留在手里直接接下一次；两次运行之间，
   方块离掌心 65 mm 以内会被自动拨回中间。

在真机上没有帮助的尝试：全部按 PLA 低摩擦训练（那个仿真里每分钟 11 个，真手 0 个）、更难的随机化（更软的关节、更小的力）、
把手腕固定往手腕方向倾斜（翻转变容易了，但水平转会把方块往侧面推出去）。加了“离开掌心中央扣分”的版本（p17）在仿真里让方块
更靠中间，但 4 次真机运行没有更好。

还没解决的问题：

- **往指尖方向漂。** p16 每一次提前结束的运行里，方块都是先往指尖方向离开掌心中央（x 方向 37–54 mm），然后从指尖那边掉下去。
- **翻转成功率和朝上的面有关。** 从 ID5 朝上开始的翻转 36 次只成功 13 次，其他面 50–78 %。仿真里没有这种差别，可能是打印出来的
  方块本身不对称（比如贴着打印平台的那一面）。

顺带测了手腕：17 号舵机的纯延迟 56–77 ms，8.8° 阶跃 0.25 秒到 90 %（0.5 / 1 / 2 Hz 跟随比例 0.97 / 0.95 / 0.64）；舵机每走
1 个刻度，手掌绕手腕轴转 0.0485°（[`deploy/tools/wrist_response.py`](deploy/tools/wrist_response.py)、
[`deploy/tools/wrist_calib.py`](deploy/tools/wrist_calib.py)）。运行程序可以让手腕保持倾斜，并把跟踪到的方块位姿换算到手掌坐标系
（`--wrist-tilt-deg`）。

## 目录

| 路径 | 内容 |
|---|---|
| `orca_rl/` | 环境（`env.py`）、场景构建、舵机模型、手部参数、PPO、方块任务 |
| `scripts/` | `train.py`、`evaluate.py`、`eval_planner.py`、导出、舵机回放、压力测试、遮挡分析 |
| `params/hand_20261130/` | 策略训练时用的关节映射和舵机响应 |
| `configs/` | 第一次真机测试之后各次训练的参数，以及得到 p16 的接力顺序（[说明](configs/README.md)） |
| `exports/cube55-p16/` | **真机上最好的策略**：TorchScript actor、运行时用的 numpy 策略、接口说明、checkpoint |
| `exports/cube55-prim-final/` | 第一次发布的策略（p6）：TorchScript actor、接口说明和训练 checkpoint |
| `results/` | 仿真评估结果和真机运行表（[2026-12-02](results/real_hand_20261202.md)） |
| `deploy/` | 真机运行：numpy 策略、规划器、双相机二维码跟踪、标定、贴纸检查、连续测试脚本、叠加视频（[说明](deploy/README.md)） |
| `deploy/tests/` | 离线测试，以及仿真-真机对照工具：`replay_sysid.py`（把真机指令放进仿真重放）、`replay_attempts.py`（从真机起始状态开始仿真）、`drop_precursors.py`（用真机控制器做闭环仿真） |
| `print/` | 55 mm 方块模型和二维码贴纸生成脚本 |

## 运行

```bash
python ../../scripts/bootstrap.py                    # 下载 ORCA 官方模型到 .upstream/
pip install -r requirements-train.txt                # torch、mujoco、mujoco-warp（需要 CUDA GPU）

# 评估发布的策略（60 秒随机目标）
python scripts/eval_planner.py --checkpoint exports/cube55-prim-final/checkpoint.pt --seconds 60 --video 1

# p16 在闭环仿真里用真机控制器运行（方块从任意朝向开始）
python scripts/palm_decomp.py                        # 只需一次，需要 coacd
python deploy/tests/drop_precursors.py --policy exports/cube55-p16/policy.npz --checkpoint exports/cube55-p16/checkpoint.pt \
    --worlds 96 --seconds 45 --replan 10 --max-step 0.15 \
    --set '{"env.kp_range":[0.15,0.5],"env.scene.wrist_wall":true,"env.scene.gravity_up":[0.04,0.011,0.999],"start_any_face":true}'

# 真手（在 deploy/ 目录下）：3 次 90 秒随机目标，录像并生成叠加视频
cd deploy && tools/loop.sh 3 90 --policy assets/policy_p16.npz --max-step 0.15

# 从头训练：先学一个 90° 转动，再学三个基本动作（之后的接力见 configs/README.md）
python scripts/train.py --stage yaw90 --worlds 4096 --updates 2000 --entropy 0 --init-logstd -1.2 --max-logstd -0.7 \
    --set '{"action_mode":"abs"}' --out runs/yaw90
python scripts/train.py --stage prim --init runs/yaw90/latest.pt --reset-logstd -1.2 --worlds 4096 --updates 20000 \
    --entropy 0 --max-logstd -0.7 --set '{"action_mode":"abs"}' --out runs/prim
```
