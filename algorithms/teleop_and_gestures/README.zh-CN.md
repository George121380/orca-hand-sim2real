[English](README.md) · **中文**

# RGB 遥操作与手势跟踪（仿真）

这是给这只手写的第一套软件，在手装好之前开发：一个命令行工具包（`orca-hand`），可以驱动 ORCA v1 官方 MuJoCo 模型、
用摄像头跟随人手，并训练一个到达手势目标的 PPO 策略。这里的内容只在仿真中验证过；真手由
[`tools/sts3215`](../../tools/sts3215) 里的工具驱动。

![摄像头关键点到仿真手](../../docs/media/teleop_pipeline.png)

*左：MediaPipe 测试图片上的关键点。右：重定向到 MuJoCo 中的 ORCA v1 手。*

## RGB 遥操作

摄像头画面 → MediaPipe 21 个手部关键点 → ORCA 官方重定向器（`orca_teleop`）→ 关节目标 → 速度和范围限制 → 仿真
（或硬件后端）。张开手做 30 帧尺度标定，让重定向器适应使用者的手；丢手或某一帧求解失败时保持上一条指令。

- 浏览器实时版（`scripts/webcam_live.py`）：摄像头和仿真并排显示，笔记本上约 19 FPS。
- 170 帧离线测试序列：149 帧检测到手，119 帧生成了控制目标（其余为丢手或标定帧）；每帧处理中位数 43 ms。
- 已知的薄弱点：拇指方向和捏合。

## PPO 手势跟踪

一个小型 PPO 策略（Stable-Baselines3）学习在关节限位内把 16 个手指关节移动到目标手势。

| 策略 | 回合数 | 成功率（误差 < 5° 保持 0.5 秒） | 平均关节误差 |
|---|---:|---:|---:|
| PPO，3 个种子 | 各 100 | 100 % | 1.45–1.83° |
| PPO，移动目标 | 100 | 100 % | 2.77° |
| 直接位置控制（参照） | 100 | 100 % | 0.88° |
| 随机动作 | 100 | 14 % | 12.6° |

对全驱动的手来说，直接位置控制本来就更好；这个 PPO 任务的意义在于打通训练和推理的完整流程，而不是得到更好的控制器。
模型文件：`artifacts/gesture-v1`。

![训练曲线](../../docs/media/gesture_training.png)

## 使用

```bash
python ../../scripts/bootstrap.py               # 下载固定版本的 ORCA 上游代码到 .upstream/
uv sync --extra train --extra teleop            # 在本目录执行
orca-hand doctor
orca-hand demo --headless --fast --video --output runs/demo
orca-hand infer --checkpoint artifacts/gesture-v1/policy.zip --video --output runs/infer
orca-hand train --steps 120000 --num-envs 4 --output runs/my-policy
python scripts/webcam_live.py                   # 打开输出的本地网址
```
