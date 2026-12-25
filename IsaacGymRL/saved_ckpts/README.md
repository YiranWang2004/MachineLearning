# G1+ 单帧步行 · Stage 1

两组实验都使用 `G1`、4096 个并行环境、训练种子 42、每轮 24 个控制步。这里保存第 2000 轮的完整训练检查点。两组共用同一套 62 维观测和 14 维动作接口。推理只需 Actor，无需运行世界模型。

| 实验 | 权重 | 训练配置 | 检查点内容 |
| --- | --- | --- | --- |
| PPO | [model_2000.pth](ppo_walk1/nn/model_2000.pth) | [config.yaml](ppo_walk1/config.yaml) | `model`、`optimizer`，轮数取自文件名 |
| SuperMimic | [model_2000.pth](sm_walk1/nn/model_2000.pth) | [config.yaml](sm_walk1/config.yaml) | `model`、`world`、`slow_world`、`imagined_critic`、`optimizers`、`task`、`iteration`、`height_ref` |

训练代码版本为 `50d4ea780645297397c68fe4203e35f99410b3a0`。配置来自各自的训练日志，仅将 SuperMimic 的 `basic.log_dir` 改为相对路径。复现环境为 Isaac Gym Preview 4、Python 3.8.20、PyTorch 2.3.0a0+git63d5e92、CUDA 12.8。检查点不含物理现场和随机数流，续训无法逐帧重放原训练。

## Actor 输入

按 [G1](../envs/g1.py) 继承的 [T1._compute_observations 和 SingleFrameWalk._assemble_actor_observations](../envs/t1.py) 构造 `float32[N, 62]`，每个控制步取一帧。下表使用 Python 切片，左闭右开。无需额外标准化或历史堆叠。

| 切片 | 维数 | 值和顺序 |
| --- | ---: | --- |
| `0:3` | 3 | 骨盆坐标系的单位重力向量 xyz，即 `R_pelvisᵀ @ [0, 0, -1]`。直立静止时 z 为 −1。 |
| `3:6` | 3 | 骨盆自身角速度 xyz，rad/s。若来源为世界系，先用同一个逆旋转转到骨盆系。 |
| `6:9` | 3 | 目标速度 `[vx, vy, yaw_rate]`，单位依次为 m/s、m/s、rad/s。训练范围为 [−1, 2]、[−1, 1]、[−1.5, 1.5]。 |
| `9:11` | 2 | `[cos(2πp), sin(2πp)]`，上一控制步实际步频 ≤ 1e−8 时两项均填 0。 |
| `11:24` | 13 | `q - q_default - dof_pos_offset`，单位 rad。无关节零偏时取零偏向量为 0。 |
| `24:37` | 13 | 最后一个物理子步的 `custom_dof_vel = (q_now - q_prev) / 0.002`，rad/s，乘 0.1。Actor 使用未滤波差分值。 |
| `37:51` | 14 | 上一控制步限幅后的 `self.actions`，前 13 项为关节偏移，末项为步频偏移。 |
| `51:62` | 11 | 步行时全部填 0，预留给踢球任务。 |

骨盆是 `pelvis`。令 `R_pelvis` 表示骨盆系到世界系的旋转，Isaac Gym 四元数按 xyzw 排列。以上各项除关节速度外缩放均为 1。仿真在缩放前给重力、角速度、关节位置和关节速度加噪，行走与静止分别取配置的 `noise` 和对应 `*_stand` 项。使用环境返回的 `obs` 时可直接送入 Actor。

训练时 Critic 另接收 16 维特权输入，依次为质心及质量随机化量 4、局部线速度 3、离地高度 1、外力 3、外力矩 3、占位零 2。它们不进入 Actor。

## 关节顺序与动作更新

观测中的关节位置、速度、上一拍关节动作和输出的前 13 项都使用如下顺序，关节名与 [G1 资产](../resources/G1/G1Plus_locomotion.urdf) 一致。

```text
0      base_waist_yaw_joint
1–6    left_hip_pitch_joint   left_hip_roll_joint   left_hip_yaw_joint
       left_knee_joint        left_ankle_pitch_joint left_ankle_roll_joint
7–12   right_hip_pitch_joint  right_hip_roll_joint  right_hip_yaw_joint
       right_knee_joint       right_ankle_pitch_joint right_ankle_roll_joint

q_default (rad) = [0, -0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0]
```

1. 每 20 ms 调用一次 [ActorCritic.actor](../utils/model.py)，取确定性均值。网络为 `62 → 256 → 128 → 128 → 14`，隐藏层使用 ELU，输出为线性层。
2. 将前 13 项限幅至 [−2, 2]，第 14 项限幅至 [−0.5, 0.5]。把这 14 个值保存给下一帧的 `37:51`。调用原环境 `env.step(raw_action)` 时，环境会完成限幅和后续更新。
3. 关节目标为 `clip(q_default + dof_pos_offset + 1.0 * action[:13], q_min, q_max)`，限位取自资产。每控制步包含 10 个 2 ms 的物理子步。步行动作延迟为 4、5 或 6 个子步，延迟内沿用上一次目标。PD 速度反馈使用 `0.78 * 上次滤波值 + 0.22 * 当前差分速度`。增益及力矩限制见配置的 `control`。
4. 步频 `f = 1.5 + action[13]` Hz，静止集合 `still_envs` 中强制为 0。下一帧相位为 `p = (p + 0.02 * f) % 1`。动作历史保留原限幅后的步频偏移，即使实际步频被置零。
5. 新建环境时动作、步频、相位初值均为 0。原环境局部重置会重置关节及差分速度，但保留 `actions`、`actions_gait` 和 `gait_process`。复现连续回合时沿用此行为。

## 校验和播放

以下命令从 `IsaacGymRL/` 执行。先校验文件，再用 CPU 对固定输入做一次前向检查。测试输入表示直立、默认关节姿态、无噪声、前进指令 1 m/s、步频和上一拍动作均为零。参考值是限幅前输出的第 0、1、13 项。

```bash
conda activate isaacgym
(cd saved_ckpts && sha256sum -c SHA256SUMS)
python - <<'PY'
import torch
from utils.model import ActorCritic

obs = torch.zeros(1, 62, dtype=torch.float32)
obs[0, 2], obs[0, 6] = -1.0, 1.0
for run, expected in [
    ("ppo_walk1", [-0.0085986, -0.1233932, 0.2059856]),
    ("sm_walk1", [-0.0708461, -0.1093576, 0.0591581]),
]:
    path = f"saved_ckpts/{run}/nn/model_2000.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ActorCritic(14, 62, 16).eval()
    model.load_state_dict(state["model"], strict=True)
    with torch.no_grad():
        action = model.actor(obs)
    assert action.shape == (1, 14) and torch.isfinite(action).all()
    torch.testing.assert_close(action[0, [0, 1, 13]], torch.tensor(expected), atol=1e-5, rtol=0)
    print(run, action)
PY
```

在有图形显示的环境中任选一条命令播放。两组均使用单帧 `G1`，省略 `--history`。播放时 [Runner](../utils/runner.py) 使用 [envs/G1.yaml](../envs/G1.yaml) 和指定阶段，请保持与快照中相同的观测、动作和物理配置。SuperMimic 播放时可能提示无法加载 PPO 的 `optimizer`，推理只使用已加载的 `model`。

```bash
python play.py --task G1 --stage 1 --num_envs 16 --checkpoint saved_ckpts/ppo_walk1/nn/model_2000.pth
python play.py --task G1 --stage 1 --num_envs 16 --checkpoint saved_ckpts/sm_walk1/nn/model_2000.pth
```
