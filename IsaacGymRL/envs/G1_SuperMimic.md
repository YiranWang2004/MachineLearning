# G1+ 单帧步行与踢球的 SuperMimic 训练

在 IsaacGymRL 目录中运行。两个任务都使用原 Isaac Gym 环境和 PhysX 奖励，策略输入 62 维，输出 13 个关节动作及 1 个步频动作。独立入口不使用 AMP，不加载参考动作。原有 train.py 和 train_g1.py 保持不变。

## 迁移对照

先训练一次单帧 G1 步行。以下命令中的轮数沿用原步行课程作为示例，不代表收敛标准。续训时 max_iterations 是包含已有进度的目标总轮数。

~~~bash
python train_g1_supermimic.py --task G1 --stage 1 --max_iterations 2000 --log_dir logs/sm_walk1
python train_g1_supermimic.py --task G1 --stage 2 --resume --checkpoint logs/sm_walk1/nn/model_2000.pth --max_iterations 5000 --log_dir logs/sm_walk2
~~~

从同一份步行权重分别启动两次踢球训练。为比较初始化的影响，使用相同的种子、环境数、课程和训练轮数。日志目录分别保存。

~~~bash
python train_g1_supermimic.py --task G1_Ball --stage 1 --transfer policy --checkpoint logs/sm_walk2/nn/model_5000.pth --seed 42 --max_iterations 5000 --log_dir logs/sm_policy
python train_g1_supermimic.py --task G1_Ball --stage 1 --transfer dynamics --checkpoint logs/sm_walk2/nn/model_5000.pth --seed 42 --max_iterations 5000 --log_dir logs/sm_dynamics
~~~

| 参数 | 策略 | 世界模型 | 价值网络与优化器 |
|---|---|---|---|
| --transfer policy | 加载单帧 Actor | 重新初始化 | 重新初始化 |
| --transfer dynamics | 加载相同 Actor | 复制步行的机器人动力学，扩展球输入与预测 | 重新初始化 |
| --resume | 恢复同任务策略 | 恢复在线模型和慢速模型 | 恢复 |

仅迁移策略时也可以使用维度相符的单帧 G1 或 G1_Ball PPO 权重。迁移动力学要求 G1 SuperMimic 步行检查点，模型宽度应一致。两次训练互相独立。步行与踢球的默认高度和关节参考姿态差异通过第一层偏置补偿。新增球输入的权重从零开始，球速度变化和触球输出独立初始化。

## 课程与检查点

单次调用只运行指定阶段。步行使用 1、2，踢球使用 1、2、3a、3b、3c、3d、4a、4b、5、6a、6b。阶段配置来自 utils/g1_stages.py。阶段 5、6a、6b 可指定 --kick_sigma。切换同任务阶段时用 --resume，并显式填写新阶段。恢复会重新采样以填充回放，不恢复物理现场和随机数流。

~~~bash
python train_g1_supermimic.py --task G1_Ball --stage 2 --resume --checkpoint logs/sm_dynamics/nn/model_5000.pth --max_iterations 8000 --log_dir logs/sm_dynamics2
python play.py --task G1_Ball --checkpoint logs/sm_dynamics2/nn/model_8000.pth
~~~

--dry-run 只校验参数和文件路径，不启动模拟器，也不检查权重内容。训练需要安装仓库原有 Isaac Gym 依赖。仿真和学习使用同一设备，默认 cuda:0。回放留出最后 1/16 的并行环境验证世界模型，最少需要 16 个环境。

## 动作与球位延迟

真实采样沿用原环境的 PhysX 子步和传感器噪声。每次调用 step 前，回放记录当时的 PD 增益、关节偏置、上一组关节目标、动作延迟和球位历史。换球或重置后的新参数只影响后续样本。

- **动作延迟**。每个控制步为 20 毫秒，包含 10 个物理子步。步行延迟 4～6 个子步，踢球延迟 0～9 个子步。设延迟为 d，前 d 个子步使用上次目标，其余使用本次限幅后的目标。世界模型拟合和推演均使用两者按时间加权的平均目标，同时输入 d/10。下一步继承本次最终目标。该处理近似一个控制步的驱动效果。策略的历史动作、动作惩罚和真实采样校正仍按各自原始定义计算。
- **球位延迟**。推演每步将预测球位写入四帧世界坐标缓冲区，再按采样时保存的索引 0、1、2 读取，分别对应 3、2、1 帧延迟。延迟球位相对当前双脚鞋底中心和机身朝向转换。目标方向、剩余距离和球速仍根据当前物理预测计算。
- **触球冻结**。只沿用推演起点已经冻结的世界坐标球位。推演中新发生的触球继续使用延迟球位。真实采样仍按原配置决定是否冻结。
- **传感器噪声**。推演首帧使用回放中的真实观测，后续使用预测状态、原关节偏置和延迟历史重建观测，不重新抽取噪声。

增加动作延迟输入后，世界模型输入层比未带延迟的试验版多一列。迁移动力学和续训请使用同版本的检查点。仅迁移单帧策略不依赖世界模型输入维度。

## 如何看训练结果

- world/fit 和 world/validation 分别是多步拟合损失和留出环境的验证损失。触球附近的窗口只在训练集额外抽样。
- real_reward 是原任务每步实际奖励的均值。imagined_reward 是推演中启用的可微项之和的均值。两者的绝对值不能直接用于比较训练好坏。
- contact 是原任务首次判定踢球的步数占比，包含任务自身的判定规则。boundary 是模型监督中断的步数占比。单独换球不会切断真实回报。
- 推演端保留基于状态、动作和足部正运动学的项。关节越界改用越界量，终止与摆动相位用平滑近似。步行保留三轴跟踪、静止髋关节和低速脚高逻辑。踢球用首次触球概率、目标方向和速度评分，接近奖励使用朝向准备位置的速度投影。
- 扭矩、扭矩疲劳、功率、扭矩限幅、碰撞、足部打滑、摆脚与落地压力只进入真实采样。踢球的越过目标惩罚也只进入真实采样。真实轨迹的 TD(λ) 优势参与动作目标回归。
