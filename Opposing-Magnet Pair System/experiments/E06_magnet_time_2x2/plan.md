# E06：磁源结构 × 时间信息 2×2 核心对照 / run_001

- 状态：`PRE_REGISTERED`（研究者已确认；尚未实现、尚未训练）
- 草案日期：2026-08-19
- 预注册确认日期：2026-08-19
- 对应协议：`docs/experiment_protocol.md` v1.2
- 前置数据：`D05_sim_v1`，E05 判定 `DATASET_FREEZE_PASS`
- 证据层级：P4 模型与动态性能证据；不替代 E01–E04 的物理证据
- 目标证据等级：理想仿真 L2
- 运行配置草案：`experiments/E06_magnet_time_2x2/config.yaml`

> 研究者已确认本文件第 13 节的五项冻结选择。计划、配置和数据来源哈希记录于
> `preregistration.lock.json`，registry 已同步为 `PRE_REGISTERED`。实现与 Smoke
> 只能执行本方案；独立 pre-run audit 和研究者正式授权前不得运行正式训练。

## 1. 唯一问题

在同一个冻结理想数据集、相同 pose episode、相同目标帧、相同模型参数量、
相同损失和训练规则下，六自由度定位性能的差异分别有多少来自：

1. 单磁体改为对置双磁体所增加的空间磁场结构信息；
2. 单帧输入改为短时序输入所增加的时间信息。

E06 不回答“严格 C2 分支是否已被消除”，也不回答“已知初始化后能否长期保持
绝对分支”。后者属于 E07。

## 2. 主假设、零假设与允许结论

### H6-S：磁源结构效应

在固定时间输入长度后，对置磁体相对单磁体降低 C2 商空间姿态误差；该效应
不能由总体场强差、数据划分、目标帧或模型容量差解释。

### H6-T：时间信息效应

在固定磁源结构后，长度为 5 的短时序相对单帧降低 C2 商空间姿态误差。

### 零假设

- H0-S：对置磁体相对单磁体没有达到预注册的实用改善门槛；
- H0-T：长度为 5 的时序相对单帧没有达到预注册的实用改善门槛。

### 允许与禁止表述

若结果满足判据，允许写“在 `D05_sim_v1` 的理想零噪声工作空间、冻结模型和
训练预算下，对置结构/5 帧时间信息改善了模型的 C2 等价类姿态估计”。

不得据 E06 写：

- 对置磁体实现数学全局唯一定位；
- 时序模型从严格同场输入恢复了缺失的绝对磁体身份；
- C2 二义性已经消失；
- 已证明真实噪声、真机或 Sim-to-Real 有效；
- 已证明所有序列长度中 5 帧最优。

## 3. 2×2 对照与唯一变化因素

| 单元 | 磁场输入 | 时间输入 | 目标帧 |
|---|---|---:|---|
| A | 幅值匹配单磁体 | 仅当前帧，`seq_len=1` | episode 帧 4–255 |
| B | 幅值匹配单磁体 | 当前及前 4 帧，`seq_len=5` | episode 帧 4–255 |
| C | 对置磁体 | 仅当前帧，`seq_len=1` | episode 帧 4–255 |
| D | 对置磁体 | 当前及前 4 帧，`seq_len=5` | episode 帧 4–255 |

四组都只评价帧 4–255。A/C 主动舍弃每个 episode 的前 4 帧，使四组拥有完全
相同的 target frame、episode 数和样本数：train 40,824，validation 13,608，
test 21,168 个目标帧。

预注册对比为：

- 结构效应（单帧）：C 相对 A；
- 结构效应（时序）：D 相对 B；
- 时间效应（单磁体）：B 相对 A；
- 时间效应（对置磁体）：D 相对 C；
- 结构 × 时间交互：`(D-C) - (B-A)`，仅作辅助解释。

## 4. 输入视图与防泄漏规则

### 4.1 磁场视图

- 使用 E05 冻结的有符号三轴场，不取绝对值或模长；
- 单磁体对所有 split 统一乘 E05 train-only 固定因子
  `g=0.16264356511107592`；
- 对置磁体乘 1；
- 禁止逐 pose、逐 episode 或逐 split 重新缩放；
- 随后只进行固定单位转换 `T × 1e6 -> μT`，不拟合额外均值/标准差；
- 模型输入只包含所选磁场，不含 timestamp、episode ID、family、split、文件名、
  frame index、姿态标签或分支标签。

本次选择“固定全局幅值匹配视图”作为唯一正式输入，是为了优先回答几何结构
贡献。实际系统原始幅值视图不训练第二套模型，避免把核心 2×2 扩张成 2×2×2。

### 4.2 划分与窗口

- 只读取 E05 冻结 manifest/split；
- 窗口必须完全位于一个 episode 内；
- 每个窗口标签为最后一帧；
- 不允许把所有 episode 拼接后再滑窗；
- train/validation 用于训练和选模，test 在 12 个 checkpoint 全部锁定后只运行一次；
- 不允许依据 test 修改阈值、损失、网络、epoch 或后处理。

## 5. 模型公平性

四组使用同一个 `E06PoseNet` 定义和完全相同参数量，仅输入序列长度不同：

1. 逐帧编码器：两层小型 3×3 CNN + GroupNorm + ReLU；
2. 全局池化后映射到 128 维帧特征；
3. 单层、hidden size 128 的 LSTM；
4. 只取最后一步输出；
5. 位置头输出 3 维归一化位置；
6. 姿态头输出连续 6D 旋转表示，经 Gram–Schmidt 转为旋转矩阵。

单帧组同样经过该 LSTM，但序列长度严格为 1、初始隐状态为零且不跨窗口传递，
因此它没有时间历史，同时与时序组保持参数量完全一致。纯 CNN、MLP、`seq_len=20`
和其他网络属于后续消融，不进入本次核心 E06。

旧 `MagneticLSTMTracker`、`LossNaive6D` 和 `evaluate_continuous.py` 不作为 E06 的
科学实现，因为其中含欧拉角回归、Gamma 特殊加权、Z 区间降权或真值首帧锚定等
无法隔离当前两个因素的机制。旧文件保留，不覆盖。

## 6. 标签、损失与 C2 处理

### 6.1 标签权威

- 位置权威：`position_m`；
- 姿态权威：`rotation_matrix`；
- 严格等价姿态：`rotation_matrix_c2`；
- `angles_deg` 只用于最终分量诊断和画图，不参与训练。

位置按冻结工作空间归一化：

`p_norm = (p - [0,0,0.10]) / [0.06,0.06,0.05]`。

### 6.2 训练损失

`L = L_pos + L_C2`，两个权重均为 1：

- `L_pos`：归一化位置三个分量的 mean Smooth-L1，`beta=0.05`；
- `L_C2`：预测旋转与 `R`、`R_c2` 的最小归一化平方弦距，
  `min(||R_hat-R||_F^2, ||R_hat-R_c2||_F^2) / 8`。

不使用欧拉角损失、Gamma 特殊权重、分区样本降权、分支标签、第一帧真值、
连续性后处理、pair augmentation 或 test-derived 阈值。

E06 的主训练目标是恢复物理可观测的 C2 等价类。绝对分支选择和初始化后的
分支保持在 E07 单独研究。

## 7. 训练预算与 checkpoint 选择

- 正式独立种子：`2026081961/2026081962/2026081963`；
- 四个单元对同一 seed 使用相同权重初始化 seed 和 DataLoader shuffle seed；
- 固定 Python/NumPy/PyTorch/CUDA seed；启用确定性算法，关闭 cuDNN benchmark；
- 每单元每 seed 一个独立训练，共 12 次正式训练；
- optimizer：AdamW，`lr=1e-3`，`weight_decay=1e-4`；
- batch size：128；
- 固定训练 50 epoch，early stopping 明确关闭；
- 不使用学习率搜索或 scheduler；
- 梯度范数裁剪：1.0；
- 每个 epoch 在完整 validation 上计算同一损失；
- checkpoint 选择：最低 `validation_total_loss`，并列时取较早 epoch；
- 12 个 checkpoint 及其哈希全部锁定后，才允许一次性运行 test；
- 正式运行不得因某组收敛较慢而单独增加 epoch。

如果某个 CUDA 算子无法满足确定性要求，pre-run audit 必须停止并记录；不得静默
关闭确定性后继续把多 seed 结果称为同一冻结 run。

冒烟只允许使用独立 seed `2026081960`、少量 train/validation episode 和 2 epoch，
只检查 shape、有限值、梯度、文件写入、四组样本身份一致与指标方向。冒烟结果
不得进入正式统计或论文图表。

## 8. 主要指标、辅助指标与统计单位

### 8.1 主要判定指标

1. episode 级 C2 商空间姿态 RMSE（度）；
2. episode 级位置 RMSE（mm，完整报告但不替代姿态主判定）。

每个 episode 先在其目标帧上聚合，再跨 episode 和 seed 汇总。不得把 21,168 个
高度相关滑窗当作独立统计样本。

### 8.2 辅助指标

- 位置误差 mean/median/P95/max；
- 原始 SO(3) 误差 mean/median/RMSE/P95/max；
- C2 误差 mean/median/P95/max；
- Alpha/Beta/Gamma 圆周误差，仅作数值诊断；
- 按 in-distribution/unseen、family、Z、Beta 的预注册分区结果；
- 每 1000 个相邻目标帧的 C2 最近分支切换数；
- 分支距离 margin、失败 episode 比例、逐 episode 失败清单；
- 模型参数量、峰值显存、训练时间与 batch=1 推理延迟。

E06 的分支编号仅按 `argmin(d(R_hat,R), d(R_hat,R_c2))` 机械定义，用于描述输出
稳定性；它不是“绝对磁体身份正确率”，不得据此宣称消除严格同场分支。

### 8.3 效应估计

对四个预注册对比，误差改善定义为：

`relative_reduction = (baseline_error - treatment_error) / baseline_error`。

使用两阶段配对 bootstrap（10,000 次）：先重采样 3 个训练 seed，再在每个 seed
内成对重采样 84 个 test episode。保存点估计和 95% percentile CI。四个对比均为
预注册估计，不在 E06 内根据结果筛选“最好的一组”。

## 9. 通过、否定与无结论判据

### 单个预注册对比的“支持改善”

同时满足：

1. C2 姿态 RMSE 相对下降至少 5%；
2. 两阶段配对 bootstrap 的 95% CI 下界大于 0；
3. 三个独立训练 seed 的点估计方向全部为改善；
4. 数据、checkpoint、预测和统计完整性 Gate 全部通过。

位置指标单独按同一规则判定，并与姿态结论并列报告；不允许用位置改善掩盖姿态
退化，或反过来省略位置退化。

### 因素级结论

- `STRUCTURE_SUPPORTED`：C>A 与 D>B 两个姿态对比都支持改善；
- `TIME_SUPPORTED`：B>A 与 D>C 两个姿态对比都支持改善；
- 两者同时满足：`BOTH_SUPPORTED`；
- 只有一个条件下满足：报告 `CONTEXT_DEPENDENT`，不得概括为全局因素有效；
- 若某因素两个对比的 95% CI 上界都小于 5%，记为
  `NO_PRACTICALLY_RELEVANT_EFFECT_AT_5_PERCENT`；
- 其他情况记为 `INCONCLUSIVE`，不是“证明无效”。

负结果只要流程完整仍可判定 E06 `COMPLETED`；只有执行、数据或评价损坏才记
`FAILED`。

## 10. 完整性 Gate

正式测试前必须全部满足：

1. 数据根摘要严格等于
   `d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678`；
2. E05 manifest/split 与 amplitude factor 文件哈希已写入数据清单；
3. 四组 episode ID、target frame 集合、标签和样本数逐项完全相同；
4. train/validation/test group 交集为 0，跨 episode 窗口为 0；
5. 输入不含标签、时间索引、轨迹族或身份信息；
6. 单磁体缩放只使用冻结全局因子，test 贡献帧数为 0；
7. 四组模型参数名、shape、参数总数完全相同；
8. 四组损失、optimizer、batch、epoch、选模规则一致；
9. 旋转矩阵有限、正交，6D 转换无 NaN/Inf；
10. 不读取第一帧真值，不使用标签锚定或连续性后处理；
11. 12 个 checkpoint 均已由 validation 锁定并记录 SHA-256；
12. 任何 test 预测生成前均未根据 test 修改方案。

任一 Gate 失败，停止正式评价并记录 `FAILED` 或 `INCONCLUSIVE`；不得临时放宽
规则继续使用同一 run。

## 11. 停止条件

- 数据摘要、schema、split 或文件哈希不匹配；
- 需要更改四组定义、输入视图、序列长度、损失、模型、seed 或训练预算；
- 出现跨 episode 窗口、标签/测试泄漏或目标帧不一致；
- 出现无法解释的非有限值、旋转构造失败或系统性单位错误；
- batch size 128 在 GTX 1650 Ti 上无法完成；此时停止当前 run，另建配置，不能
  静默改小 batch 后沿用同一预注册 run；
- 正式训练中断且无法从已记录的同一 checkpoint 确定性恢复；
- 实现发现主方案存在科学定义错误。

## 12. 运行顺序与预期产物

草案确认后的严格顺序为：

1. 由研究者确认本文件和 `config.yaml` 的全部科学选择；
2. 计算计划、配置、E05 manifest/split/derived constants 的 SHA-256，写入独立的
   `preregistration.lock.json`；把计划/配置状态改为 `PRE_REGISTERED` 并同步 registry；
3. 按冻结接口独立实现 `e06_dataset.py`、`e06_model.py`、`e06_train.py`、
   `e06_evaluate.py`、`e06_audit.py`，实现不得改变预注册科学方案；
4. 先执行 Smoke，只验证工程正确性；
5. 独立 pre-run audit 核对数据、参数量、四组身份、损失、命令和实现源码 SHA-256；
6. 只有 audit 通过且研究者再次授权，才开始正式训练；
7. checkpoint 全部锁定后再运行冻结 test；
8. 先生成机器可读主指标，再查看辅助图和失败案例。

正式最低产物位于 `experiments/E06_magnet_time_2x2/run_001/`：

- `environment.txt`、`source_version.txt`、`data_manifest.txt`；
- `run.log`、12 个训练历史、checkpoint 哈希清单；
- 全量 validation/test predictions（含 episode/frame 身份但不作为模型输入）；
- `metrics.json`、`contrast_metrics.json`、`failures.csv`；
- 可由预测重建的中文图表；
- `notes.md`，记录判定、限制、异常和唯一下一步。

## 13. 研究者确认项

请在正式实现前确认以下五项：

1. 核心时序长度固定为 5，不在 E06 搜索 20；
2. 四组使用同一 `E06PoseNet`，单帧组以同一 LSTM 的 `seq_len=1` 做容量匹配；
3. 只使用固定全局幅值匹配视图，不额外训练实际幅值视图；
4. 使用 C2 商空间损失和旋转矩阵主指标，绝对分支压力测试留给 E07；
5. 正式预算为 4 组 × 3 seed × 最多固定 50 epoch，batch size 128。
