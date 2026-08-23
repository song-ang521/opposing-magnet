# E05：最小可信仿真数据冻结

- 状态：`COMPLETED`
- 预注册日期：2026-08-18
- 当前状态：正式 `run_001` 已完成，判定为 `DATASET_FREEZE_PASS`
- 对应协议：`docs/experiment_protocol.md` v1.2
- 数据集 ID：`D05_sim_v1`
- 运行 ID：`run_001`
- 证据性质：数据可信门，不属于 P1–P4 科学结论
- 目标完成等级：正式实验完成 B
- 配置：`experiments/E05_minimal_data_freeze/config.yaml`
- 计划生成入口：`e05_generate_dataset.py`
- 计划审计入口：`e05_audit_dataset.py`
- 计划 episode-safe loader：`e05_episode_dataset.py`

## 实现与冒烟状态（未修改预注册方案）

- 2026-08-18：研究者确认 E05 预注册方案；
- 已实现独立生成器 `e05_generate_dataset.py`，正式模式必须显式传入 `--formal`，输出目录非空时拒绝覆盖；
- 已实现独立审计器 `e05_audit_dataset.py` 和纯NumPy的episode-safe loader `e05_episode_dataset.py`；
- 三个入口的当前 SHA-256 分别为：
  - 生成器：`a3d4bf755080e2ddb6632d2f9f95c11a278d0305995b734674026cf8718cad55`；
  - 审计器：`8851511c5be45ba0b0fca48b018b120e718d8f4b27681c5825324a26660ff9f2`；
  - loader：`8d2113cb13eb254a2b925082d4042430f61e3263091cb93ad10048cbc17bd6c3`；
- 冒烟规模：11类轨迹各1个episode、每集32帧，共352帧；
- 42项来源、schema、物理、对称性、split、hash、传感器映射和窗口边界检查全部通过，失败数0；
- 单磁体/对置磁体全量前向复算最大残差均为0；C2同场和Gamma+180°反号控制最大残差分别为 `7.950e-15/7.338e-15`；
- `seq_len=1/5/20` 的实际窗口数均等于理论值，跨episode窗口数为0；
- 冒烟数据根摘要：`3977ae4b4dc8c379779669e5ce1a515f57e03b444ebb53c878142d6ebf957d97`；
- 冒烟结果位于 `experiments/E05_minimal_data_freeze/smoke/`，判定为 `SMOKE_ONLY_NO_DATASET_FREEZE_CONCLUSION`；
- 正式授权前，正式数据目录与 `run_001` 均未创建；
- 2026-08-18：研究者已显式授权正式300个episode生成与全量审计；运行期间不修改配置、schema、seed、split、阈值或代码。

## 正式结果摘要

- 正式数据：300个episode、每集256帧，共76800帧；train/validation/test为162/54/84个episode；
- 数据文件：300个NPZ和300个JSON sidecar，连同6个数据级元文件共约83.4 MB；
- 正式审计：47项检查全部通过，失败数0，判定 `DATASET_FREEZE_PASS`；
- 300个episode ID、group ID和seed全部唯一，三个split的group与seed交集为0；
- 九类核心轨迹和两类测试专用未见轨迹的数量与预注册完全一致；
- 单磁体/对置磁体76800帧全量前向复算最大残差均为0；
- 旋转矩阵最大正交误差/行列式误差为 `7.729e-16/6.661e-16`，角度重建与C2矩阵误差为0；
- 256帧物理控制中，单磁体Gamma、对置C2同场、Gamma+180°反号最大残差为 `0/1.159e-14/9.547e-15`；
- train/validation/test的随机游走创新最大绝对相关系数为 `0.02750/0.05626/0.03949`，均低于0.15；
- `seq_len=1/5/20` 的九组split窗口数量全部等于理论值，跨episode窗口数为0；
- train-only固定全局幅值因子为 `0.162643565`，validation/test贡献帧数为0；
- 规范化数据集根摘要：`d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678`；
- 正式数据位于 `data/simulated/D05_sim_v1/`，审计证据位于 `experiments/E05_minimal_data_freeze/run_001/`；
- 允许结论：`D05_sim_v1` 可用于E06/E07的理想仿真公平对照；不得外推为真实噪声、真机精度或Sim-to-Real证据。

## 0. 本次只做什么

E05 只建立 E06/E07 可共同使用的最小仿真数据版本，并证明该版本的来源、物理定义、数据格式、episode 边界和 train/validation/test 划分可信。

本次预注册后不得立即生成正式数据。必须先实现新入口、通过小规模工程冒烟，再由研究者显式授权正式 `run_001`。E05 不训练模型、不选择 checkpoint、不报告定位精度。

## 1. 唯一问题

能否生成一个同时满足以下条件的最小数据版本，使后续单磁体/对置磁体与单帧/时序模型可以进行公平、无 episode 泄漏且可复核的比较？

1. 单磁体与对置磁体使用逐帧完全相同的 pose；
2. 数据场景解除旧 Circle/Line 中位置、姿态与时间的固定模板耦合；
3. split 先按完整 episode 冻结，窗口只在 episode 内生成；
4. 物理参数、传感器顺序、随机种子、schema、文件哈希和源版本可追溯；
5. 测试集在模型开发前冻结，且包含训练中未出现的轨迹族。

## 2. 为什么不能直接使用现有链路

当前本地没有可用的 `dataset/` 或 `data/` 正式数据目录。现有代码只作为问题来源，不作为 `D05_sim_v1` 的生成入口：

- `lstm_data_generation.py` 使用全局 `np.random`，没有冻结 seed；
- 当前生成器只生成对置磁体，单磁体无法与其共享完全相同的 pose；
- 当前输出是无自描述信息的 `[T,82]` 扁平 `.npy`，没有旋转矩阵、时间戳、场景、split、源版本和哈希；
- `static` episode 最后仍会加入逐帧 pose 抖动，因此并非严格静态；
- 部分轨迹范围与 E03/E04 冻结工作空间不一致；
- 当前所谓 Sim-to-Real 增益没有真实标定依据，也没有在文件中记录实际随机参数；
- `data_loader.py::MagneticLSTMDataset` 先拼接全部文件再构造窗口，会产生跨 episode 的非物理序列；
- 旧标签以欧拉角为唯一姿态真值，不足以正确评价完整旋转和 C2 等价类。

因此 E05 建立新的、独立的最小数据入口；旧文件保持历史兼容，不在其上继续叠加补丁。

## 3. 数据版本边界

### 3.1 纳入范围

- 理想磁偶极子前向模型；
- 5×5 三轴有符号磁传感器阵列，共 75 维观测；
- 同规格单磁体与相同对置双磁体；
- 同一组解耦 pose episode；
- 无噪声、无增益误差、无偏置、无饱和的理想磁场；
- 完整旋转矩阵真值和严格 C2 等价旋转；
- episode 级 train/validation/test 划分；
- 可验证的单帧与时序数据读取。

### 3.2 明确不纳入

- 真实传感器噪声、背景场、通道增益/偏置、量程饱和和安装误差；
- 真机数据或 Sim-to-Real 性能主张；
- 90°新磁体构型；
- 网络、损失、优化器和训练预算；
- 标签锚定、分支连续性后处理或冷启动策略；
- 海量数据和超参数搜索。

这些内容分别留给 E06/E07/E08。`D05_sim_v1` 的零噪声不是对真实硬件的假设，而是为了先完成最小因果对照。

## 4. 冻结物理系统

与 E03/E04 保持一致：

- 传感器：25 个三轴传感器，顺序和坐标严格使用冻结源中的 `SENSOR_POSITIONS`；
- 单磁体：半径 5 mm、高度 10 mm、磁化强度 950000 A/m、相对磁导率 1.0997785406，中心位于 pose 原点，磁矩为局部 `+Y_t`；
- 对置磁体：两块同规格磁体，中心间距 10 mm，磁矩分别为 `-Y_t/+Y_t`；
- 有符号磁场保留 `[Bx,By,Bz]`，禁止取绝对值或只保存模长；
- 工作空间：X/Y 为 -60–60 mm，Z 为 50–150 mm，Alpha/Gamma 为周期 0–360°，Beta 为 10–170°；
- Gamma 是局部 `X_t` 绕 `Y_t` 的自旋参数，不解释为普通 Roll-Pitch-Yaw；
- 严格 C2 姿态由唯一权威变换生成，旋转矩阵关系为 `R_c2 = R @ diag(-1,-1,1)`。

## 5. 最小 episode 设计

### 5.1 公共设置

- 每个 episode 256 帧；
- 仿真时间步长 0.01 s，仅用于定义序列次序，不宣称真实装置采样能力；
- 每个 episode 独立 seed；
- 初始位置和姿态、运动幅值、方向、相位与频率均由该 episode seed 决定；
- 不使用固定起点，不把 episode ID、split、轨迹族或时间戳输入模型；
- 单磁体与对置磁体逐帧共享完全相同的 pose、时间戳和传感器阵列；
- 对每一帧保存原始旋转 `R` 与严格等价旋转 `R_c2`。

### 5.2 九类核心轨迹

1. `static`：六个自由度严格固定；
2. `x_translation`：只改变 X，其余五个自由度固定；
3. `y_translation`：只改变 Y；
4. `z_translation`：只改变 Z；
5. `alpha_rotation`：只改变 Alpha；
6. `beta_rotation`：只改变 Beta；
7. `gamma_rotation`：只改变 Gamma；
8. `multi_axis_rotation`：三个姿态变量使用独立幅值、相位和频率变化，位置固定；
9. `decoupled_random_walk`：六个自由度由独立随机创新驱动，并在冻结工作空间内反射。

单轴 episode 的固定自由度也从完整工作空间随机采样，禁止使用“Gamma旋转总在固定中心”“平移总是直立姿态”等可被模型利用的模板。

### 5.3 两类测试专用未见轨迹

1. `unseen_lissajous_6d`：位置和姿态使用训练集中未采用的多频 Lissajous 组合；
2. `unseen_piecewise_mixed`：静止、单轴和多轴运动以随机顺序分段组合，带有训练中未出现的运动切换。

这两类只允许出现在测试集，不能在实现阶段为了调试加入训练或验证集。

### 5.4 冻结规模

| split / subset | 轨迹族 | 每族 episode | episode 数 | 帧数 |
|---|---:|---:|---:|---:|
| train | 9 类核心轨迹 | 18 | 162 | 41472 |
| validation | 9 类核心轨迹 | 6 | 54 | 13824 |
| test / in_distribution | 9 类核心轨迹 | 6 | 54 | 13824 |
| test / unseen | 2 类未见轨迹 | 15 | 30 | 7680 |
| 合计 | 11 类 | — | 300 | 76800 |

该规模是第一版最小闭环，不在 E05 中临时扩张。若工程资源不足，停止并建立新的 run/config，不可静默减少 episode 后仍称为 `D05_sim_v1`。

## 6. 随机种子与划分

- split/episode 清单 seed：`2026081850`；
- train seed 命名空间：`2026081851`；
- validation seed 命名空间：`2026081852`；
- test seed 命名空间：`2026081853`；
- 物理控制审计 seed：`2026081854`；
- 每个 episode 的实际 seed 由“命名空间 + 稳定 episode 序号”确定并写入 sidecar 与 manifest；
- 不允许使用 Python 进程相关的 `hash()` 生成 seed；
- 三个 split 的 episode seed 集合必须互斥；
- split 清单在生成磁场前产生并冻结，不能根据模型结果重新划分；
- 原 episode、单/对置磁场视图、C2标签和所有派生窗口必须共享同一个 `group_id` 和 split。

## 7. 数据格式

### 7.1 每个 episode 的 NPZ

每个 episode 保存一个压缩 NPZ，至少包含：

| 数组 | shape | dtype | 单位/说明 |
|---|---|---|---|
| `frame_index` | `[256]` | int32 | 0–255 |
| `timestamp_s` | `[256]` | float64 | 从0开始，步长0.01 s |
| `position_m` | `[256,3]` | float64 | 全局位置 |
| `angles_deg` | `[256,3]` | float64 | Alpha/Beta/Gamma，仅用于前向模型输入与展示 |
| `rotation_matrix` | `[256,3,3]` | float64 | 权威姿态标签 |
| `rotation_matrix_c2` | `[256,3,3]` | float64 | 严格C2等价姿态标签 |
| `B_single_T` | `[256,25,3]` | float64 | 单磁体有符号理想磁场 |
| `B_pair_T` | `[256,25,3]` | float64 | 对置磁体有符号理想磁场 |
| `sensor_positions_m` | `[25,3]` | float64 | 冻结传感器坐标与顺序 |

不得把网络归一化结果写回原始 NPZ。E06 若需要微特斯拉或 float32，只能由 loader 生成派生视图。

### 7.2 JSON sidecar

每个 NPZ 配套同名 JSON，至少记录：

- `dataset_id/episode_id/group_id/split/evaluation_subset/family`；
- episode seed、帧数、时间步长和全部单位；
- 物理模型、磁体参数和传感器布局版本；
- 生成代码 Git commit、配置 SHA-256 和入口脚本 SHA-256；
- 是否理想数据、噪声模型 `none`；
- NPZ 相对路径与 SHA-256；
- C2 标签定义及权威函数来源。

### 7.3 文件命名

```text
D05_sim_v1__<split>__<family>__ep####.npz
D05_sim_v1__<split>__<family>__ep####.json
```

文件名只用于追溯，loader 不得把文件名、episode ID、split 或 family 编码为模型输入。

## 8. Manifest、数据卡与冻结产物

正式数据根目录计划为 `data/simulated/D05_sim_v1/`，不进入 Git。正式审计结果位于 `experiments/E05_minimal_data_freeze/run_001/`，至少包含：

```text
manifest.csv
splits.csv
schema.json
dataset_card.md
hashes.sha256
derived_constants.json
audit_metrics.json
failures.csv
environment.txt
source_version.txt
run.log
notes.md
```

`manifest.csv` 至少包含每个 episode 的身份、split、family、seed、帧数、NPZ/JSON相对路径及各自 SHA-256。`hashes.sha256` 按相对路径排序后生成；数据集根摘要由该规范化文本再次计算 SHA-256。

## 9. 为 E06 冻结的公平视图

原始数据只保存实际单磁体和实际对置磁体的理想磁场。E06 可以从同一原始数据构造：

1. **实际系统视图：** 直接使用 `B_single_T` 与 `B_pair_T`；
2. **固定全局幅值匹配视图：** 只使用 train split 计算

\[
g=\frac{\operatorname{median}_{train}\|B_{pair}\|_2}
        {\operatorname{median}_{train}\|B_{single}\|_2},
\]

并对所有 split 的单磁体观测统一乘以同一个 `g`。

`g` 写入 `derived_constants.json`；禁止使用 validation/test 计算它，禁止逐 pose 或逐 episode 缩放。E05 只冻结该派生规则，不评价任何模型效果。

## 10. Episode-safe loader 约束

- loader 先读取 `splits.csv` 选择完整 episode；
- 每个窗口索引显式保存 `(episode_id,start_frame,end_frame,target_frame)`；
- 禁止先拼接不同 episode 的 frame；
- `seq_len=1/5/20` 都必须通过边界测试；
- 每个长度为 T 的 episode 应产生恰好 `T-seq_len+1` 个窗口；
- 输入只包含指定磁源条件的磁场；标签以最后一帧的 `position_m + rotation_matrix` 为准；
- 单帧模型与时序模型必须从相同 episode/split 读取，不能各自重新采样数据；
- 传感器张量映射固定为 `[T,25,3] -> [T,5,5,3] -> [T,3,5,5]`，并用索引哨兵测试验证通道与空间顺序。

## 11. 正式验收判据

只有以下检查全部通过，E05 才能判定 `DATASET_FREEZE_PASS`：

### A. 来源和身份

1. 冻结物理源哈希与配置匹配；
2. 正式生成入口、审计入口和 loader 的 SHA-256 已记录；
3. 数据集 ID 唯一，300 个 episode ID、group ID 和 seed 均唯一；
4. 300 个 NPZ、300 个 JSON 及全部 manifest 哈希100%匹配；
5. 数据集根摘要可重复计算。

### B. Schema 和物理完整性

1. 全部数组名称、shape、dtype 和单位严格符合第7节；
2. NaN/Inf 数量为0；
3. 工作空间越界帧数为0；
4. 旋转矩阵最大正交误差和行列式误差均不超过 `1e-10`；
5. `angles_deg` 重建旋转矩阵的最大 Frobenius 误差不超过 `1e-10`；
6. `rotation_matrix_c2` 与权威 C2 映射的最大误差不超过 `1e-10`；
7. 全部帧使用冻结前向模型复算时，保存磁场的最大归一化残差不超过 `1e-12`；
8. 传感器位置、顺序和 `[Bx,By,Bz]` 通道哨兵测试100%通过。

### C. 对称性控制

从三个 split 分层抽取共256帧：

1. 单磁体 Gamma 连续等价最大 `d_plus <= 1e-10`；
2. 对置磁体严格 C2 最大 `d_plus <= 1e-10`；
3. 对置磁体 Gamma+180°最大 `d_minus <= 1e-10`，且最小 `d_plus > 1`；
4. 任一控制失败即 E05 失败，不能通过调整阈值补救当前 run。

### D. 场景解耦

1. episode 数和每类分布与第5.4节完全一致；
2. `static` 的六自由度逐帧变化最大值不超过 `1e-12`；
3. 单轴轨迹所有非活动自由度变化最大值不超过 `1e-10`；
4. 单轴平移活动范围至少5 mm，单轴旋转活动范围至少10°；
5. 在每个 split 内汇总全部 `decoupled_random_walk` episode 后，六维随机创新两两绝对相关系数最大值不超过0.15；
6. 两类 unseen family 在 train/validation 中的数量必须为0；
7. 不允许用一个姿态自由度的值直接计算另一个自由度。

### E. Split 与窗口

1. train/validation/test 的 group ID 和 seed 交集均为空；
2. 同一 group 的全部原始/派生视图只属于一个 split；
3. test 清单在模型训练前完成并冻结；
4. `seq_len=1/5/20` 的跨 episode 窗口数均为0；
5. 三种 seq_len 的窗口总数与逐 episode 理论值完全相等；
6. loader 不返回文件名、family、split、episode ID 或 timestamp 作为默认模型特征。

### F. 公平配对

1. 每帧单磁体/对置磁体 pose、旋转矩阵、时间戳和传感器位置完全共用；
2. 单磁体和对置磁体帧数、episode 数、split 和场景分布完全相同；
3. 固定幅值因子只由 train split 计算，必须为有限正数；
4. validation/test 对该因子的贡献帧数必须为0；
5. 不得存在 pose-dependent amplitude matching。

## 12. 预注册判定

### `DATASET_FREEZE_PASS`

全部 A–F 检查通过，正式产物齐全，数据集根摘要和源版本已冻结。

允许结论：`D05_sim_v1` 是一个可用于 E06/E07 理想仿真公平对照的、episode-safe 且可追溯的数据版本。

### `DATASET_FREEZE_FAIL`

任一必需检查失败，或发现 split 泄漏、跨 episode 窗口、源哈希不匹配、物理复算失败、文件缺失/哈希不一致。

处理：保留失败 run 和原因；修复后建立新的 run 或数据集版本，不能覆盖并继续使用 `D05_sim_v1`。

### `INCONCLUSIVE`

审计未完整运行、资源不足导致部分文件未验证，或实现过程需要改变 episode 规模、schema、工作空间、物理系统、阈值或 split。

## 13. 冒烟与正式执行顺序

1. 实现三个独立入口，不修改旧生成器/loader；
2. 使用每类1个 episode、每集32帧进行工程冒烟；
3. 冒烟必须覆盖写入、读取、传感器 reshape、三种 seq_len、物理复算和三类对称控制；
4. 冒烟结果只能写 `SMOKE_ONLY_NO_DATASET_FREEZE_CONCLUSION`；
5. 研究者显式授权后才生成正式300个 episode；
6. 正式数据只写入新的空目录，存在同名文件立即停止，禁止覆盖；
7. 完成全量审计、哈希和中文记录后，才更新为 `DATASET_FREEZE_PASS/FAIL/INCONCLUSIVE`。

## 14. 停止条件

- 冻结源哈希不匹配；
- 正式输出目录非空；
- 需要改变物理模型、传感器布局、工作空间或 C2 定义；
- 需要加入未预注册噪声、饱和或 domain randomization；
- 需要改变 episode 家族、数量、帧数、seed 或 split；
- 任一文件出现非有限值或写入失败；
- 本地存储或内存不足以安全完成正式数据；
- 审计无法全量完成。

触发停止条件后不得缩小数据或放宽阈值继续使用同一 run。

## 15. 当前限制与论文边界

- E05 只证明数据工程可信，不证明定位方法有效；
- 理想零噪声数据不能支持真实精度、鲁棒性或 Sim-to-Real 结论；
- 对置磁体严格 C2 分支仍存在；保存 C2 标签是为了正确评价，而不是把分支人为消除；
- 未见轨迹只检验本次定义的两类轨迹族，不代表所有真实运动；
- 300个 episode 是完成第一版论文闭环的最小预算，后续可在不污染测试集的前提下建立新数据版本扩展。

## 16. 研究者审阅重点

正式实现前只需确认五项：

1. 第一版采用理想零噪声数据，噪声留给 E08；
2. 正式规模为300个episode、每集256帧；
3. 九类核心轨迹和两类测试专用未见轨迹；
4. 原始文件同时保存单磁体/对置磁体场及完整旋转/C2标签；
5. E06只能使用本次冻结的split，测试集不得参与调参。
