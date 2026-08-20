# E00-A 旧模型本地来源与兼容性审计

- 状态：`CLOSED_WITH_LIMITATION`；本地来源审计已完成（PASS），原始数据不可得，不再执行 E00-B
- 开始日期：2026-08-18
- 本地审计完成日期：2026-08-18
- 旧代码基准：Git 提交 `8d54b2e3f49a15606957c588cb12367918d167f2`
- checkpoint：`results/opposing-magne_10mm/best_test_model.pt`

## 目的

确认本地 checkpoint 是否完整、是否与旧模型结构兼容，记录旧训练协议，并明确原始数据永久缺失时旧结果能够和不能够支持的结论。

## 安全方式

当前可用 Python 环境没有 PyTorch。本审计不安装依赖，不调用普通 `pickle.load`，而是使用仅允许 `OrderedDict`、PyTorch张量重建描述符和 Float/Long storage 的受限解析器。解析器只读取名称、形状、dtype 和训练元数据，不读取权重数值，也不执行 checkpoint 中的任意代码。

## 完成标准

1. checkpoint ZIP CRC 完整；
2. 顶层包含模型、epoch和优化器状态；
3. 权重名称、dtype和形状严格匹配旧 `MagneticLSTMTracker`；
4. 当前 `model.py`、`data_loader.py` 与旧提交的 Git blob 一致；
5. 输出完整复现所缺材料清单。

## 运行命令

```powershell
python audit_legacy_checkpoint.py
```

## 结果

本地审计通过，完整数据以 `checkpoint_audit.json` 为准。

### Checkpoint 完整性与结构

- 文件大小：37,518,931 bytes；
- SHA-256：`bdaba3c9ff0616445fcdb9acbb4a298ea5bcf576dd9ef4064390de6ffe1dc582`；
- ZIP CRC：通过；
- 顶层字段：`model_state_dict`、`epoch`、`optimizer_state_dict`；
- 保存 epoch：零基编号 167，即该次训练循环的第168轮；
- 模型状态：112个张量，包含buffer共3,147,673个元素；
- 与旧 `MagneticLSTMTracker` 对照：缺失键0、意外键0、shape不匹配0、dtype不匹配0；
- 结论：checkpoint 与提交 `8d54b2e` 中的旧模型结构严格兼容。

### 训练来源交叉核验

- checkpoint 中 Adam 学习率为 `4.1204617221036834e-05`；
- 根据旧脚本 `CosineAnnealingLR(T_max=300, eta_min=1e-7)` 在保存前已执行167次调度计算，期望值为 `4.120461722103682e-05`；
- 两者绝对差为 `1.36e-20`；
- 当前 `model.py` 和 `data_loader.py` 与旧提交 Git blob 完全一致；
- 当前 `train_6D.py`、`losses6D.py`、`lstm_data_generation.py` 已不是旧版本；
- 初始提交中的7个CSV/PNG结果文件均仍存在，并与 `8d54b2e` 的 Git blob 一致。

这些证据强烈支持该 checkpoint 属于旧版网络和旧版训练调度，但不能单独证明它使用了哪一份具体数据集。

### 旧流程中确认的风险

- 旧生成器未设置 NumPy 随机种子，因此重新生成只能得到同分布数据，不能还原原始样本；
- 旧 loader 先拼接所有 episode，再建立滑动窗口；按5000/100个文件、每文件400帧、序列长度5估算，训练集约19,996个窗口、测试集约396个窗口跨越文件边界，比例约1%；
- checkpoint 没有保存数据manifest、代码commit、随机种子或完整训练配置；
- 本机可用Python环境没有PyTorch，所以本次只完成安全结构审计，没有运行数值推理。

## 当前结论

E00-A 本地来源与兼容性审计完成。后续确认服务器和当前可访问 GitHub 仓库均未发现目标对置磁体原始 `dataset/`，且研究者决定不使用重新生成的数据复现。E00 因此以 `CLOSED_WITH_LIMITATION` 收口：旧 checkpoint 和历史结果可作为来源明确的历史基线，但不能重新计算原测试集全量指标，也不能承担新论文的核心因果证明。

`checkpoint_audit.json` 保留审计运行当时的 `WAITING_FOR_ORIGINAL_DATASET` 原始状态，不回写生成结果；本段决策记录是其后的项目级收口决定。`server_recovery_checklist.md` 仅作为历史恢复清单保留，不再是当前任务。

## 旧 Gamma180 调试文档复审（2026-08-20）

- 原件：`docs/磁定位系统_Gamma180度跳变_调试记录_组会汇报版_晚间完善.docx`；
- 原件 SHA-256：
  `102fb7942de62b302bf2632ffecd33b07571add69ac552e627202368f9fada6b`；
- 归档定位：**历史调试与科研风险记录，不是当前论文的正式科学证据**；
- E00 状态保持 `CLOSED_WITH_LIMITATION`，本次复审不恢复旧数据复现任务。

### 可以继续使用的内容

1. 75维输入 reshape、单位换算和 `seq_len` 一致性检查，可作为旧代码工程缺陷记录；
2. 旧流程曾用测试集参与 checkpoint 选择，该结果不能视为无偏冻结测试结论；
3. Alpha/Beta、Z区间、轨迹模板和episode数量存在结构性偏置，可解释旧结果为什么可能虚高；
4. sequence加权与episode等权可能给出明显不同的总体判断，后续应保留episode等权统计；
5. 困难episode集中于复杂 `random_walk` 的现象，可作为E07压力场景设计线索；
6. 对周期角先计算圆周差再判断跳变的处理方向正确，但只能作为Gamma辅助诊断；
7. CNN/LSTM/Gamma Head投影分析和V1/V2 Pair Loss只描述旧checkpoint与旧协议下的内部现象，保留为失败尝试与机制假设。

### 已废弃或必须降级的表述

1. 文档中的“主要二义性已经/基本解决”不再作为项目结论；
2. 文档的Synthetic Pair固定位置、Alpha、Beta，仅令 `Gamma+180°`。在E01冻结理想模型中该变换满足有符号磁场整体反号 `B'=-B`，因此它只检验网络区分反号输入的能力，不检验严格同场C2分支；
3. `Gamma error < 90°`、`>150° jump` 和Gamma圆周差可以继续作为旧链路诊断量，但不能作为物理分支身份或严格二义性的主要判据；
4. V1/V2数值不得进入当前论文核心结果，也不得用于中途修改E06预注册模型、损失或评价方案；
5. 仅凭真实板预测Gamma曲线不能判断真实branch switching；真实结论仍需要外部姿态真值并先排除angle wrapping。

### 当前权威解释与使用规则

- 当前物理定义以 `experiments/E01_E02_symmetry_audit/notes.md` 和
  `docs/research_master_plan.md` 为准；
- Gamma-only `+180°` 是反号关系，不是严格同场；完整C2变换
  `(Xt,Yt,Zt) -> (-Xt,-Yt,Zt)` 才是当前理想模型中的严格同场分支；
- 两个C2等价姿态的Gamma数值差不是固定90°或固定180°；
- 当前创新点限定为：对置双磁体相对单磁体恢复局部自旋灵敏度和六维局部可观测性，
  但完全相同的理想对称磁体仍保留全局C2二分支；
- 原Word保持字节不变并纳入Git，今后只作历史来源引用，不直接修改为“新结论版”。
