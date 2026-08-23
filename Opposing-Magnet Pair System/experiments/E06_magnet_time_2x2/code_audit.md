# E06 假数据指标测试与训练前代码审计

- 日期：2026-08-19
- 审计范围：E06 数据、模型、损失、训练、评价、统计和授权 Gate
- 科学方案状态：`PRE_REGISTERED`，本次未修改 `plan.md` 或 `config.yaml`
- 参数更新：无
- backward：未调用
- optimizer：未创建
- 冻结 test 数组：未打开
- 总判定：`IMPLEMENTATION_AUDIT_PASS_WAITING_SMOKE`

## 1. 机器检查结果

| 检查 | 结果 |
|---|---|
| 预注册锁5项哈希 | 全部匹配 |
| Python语法与模块导入 | 通过 |
| 人工指标单元测试 | 13/13通过，0失败，0错误 |
| C2等价姿态损失 | `R`与`R_c2`均可得到零C2损失 |
| 原始SO(3)与C2指标区分 | 通过；180°原始误差不会污染C2误差 |
| 6D旋转退化输入 | 零向量、共线向量仍输出有限合法旋转 |
| E05角度—旋转矩阵约定 | 反解往返通过 |
| A/B/C/D目标身份 | 完全一致 |
| 输入长度 | A/C=1，B/D=5 |
| 单/对置输入缩放 | 与E05冻结规则一致 |
| 禁止特征进入模型 | 模型forward只接收磁场张量 |
| branch switch episode边界 | 不跨episode计数 |
| Z/Beta/family/subset分区 | 全部样本守恒，无删除 |
| 正向改善判定 | 结构和时间因素方向、CI与判定正确 |
| 无改善判定 | 不会误判为支持，返回预注册的无实用效应判定 |
| 未授权正式训练 Gate | 正确拒绝 |
| 未授权 locked-test Gate | 正确拒绝且不生成checkpoint锁 |
| 静态preflight | `STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE` |
| 当前pre-run audit | `PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE` |

机器可读测试结果见 `metric_unit_tests.json`；静态与pre-run结果分别见
`static_preflight.json` 和 `pre_run_audit.json`。

## 2. 审计中发现并已修复的问题

### Critical：授权与审计版本原先未强绑定

原实现只检查授权文件和pre-run判定是否存在；理论上源码可在审计后被修改，或授权
文件可指向另一版配置。

已修复：

- 正式训练和locked-test都重新校验预注册锁；
- 正式授权必须绑定当前 `config.yaml` SHA-256；
- 正式授权必须绑定当前 `pre_run_audit.json` SHA-256；
- 正式入口重新计算全部审计源码哈希，审计后任一源码变化都会停止。

### Major：退化6D旋转可能不是合法旋转矩阵

零向量或两列共线时，普通Gram–Schmidt可能输出零列。已加入确定性正交后备轴，
并用零向量、共线向量和极小向量测试正交性与行列式。

### Major：评价包缺少完整因素判定

原评价只保存四个对比，没有按预注册规则输出 structure/time 的因素级判定，也没有
输出辅助交互项。现已补充：

- `SUPPORTED / CONTEXT_DEPENDENT / NO_PRACTICALLY_RELEVANT_EFFECT_AT_5_PERCENT /
  INCONCLUSIVE`；
- `(C-D)-(A-B)` 的两阶段bootstrap交互估计；
- 正向改善与无改善两套人工结果测试。

### Major：预注册辅助分区尚未落地

已补充全量、in-distribution/unseen、family、Z三等宽区间和Beta三等宽区间统计，
并验证各分区样本数守恒。

### Major：指标测试报告可能与当前源码脱节

现测试报告保存6个被测入口的SHA-256；pre-run audit要求测试报告哈希与当前源码
完全一致，旧测试报告不能为新源码背书。

### Minor：数据schema检查漏列 `angles_deg`

评价需要该数组做欧拉角分量诊断。现已加入显式required schema检查；该角度仍不
进入模型或训练损失。

### Minor：工程指标不完整

已在训练记录中加入峰值CUDA显存，在locked-test评价中加入batch=1 warmup后延迟
统计。当前未实际运行，因此没有伪造数值。

## 3. 仍保留但不阻塞Smoke的边界

1. `E06PoseNet` 的全局池化可能限制绝对定位精度，但四组结构完全相同，仍能承担
   当前冻结的公平因素比较；这是已确认架构的科学风险，不在看结果前换模型。
2. E06未预注册“灾难性失败”的数值阈值，因此评价代码不事后发明阈值；
   `failures.csv` 保存并按C2误差排序全部episode。阈值型分支压力结论留给E07。
3. 本轮没有运行Smoke，无法验证CUDA确定性反向传播、梯度和checkpoint roundtrip；
   因此不得把当前审计写成 `PRE_RUN_AUDIT_PASS`。
4. 本轮没有训练或测试结果，不形成任何E06科学结论。

## 4. 当前允许的下一步

服务器恢复或研究者授权本机后，只运行预注册四组2 epoch Smoke。Smoke通过后：

1. 重新运行13项无训练指标测试；
2. 重新运行pre-run audit并冻结最新源码哈希；
3. 确认判定为 `PRE_RUN_AUDIT_PASS`；
4. 生成绑定config和pre-run audit哈希的正式授权文件；
5. 再由研究者单独授权12次正式训练。

当前禁止跳过Smoke、直接训练或打开冻结test。
