# E07 会话交接

## 权威读取顺序

1. `docs/research_master_plan.md`
2. `docs/experiment_protocol.md`
3. `experiments/registry.csv`
4. `docs/NOW.md`
5. `experiments/E06_magnet_time_2x2/run_001/notes.md`
6. `experiments/E07_branch_stress/plan.md`
7. `experiments/E07_branch_stress/config.draft.yaml`
8. `experiments/E07_branch_stress/notes.md`

聊天记忆不得替代项目文件。

## 当前状态

- E07：`PLANNED / DRAFT_NOT_APPROVED`；
- 当前产物只有文档与配置草案；
- 正式D07数据不存在；
- E07代码不存在；
- 研究者尚未确认六项科学选择；
- 当前唯一动作：审阅并确认或修改 `plan.md` 第13节；
- 禁止动作：实现、生成正式数据、Smoke、训练、读取任何新正式结果。

## 关键边界

E06绝对C2姿态误差约100–105°，不能默认把其checkpoint当作有效分支跟踪器。
E07必须先以validation-only准入Gate机械判断资格。没有合格估计器时，允许严格同输入
和oracle控制完成，但学习器分支保持结论必须记为
`INCONCLUSIVE_BASE_ESTIMATOR_INELIGIBLE`。

一次初始化的权威定义是：在episode源frame 4（首个共同评价帧）提供一次oracle完整
姿态锚点，只用于选择预测的两个C2候选之一；下一评价步起不再读取任何真实姿态或
分支标签。
