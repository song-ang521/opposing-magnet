# E06 模型切换与会话交接

## 权威读取顺序

每次恢复 E06 工作时依次读取：

1. `docs/research_master_plan.md`
2. `docs/experiment_protocol.md`
3. `experiments/registry.csv`
4. `docs/NOW.md`
5. `experiments/E06_magnet_time_2x2/plan.md`
6. `experiments/E06_magnet_time_2x2/config.yaml`
7. `experiments/E06_magnet_time_2x2/notes.md`
8. 当前 run 的最新 `notes.md`（建立 run 后）
9. `docs/E06_server_runbook.md`（服务器恢复、Smoke与训练前审计的执行清单）
10. `docs/windows_ssh_gpu_workflow.md`（实际Windows→SSH→GPU服务器路径与环境）

聊天记忆不得替代上述文件中的冻结事实。

## 当前交接状态

- 阶段：E06 正式训练、checkpoint锁定、冻结测试和结果审计均已完成；
- registry：`COMPLETED`；
- 正式训练授权：已执行完毕；
- test 是否已打开：是；锁定后每个checkpoint仅评价一次；
- 静态preflight：`STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE`；
- 假数据指标测试：`METRIC_UNIT_TESTS_PASS`（13/13）；
- 代码审计：`IMPLEMENTATION_AUDIT_PASS`；
- Smoke：`SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION`；
- pre-run audit：`PRE_RUN_AUDIT_PASS`；
- checkpoint锁：12/12，SHA-256为
  `98a7f47023c767f51e7cd997d5be139482a02f2595f5e864b914b37437c35229`；
- 冻结测试：12/12，退出码0，产物审计PASS；
- 科学判定：结构效应 `INCONCLUSIVE`，时间效应 `INCONCLUSIVE`；
- 当前唯一动作：读取 `run_001/notes.md` 的结论边界后预注册E07；
- 服务器执行入口：严格按 `docs/E06_server_runbook.md`，并在
  `PRE_RUN_AUDIT_PASS` 后停止；
- 禁止动作：补跑或修改E06以追求更好结果、改变预注册指标、把无结论写成无效、
  把辅助交互项写成主结论。

## 下一次切换条件

E06 已收口，不再切回工程执行。任何模型或新会话必须先读取本交接清单和
`run_001/notes.md`，不得凭聊天记忆改写结果。下一次模型切换发生在E07：先进行科学
问题与预注册审计，预注册冻结后再进入实现；E07不得把E06结果预设为正面证据。
