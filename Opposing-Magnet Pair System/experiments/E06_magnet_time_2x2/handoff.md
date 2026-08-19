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

聊天记忆不得替代上述文件中的冻结事实。

## 当前交接状态

- 阶段：E06 已预注册且实现完成，等待服务器恢复或研究者授权本机Smoke；
- registry：`PRE_REGISTERED`；
- 正式训练授权：否；
- test 是否已打开：否；
- 静态preflight：`STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE`；
- 假数据指标测试：`METRIC_UNIT_TESTS_PASS`（13/13）；
- 代码审计：`IMPLEMENTATION_AUDIT_PASS_WAITING_SMOKE`；
- pre-run audit：`PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE`；
- 当前唯一动作：等待后运行四组2 epoch Smoke；
- 禁止动作：跳过Smoke正式训练、读取E06 test结果、依据结果改计划。

## 下一次切换条件

计划、配置和数据来源已由独立预注册锁冻结，工程实现与静态preflight已完成。
下一次只运行Smoke；Smoke完成后必须重跑13项指标测试及包含源码哈希和精确参数量的pre-run audit，
才能申请正式训练授权。任何模型或新会话都必须先重新读取本交接清单。
