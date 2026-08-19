# E06 最新记录

- 日期：2026-08-19
- 当前状态：`PRE_REGISTERED`
- 工程状态：`IMPLEMENTATION_READY_WAITING_SMOKE`
- 正式实验状态：研究者已于2026-08-19确认计划；Smoke与正式训练均未授权
- 已运行训练：否
- 已读取冻结测试结果：否

## 本次完成

1. 按顺序恢复 `research_master_plan`、`experiment_protocol`、registry、NOW 和 E05
   最新正式记录；
2. 确认 E05 `D05_sim_v1/run_001` 为 `DATASET_FREEZE_PASS`；
3. 审计旧模型、旧 loss、旧连续评价和 E05 episode-safe loader；
4. 发现旧连续评价使用第一帧真值锚定和 180° 后处理，旧 loss 使用欧拉角、Gamma
   特殊加权与 Z 区间降权，因此均不能直接承担 E06 公平因果对照；
5. 形成 E06 2×2 预注册草案和机器可读配置草案。

## 计划确认与训练前实现（2026-08-19）

1. 研究者明确确认“E06计划通过”；
2. `plan.md`、`config.yaml`、E05 manifest/split/derived constants 已写入
   `preregistration.lock.json`，5项哈希复核一致；
3. registry 已更新为 `PRE_REGISTERED`；
4. 已实现 `e06_dataset.py`、`e06_model.py`、`e06_train.py`、
   `e06_evaluate.py` 和 `e06_audit.py`；
5. 语法和模块导入检查通过；
6. 无参数更新的静态 preflight 通过：模型参数量161,065，A/B/C/D目标身份一致，
   train/validation/test目标数分别为40,824/13,608/21,168，预注册锁、数据根摘要、
   传感器映射、有限值和旋转矩阵检查全部通过；
7. 静态检查使用本机 `pytorch` Conda环境、PyTorch 2.8.0+cu126和GTX 1650 Ti；
8. 正式训练入口在缺少 `formal_authorization.json` 时按预期拒绝运行，locked-test
   入口在缺少pre-run通过记录时按预期拒绝运行；
9. 根据研究者“服务器未连接，本轮不训练”的要求，未运行会发生参数更新的Smoke。

## 当前未做

- 未修改 E01–E05 的任何冻结科学事实；
- 未修改预注册锁中的E06科学方案；
- 未执行 Smoke、训练或测试；
- 未查看任何 E06 模型结果。

## 研究者已确认

1. `seq_len=5` 作为唯一时序条件；
2. 同一网络以 `seq_len=1/5` 隔离时间信息；
3. 只使用 E05 固定全局幅值匹配视图；
4. C2 商空间训练/评价，绝对分支问题留给 E07；
5. 12 次正式训练、50 epoch、batch size 128 的预算。

## 下一步唯一任务

服务器恢复或研究者明确允许本机Smoke后，先复核源码哈希，再运行四组2 epoch
Smoke。Smoke通过后重新执行pre-run audit；只有其判定为 `PRE_RUN_AUDIT_PASS`
且研究者另行授权正式训练，才可开始12次正式训练。

当前 `pre_run_audit.json` 的诚实状态为
`PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE`，不是失败，也不是已具备正式训练权限。

## 假数据指标测试与代码审计（2026-08-19）

- 新增无训练测试入口 `e06_preflight_tests.py`；
- 13项人工C2、旋转、输入、对比、bootstrap、分区和授权Gate测试全部通过；
- 测试未创建optimizer、未调用backward、未打开test数组；
- 修复退化6D旋转、授权/审计哈希绑定、因素级判定、交互项、预注册分区、
  测试报告源码绑定和工程计时缺口；
- 未改变预注册计划、配置、数据、模型结构、loss、seed或训练预算；
- 完整审计见 `experiments/E06_magnet_time_2x2/code_audit.md`；
- 当前工程判定：`IMPLEMENTATION_AUDIT_PASS_WAITING_SMOKE`；
- pre-run仍为 `PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE`，符合研究者暂不训练要求。
