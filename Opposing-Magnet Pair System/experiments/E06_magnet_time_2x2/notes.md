# E06 最新记录

- 日期：2026-08-20
- 当前状态：`COMPLETED`
- 工程状态：`LOCKED_TEST_ARTIFACT_AUDIT_PASS`
- 正式实验状态：12次正式训练与一次冻结测试均已完整结束
- 已运行训练：四组2 epoch Smoke；A/B/C/D × 3 seed × 50 epoch 正式训练
- 已读取冻结测试结果：是；仅在12个checkpoint锁定后一次性读取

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

## 2026-08-19 时点尚未做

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

## 2026-08-19 时点的下一步任务（现已完成）

服务器恢复或研究者明确允许本机Smoke后，先复核源码哈希，再运行四组2 epoch
Smoke。Smoke通过后重新执行pre-run audit；只有其判定为 `PRE_RUN_AUDIT_PASS`
且研究者另行授权正式训练，才可开始12次正式训练。

当时 `pre_run_audit.json` 的状态为
`PRE_RUN_AUDIT_INCOMPLETE_WAITING_SMOKE`；该历史状态已由2026-08-20服务器
Smoke和正式pre-run audit取代。

## 服务器运行手册（2026-08-19）

- 已新增 `docs/E06_server_runbook.md`；
- 手册将服务器旧项目保护、固定提交恢复、D05全量哈希、环境检查、Smoke、
  Smoke后指标重测、pre-run audit和Windows回传设置为连续Gate；
- 手册硬停止于 `PRE_RUN_AUDIT_PASS`，不包含12次正式训练命令；
- 当前没有执行服务器命令、Smoke、正式训练或locked-test。

## 服务器恢复、Smoke与pre-run审计（2026-08-20）

1. 保留旧目录 `/home/sa/Opposing-Magnet Pair System` 原样；该目录仍是旧main和
   大量历史修改，不作为E06工作区；
2. 新建独立Git根 `/home/sa/opposing-magnet-e06`，固定分支
   `recovery/windows-20260817` 和提交 `5af05f2c8977872a85041aad68b863053a17272e`；
3. 服务器GitHub下载过慢，改用Windows生成的最小浅快照和SHA-256校验传输；
4. D05复制到新工作区，606个文件、600项内容哈希和数据根摘要全部通过；
5. 使用旧venv中未修改的PyTorch 2.11.0+cu128，并在 `/home/sa/e06_deps`
   隔离安装NumPy 1.26.4、Matplotlib 3.9.4；RTX 5090 CUDA测试通过；
6. 发现Windows快照CRLF导致预注册字节哈希第一次拒绝运行；按固定Git blob和
   Windows冻结原件恢复正确字节后，5项预注册锁0不匹配；该失败没有进入Smoke；
7. Smoke前13/13无训练测试与静态preflight通过；
8. A/B/C/D四组各2 epoch Smoke完成，判定
   `SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION`；Smoke数值不作科研解释；
9. Smoke后13/13测试再次通过，pre-run audit判定 `PRE_RUN_AUDIT_PASS`；
10. test数组未打开，未创建 `formal_authorization.json`，未启动12次正式训练；
11. 产物已回传Windows：
    `C:/Users/songangwork.DESKTOP-E7SDGCJ/Desktop/E06_server_artifacts/2026-08-20_pre_run`；
12. 实际SSH工作方式见 `docs/windows_ssh_gpu_workflow.md`。

## 正式训练启动时的下一步任务（现已完成）

监控服务器PID `2254690` 的12次正式训练完整性。训练完成后先核对12个validation
选优checkpoint、history、退出状态和哈希；在另行确认前不得打开locked-test。

## 正式训练授权与启动（2026-08-20）

1. 研究者通过消息“开始训练”明确授权E06正式训练；
2. 授权文件绑定config哈希
   `07056443bf891290c1a1ad67c44ba5065cf750e27337371eb893116cd74c09e1`
   和服务器pre-run audit哈希
   `7402671ed3f0b74a878fe2dbf6b73f5c7218c2ee16a2a88fd38f5890aea24c4f`；
3. 授权范围仅为A/B/C/D×三个预注册seed×50 epoch，明确不授权冻结测试；
4. 12次训练固定在RTX 5090上串行运行，避免混用不同GPU；
5. 后台PID为 `2254690`，总日志为
   `experiments/E06_magnet_time_2x2/run_001/formal_train.log`；
6. 首个任务 `cell=A, seed=2026081961` 已启动，GPU显存已占用；
7. 训练中不得根据中间结果修改预注册方案，不得运行 `e06_evaluate.py --locked-test`。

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

## 正式训练完成、checkpoint锁定与冻结测试（2026-08-20）

1. 正式训练于17:19:07结束，退出码0；12份history和12个validation选优
   checkpoint齐全，最优轮次、最小validation loss和checkpoint哈希一致；
2. 冻结源码、plan、config、数据根和预注册锁保持不变；训练完成时test目录不存在；
3. 研究者消息“锁定12个checkpoint，进行冻结测试”构成独立测试授权；
4. 在读取test前生成 `checkpoint_lock.json`，其SHA-256为
   `98a7f47023c767f51e7cd997d5be139482a02f2595f5e864b914b37437c35229`；
5. 12个checkpoint各评价一次，18:15:51结束，退出码0；
6. 12份prediction、12份逐episode指标、12条汇总记录、1008行episode清单完整；
7. checkpoint/history/test/result四组哈希清单全部通过，机器可读产物审计判定
   `LOCKED_TEST_ARTIFACT_AUDIT=PASS`；
8. 完整归档已回传Windows，SHA-256为
   `09bfe93f9611b10f5a5188b0d680742e32f29ddca00728be3aafded4db50abad`。

## 正式科学结论（2026-08-20）

- 四组episode等权C2姿态RMSE分别为A 100.394°、B 102.753°、C 105.196°、
  D 101.142°；绝对姿态误差很大，模型没有达到可用定位精度；
- 四个预注册姿态改善分别为C-A -4.782%、D-B +1.568%、B-A -2.349%、
  D-C +3.854%，均未同时满足5%门槛、CI下界大于0和三个seed同向；
- 因素级判定：结构效应 `INCONCLUSIVE`，时间效应 `INCONCLUSIVE`；
- 四个位置对比改善均为负，不能用姿态局部趋势掩盖位置退化；
- in-distribution与unseen均有高姿态误差，不能把问题归于单一未见轨迹族；
- 该结果不推翻E03局部物理可观测性结论，但不能支持“对置结构/时序改善学习器
  性能”，更不能支持“消除严格C2二义性”。

完整结果、结论边界与归档索引见 `run_001/notes.md`。E06按协议记为
`COMPLETED`，不是`FAILED`，也暂不升级为`PAPER_CANDIDATE`。
