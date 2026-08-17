# 版本恢复清单（2026-08-17）

## 目的

在不覆盖任何现有代码的前提下，区分 GitHub 初始备份、GitHub 后续更新、Windows 当前工作区和待下载的服务器版本，并最终确定“旧结果复现基线”和“论文当前主线”。

## 已确认的 Git 历史

| 来源 | 提交 | 时间 | 说明 |
|---|---|---|---|
| GitHub 初始备份 | `8d54b2e3f49a15606957c588cb12367918d167f2` | 2026-06-10 | `Initial backup: opposing magnet pair LSTM tracker` |
| GitHub 后续更新 | `6e042c5c64c5835e579282c294f18b52b8532156` | 2026-07-21 | 更新训练、损失、评估和实时跟踪 |
| Windows 恢复快照 | `41f8828`（分支 `recovery/windows-20260817`） | 2026-08-17 | 冻结当前未提交源码、研究文档和最小忽略规则 |

说明：实验可能在 2026 年 5 月完成，但 GitHub 的首次提交时间是 2026-06-10。日期只能说明上传时间，不能单独证明训练时间。

## 与 GitHub 2026-07-21 提交完全一致的当前文件

以下文件的 Git blob 哈希与远端提交 `6e042c5` 完全相同：

| 文件 | Git blob |
|---|---|
| `train_6D.py` | `8906069feaedbebefec62fdfe2a186f88e8a58a2` |
| `losses6D.py` | `7850de73033a3a7789ebf8eaf51369eaf2bf8f26` |
| `evaluate_lstm.py` | `4d1666b426b447841d483e7d728a45a696b7b6d0` |
| `evaluate_continuous.py` | `b2404f4929191e069147f9f438c5287ca15deb48` |
| `realtime_lstm_tracker.py` | `2397cd596edb2e3ae6cba8a67325a330af15da46` |
| `planar_default.json` | `bc5993c321e2c34024529a3743e0a5a237bba232` |

结论：当前 `train_6D.py` 不是最初 GitHub 版本，而是 2026-07-21 的远端版本。旧结果复现时必须从提交 `8d54b2e` 读取旧版，不能只根据当前文件名判断。

## Windows 当前的本地候选版本

| 文件 | 最后修改时间 | Git blob | 当前判断 |
|---|---:|---|---|
| `lstm_data_generation.py` | 2026-07-30 17:00 | `e499f3c5484453c16d138999c51c250eadb00c6b` | 本地后续修改，GitHub 7 月提交未保存这次变化 |
| `lstm_data_generation_old.py` | 2026-07-29 15:31 | `7ab65cda87796617aaf4e2b3e34d83bd9ac3963f` | 本地“old”候选，不等同于权威 Git 提交，需继续核对 |
| `train_6D_pairaugment_v2_stageeval.py` | 2026-08-17 11:55 | `114402b5533c8cd833d5765ff457f23ad7a020e7` | 当前最新实验候选，尚未进入 GitHub 历史 |
| `model.py` | 2026-05-30 16:28 | `54db5f658ab5b6e2133b5e928e0facb3d64956d4` | 已纳入初始 Git 历史 |
| `magnet_model.py` | 2026-05-30 16:28 | `fcf6d72928f581f9ba1f4128707fe7f02477492a` | 已纳入初始 Git 历史 |
| `data_loader.py` | 2026-05-30 16:28 | `4ffa044802f755b7c8a60e8e453648242d6a4450` | 已纳入初始 Git 历史 |

## 尚未确认的关键关系

1. 2026 年 5 月旧结果究竟使用了哪个生成器、训练文件、checkpoint 和数据目录；
2. `lstm_data_generation_old.py` 是否为旧生成器的后期复制或再次修改版本；
3. 服务器是否保存了 GitHub 未提交的更新、训练配置、日志和 checkpoint；
4. 当前 `train_6D_pairaugment_v2_stageeval.py` 对应哪一个数据版本及已有结果。

这些问题不能通过文件名或修改时间猜测，必须结合服务器快照、日志、checkpoint 元数据和实际复现结果判断。

## 服务器版本导入规则

- 服务器恢复后，先做完整只读快照，不执行 `git pull`、`checkout` 或 `reset`；
- 快照放在当前 Git 仓库之外，不覆盖 Windows 文件；
- 优先保留 `.git`、源码、配置、日志、checkpoint 清单、结果图和少量复现数据；
- 通过文件哈希和 Git 历史比较，不依据 `old`、`new`、`final` 等文件名合并；
- 未完成对照表前，不宣布任何一版为最终论文主线。

## 安全状态

- GitHub 旧访问令牌已由用户撤销；
- 本地 `origin` 已改为不含令牌的地址；
- 本地 `.git/config` 已确认不再包含 `ghp_` 令牌模式；
- 直接 `git fetch` 因本机缺少 GitHub 登录凭据而失败，没有改变工作区；远端提交已通过 GitHub 应用只读核验。
- Windows 当前源码已提交为本地恢复快照 `41f8828`，提交后工作区干净；该提交未推送到 GitHub。
