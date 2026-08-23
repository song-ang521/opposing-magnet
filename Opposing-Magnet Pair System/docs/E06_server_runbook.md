# E06 服务器运行手册：恢复、Smoke 与训练前审计

- 适用实验：`E06 / run_001`
- 当前科学状态：`PRE_REGISTERED`
- 当前工程状态：`IMPLEMENTATION_AUDIT_PASS_WAITING_SMOKE`
- 本手册允许的终点：`PRE_RUN_AUDIT_PASS`
- 本手册禁止的动作：12 次正式训练、locked-test、修改预注册方案
- 固定分支：`recovery/windows-20260817`
- 固定 Git 提交：`5af05f2c8977872a85041aad68b863053a17272e`
- 冻结数据：`D05_sim_v1`
- 冻结数据根摘要：`d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678`

> 本手册不是正式训练授权。即使全部步骤通过，也必须停在训练前，等待研究者单独确认。

## 1. 本次服务器工作的唯一目标

服务器恢复后，只完成以下证据链：

1. 保护服务器原有项目，避免覆盖尚未取回的代码和结果；
2. 在独立新目录恢复固定的 E06 代码提交；
3. 将本地冻结数据 `D05_sim_v1` 完整复制到服务器；
4. 校验 600 个 episode 文件、manifest、split 和数据根摘要；
5. 记录 Python、PyTorch、CUDA、GPU、磁盘和 Git 环境；
6. 重跑 13 项无训练指标测试和静态 preflight；
7. 运行四组、每组 2 epoch 的 Smoke；
8. 再次运行 13 项无训练指标测试；
9. 运行独立 pre-run audit；
10. 将 Smoke 与审计产物备份回 Windows；
11. 若最终判定为 `PRE_RUN_AUDIT_PASS`，立即停止并等待正式训练授权。

Smoke 只检查数据流、前向/反向传播、梯度、checkpoint、四组公平身份和输出流程，
不能作为论文结果，也不能据此挑模型、改损失或解释科学结论。

## 2. 三条不可破坏的边界

### 2.1 不覆盖服务器旧项目

服务器原项目可能包含尚未下载的源码、日志、checkpoint 或 Git 历史。不要在该目录中
执行 `git pull`、`git checkout`、`git reset`、清理或删除。先按
`experiments/E00_legacy_local_audit/server_recovery_checklist.md` 做只读快照，再建立全新
E06 工作目录。

### 2.2 不覆盖任何既有 E06 输出

程序会拒绝覆盖非空的 `experiments/E06_magnet_time_2x2/smoke/run_001/`。如果该目录
已经存在，无论是完整还是中断产物，都先停止、备份并记录，不要直接删除后重跑。

### 2.3 不提前接触正式测试和训练

- Smoke 只使用 train/validation，不读取 test 数组；
- 不创建 `formal_authorization.json`；
- 不执行带 `--formal` 的命令；
- 不执行 `e06_evaluate.py --locked-test`；
- 不创建或手工修改 checkpoint lock；
- 不因 Smoke 数值好坏修改 `plan.md`、`config.yaml` 或预注册判据。

## 3. 开始前填写的服务器信息

以下占位符必须按真实服务器填写，不要照抄尖括号内容：

| 占位符                      | 含义                   | 示例形式                                         |
| ------------------------ | -------------------- | -------------------------------------------- |
| `<SERVER_USER_HOST>`     | SSH 登录名与地址           | `user@192.0.2.10`                            |
| `<SERVER_E06_PARENT>`    | 新 E06 工作目录的父目录       | `/data/research/songang`                     |
| `<SERVER_E06_REPO>`      | 新克隆仓库绝对路径            | `/data/research/songang/opposing-magnet-e06` |
| `<SERVER_PYTHON_ENV>`    | 已确认可用的 Conda/venv 环境 | `pytorch`                                    |
| `<WINDOWS_ARTIFACT_DIR>` | 回传产物的新目录             | Windows 上独立、空的备份目录                           |

推荐始终使用新的 `<SERVER_E06_REPO>`，不要把它指向服务器原有项目。

## 4. Gate S0：保护旧服务器内容

在服务器上先定位旧项目，但只做读取和快照。最低记录：

```bash
pwd
git status --short
git branch --show-current
git rev-parse HEAD
git remote -v
```

如果旧项目存在未提交文件，先按 E00 清单完整复制到仓库之外的新快照目录。完成前不要
在旧项目里切分支或拉取 E06。

通过条件：旧项目已保持原样，E06 将在全新目录操作。

## 5. Gate S1：建立固定代码工作区

在服务器新目录中克隆 E06 分支：

```bash
cd <SERVER_E06_PARENT>
git clone --branch recovery/windows-20260817 --single-branch git@github.com:song-ang521/opposing-magnet.git opposing-magnet-e06
cd <SERVER_E06_REPO>
```

核验身份：

```bash
git branch --show-current
git rev-parse HEAD
git status --short
git remote -v
```

必须同时满足：

- 当前分支为 `recovery/windows-20260817`；
- HEAD 完整哈希为 `5af05f2c8977872a85041aad68b863053a17272e`；
- 新克隆工作区在复制数据前为干净状态；
- remote 指向 `song-ang521/opposing-magnet`。

若 GitHub SSH 不可用，可改用 HTTPS 克隆，但提交哈希仍必须完全相同。提交不匹配时
立即停止，不要用“看起来差不多”的版本继续。

## 6. Gate S2：复制冻结数据

### 6.1 服务器先确认目标不存在

```bash
cd <SERVER_E06_REPO>
test ! -e data/simulated/D05_sim_v1
mkdir -p data/simulated
```

如果第一条返回失败，说明目标已经存在。不要覆盖；先检查它的来源和哈希，再决定是否
使用。若无法证明其身份，改用另一个全新仓库目录。

### 6.2 从 Windows 复制

在 Windows PowerShell 中填写变量后复制：

```powershell
$E06Server = "<SERVER_USER_HOST>"
$E06ServerRepo = "<SERVER_E06_REPO>"
$E06LocalRepo = "C:\Users\songangwork.DESKTOP-E7SDGCJ\Desktop\Opposing-Magnet\Opposing-Magnet Pair System"
scp -r "$E06LocalRepo\data\simulated\D05_sim_v1" "${E06Server}:$E06ServerRepo/data/simulated/"
```

源数据的预期身份：

- 文件总数：606；
- `.npz`：300；
- `.json`：301，其中含 300 个 episode sidecar 和 `schema.json`；
- 其余文件：`manifest.csv`、`splits.csv`、`hashes.sha256`、`dataset_card.md`、
  `source_version.txt`；
- 当前本地总大小约 83,426,016 bytes。

复制中断时不要盲目重复覆盖。保留现场，先检查目标内容；优先重新建立一个空目标目录后
完整复制。

## 7. Gate S3：完整数据校验

### 7.1 文件数量与磁盘

```bash
cd <SERVER_E06_REPO>/data/simulated/D05_sim_v1
find . -maxdepth 1 -type f | wc -l
find . -maxdepth 1 -type f -name '*.npz' | wc -l
find . -maxdepth 1 -type f -name '*.json' | wc -l
du -sb .
df -h .
```

预期分别为 606、300、301。`du` 结果可能因文件系统分配方式略有不同，不能替代哈希。
正式训练还需要额外空间保存 12 个 checkpoint 和预测结果；本阶段至少确认服务器没有
接近满盘。

### 7.2 校验全部 600 个 episode 文件

```bash
sha256sum -c hashes.sha256
```

必须是 600 项全部 `OK`。任一 `FAILED`、缺失文件或读取错误都必须停止；不要重生成、
修补或只跳过坏文件。

### 7.3 校验数据根摘要

```bash
python -c "from pathlib import Path; import hashlib; p=Path('hashes.sha256'); print(hashlib.sha256(p.read_text(encoding='utf-8').encode('utf-8')).hexdigest())"
```

必须输出：

```text
d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678
```

通过条件：600 项哈希全部通过，数据根摘要完全一致。

## 8. Gate S4：服务器环境检查

激活服务器上准备使用的 Python 环境，然后记录：

```bash
conda activate <SERVER_PYTHON_ENV>
python --version
python -c "import matplotlib, numpy, torch; print('numpy', numpy.__version__); print('matplotlib', matplotlib.__version__); print('torch', torch.__version__); print('cuda_runtime', torch.version.cuda); print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
nvidia-smi
```

本机已通过的参考环境是 Python 3.11.13、PyTorch 2.8.0+cu126、CUDA 12.6、GTX
1650 Ti，但这只是参考，不要求服务器型号相同。服务器必须满足：

- `numpy`、`matplotlib`、`torch` 可以导入；
- `torch.cuda.is_available()` 为 `True`；
- PyTorch 与服务器 NVIDIA 驱动/CUDA 兼容；
- GPU 和磁盘可正常使用；
- 没有通过改代码或关闭冻结的确定性设置来“解决”环境问题。

若确定性 CUDA 算子报错，停止并记录完整错误。不得静默关闭
`torch.use_deterministic_algorithms(True)`。

## 9. Gate S5：训练前无参数更新检查

回到仓库根目录：

```bash
cd <SERVER_E06_REPO>
python e06_preflight_tests.py
python e06_audit.py --config experiments/E06_magnet_time_2x2/config.yaml --stage static_preflight
```

检查机器可读结果：

```bash
python -c "import json; p=json.load(open('experiments/E06_magnet_time_2x2/metric_unit_tests.json', encoding='utf-8')); print(p['verdict'], p['tests_run'], p['failure_count'], p['error_count'])"
python -c "import json; p=json.load(open('experiments/E06_magnet_time_2x2/static_preflight.json', encoding='utf-8')); print(p['verdict'], p['dataset_root_digest_actual'], p['cuda_available'], p['cuda_device'])"
```

必须得到：

- `METRIC_UNIT_TESTS_PASS`；
- `tests_run = 13`、`failure_count = 0`、`error_count = 0`；
- `STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE`；
- 数据根摘要匹配；
- 四组目标身份一致；
- 四组模型参数量均为 161,065；
- 没有创建 optimizer、调用 backward 或打开 test 数组。

任一项不符都停止，不进入 Smoke。

## 10. Gate S6：四组 2 epoch Smoke

### 10.1 启动前最后确认

```bash
cd <SERVER_E06_REPO>
test ! -e experiments/E06_magnet_time_2x2/smoke/run_001
test ! -e experiments/E06_magnet_time_2x2/formal_authorization.json
test ! -e experiments/E06_magnet_time_2x2/run_001/checkpoint_lock.json
git diff --exit-code -- e06_dataset.py e06_model.py e06_train.py e06_evaluate.py e06_audit.py e06_preflight_tests.py experiments/E06_magnet_time_2x2/plan.md experiments/E06_magnet_time_2x2/config.yaml
git diff --cached --exit-code -- e06_dataset.py e06_model.py e06_train.py e06_evaluate.py e06_audit.py e06_preflight_tests.py experiments/E06_magnet_time_2x2/plan.md experiments/E06_magnet_time_2x2/config.yaml
```

最后一条必须无输出。若 Smoke 目录已存在或冻结源码/方案出现差异，停止审计。

### 10.2 运行唯一 Smoke 命令

```bash
python e06_train.py --config experiments/E06_magnet_time_2x2/config.yaml --smoke
```

该命令固定运行 A/B/C/D 四组，每组 2 epoch，使用 Smoke seed `2026081960`，只抽取
少量 train/validation episode。不要拆成四条自定义命令，不要改变 epoch、batch、seed
或数据范围。

### 10.3 检查 Smoke 判定

```bash
python -c "import json; p=json.load(open('experiments/E06_magnet_time_2x2/smoke/run_001/smoke_summary.json', encoding='utf-8')); print(p['verdict'], p['scientific_conclusion_allowed']); [print(x['cell'], x['parameter_count'], x['best_validation_total_loss']) for x in p['cells']]"
```

必须满足：

- 判定为 `SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION`；
- `scientific_conclusion_allowed` 为 `False`；
- A/B/C/D 四组都存在；
- 参数量、初始权重哈希、train 身份和 validation 身份的公平性检查通过；
- loss 为有限值；
- 每组 checkpoint 和 `history.json` 均成功写入。

Smoke loss 的组间高低不是 E06 结果。禁止因某组 Smoke loss 较差而调参或换模型。

## 11. Gate S7：Smoke 后重新绑定源码与审计

Smoke 完成后必须重新运行指标测试，使报告绑定当前源码哈希：

```bash
cd <SERVER_E06_REPO>
python e06_preflight_tests.py
python e06_audit.py --config experiments/E06_magnet_time_2x2/config.yaml --stage pre_run
```

检查最终训练前判定：

```bash
python -c "import json; p=json.load(open('experiments/E06_magnet_time_2x2/pre_run_audit.json', encoding='utf-8')); print(p['verdict']); print(p['smoke_verdict']); print(p['metric_unit_tests_verdict']); print(p['dataset_root_digest_actual']); print(p['cuda_device'])"
```

唯一允许申请正式训练授权的组合是：

```text
PRE_RUN_AUDIT_PASS
SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION
METRIC_UNIT_TESTS_PASS
d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678
<服务器实际 GPU>
```

注意：`PRE_RUN_AUDIT_PASS` 只表示“可以提交给研究者决定是否正式训练”，不等于已经
授权训练。

## 12. Gate S8：保存并回传训练前产物

先在服务器记录当前身份：

```bash
cd <SERVER_E06_REPO>
git rev-parse HEAD > experiments/E06_magnet_time_2x2/smoke/run_001/server_git_head.txt
git status --short > experiments/E06_magnet_time_2x2/smoke/run_001/server_git_status.txt
python --version > experiments/E06_magnet_time_2x2/smoke/run_001/server_python.txt 2>&1
nvidia-smi > experiments/E06_magnet_time_2x2/smoke/run_001/server_nvidia_smi.txt
find experiments/E06_magnet_time_2x2/smoke/run_001 -type f ! -name 'artifact_hashes.sha256' -print0 | sort -z | xargs -0 sha256sum > experiments/E06_magnet_time_2x2/smoke/run_001/artifact_hashes.sha256
```

然后在 Windows 新建一个空的、带日期时间的回传目录，并复制：

```powershell
$E06Server = "<SERVER_USER_HOST>"
$E06ServerRepo = "<SERVER_E06_REPO>"
$E06ArtifactDir = "<WINDOWS_ARTIFACT_DIR>"
New-Item -ItemType Directory -Path $E06ArtifactDir
scp -r "${E06Server}:$E06ServerRepo/experiments/E06_magnet_time_2x2/smoke/run_001" $E06ArtifactDir
scp "${E06Server}:$E06ServerRepo/experiments/E06_magnet_time_2x2/metric_unit_tests.json" $E06ArtifactDir
scp "${E06Server}:$E06ServerRepo/experiments/E06_magnet_time_2x2/static_preflight.json" $E06ArtifactDir
scp "${E06Server}:$E06ServerRepo/experiments/E06_magnet_time_2x2/pre_run_audit.json" $E06ArtifactDir
```

回传目录必须是新的，避免覆盖此前产物。Smoke checkpoint 不提交 Git；是否保留在服务器
和 Windows 由后续收口决定，但至少在审计完成前保留。

## 13. 硬停止点

完成以下清单后，本手册执行结束：

- [ ] 服务器原项目已保护，未被 pull/checkout/reset/清理；
- [ ] E06 新工作区 HEAD 为 `5af05f2c8977872a85041aad68b863053a17272e`；
- [ ] `D05_sim_v1` 600 项 episode 哈希全部通过；
- [ ] 数据根摘要为 `d792c659...c370678`；
- [ ] 13/13 无训练测试通过；
- [ ] 静态 preflight 通过；
- [ ] 四组 2 epoch Smoke 通过；
- [ ] Smoke 后 13/13 测试再次通过；
- [ ] pre-run audit 为 `PRE_RUN_AUDIT_PASS`；
- [ ] 所有训练前产物已回传 Windows；
- [ ] 未创建正式授权，未运行正式训练，未打开 locked-test。

到这里必须停止，并向研究者报告：

1. 服务器 Git HEAD；
2. GPU、PyTorch 和 CUDA 环境；
3. 数据全量哈希结果；
4. Smoke 判定；
5. pre-run audit 判定；
6. 异常与回传产物位置。

只有研究者查看这些记录并明确说“授权 E06 正式训练”后，才可以创建与当前
`config.yaml` 和 `pre_run_audit.json` 哈希绑定的 `formal_authorization.json`。本手册不
包含正式训练命令，防止误启动。

## 14. 异常处理矩阵

| 异常                 | 立即动作                     | 禁止动作                |
| ------------------ | ------------------------ | ------------------- |
| 服务器旧项目有未提交内容       | 只读快照并单独回收                | 在旧项目 pull、reset 或清理 |
| Git HEAD 不等于固定提交   | 停止并报告实际 HEAD             | 继续运行“相近版本”          |
| 数据目录已存在            | 审计来源和哈希，必要时换新目录          | 直接覆盖或混合复制           |
| 任一 episode 哈希失败    | 停止并重新完整传输到空目录            | 跳过坏文件或重生成单个样本       |
| CUDA 不可用           | 记录驱动/PyTorch信息并停止        | 未经审计改为 CPU 正式流程     |
| 确定性算子报错            | 保存完整错误并升级代码审计            | 关闭确定性设置后继续          |
| 13 项测试失败           | 保存报告，停止 Smoke            | 修改测试来“通过”           |
| Smoke 中断           | 保留并回传部分目录                | 删除 `run_001` 后静默重跑  |
| Smoke loss 很差但流程正常 | 仍只按 Gate 判定，不作科学解释       | 根据 Smoke 调参或换架构     |
| pre-run 不是 PASS    | 保存 JSON 并停止              | 创建正式授权或启动训练         |
| 源码在审计后变化           | 重跑测试、Smoke影响审计和pre-run审计 | 沿用旧审计文件             |

## 15. 完成后的记录模板

```text
E06 服务器训练前交接
- 日期：
- 服务器新工作区：
- Git HEAD：
- Python / PyTorch / CUDA / GPU：
- 数据600项哈希：PASS / FAIL
- 数据根摘要：
- 13项测试（Smoke前）：
- 静态preflight：
- Smoke：
- 13项测试（Smoke后）：
- pre-run audit：
- 是否创建正式授权：否
- 是否运行正式训练：否
- 是否打开locked-test：否
- 回传产物位置：
- 异常：
- 下一步唯一任务：等待研究者决定是否授权E06正式训练
```
