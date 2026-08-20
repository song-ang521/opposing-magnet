# Windows 本机 Codex → SSH → Ubuntu GPU 服务器工作方式

- 建立日期：2026-08-20
- Windows SSH 别名：`5090`
- 服务器：`413ubuntu`
- 用户：`sa`
- 适用项目：E06 及后续经授权的服务器实验

## 1. 总体结构

```text
Windows 本机 Codex
  ├─ 连接 OpenAI、分析项目、修改本地主代码与管理 Git
  └─ 调用 Windows 自带 SSH
          ↓ ssh 5090
Ubuntu 413ubuntu
  ├─ 检查 GPU、数据、代码和运行环境
  ├─ 在独立 E06 工作区执行 Smoke/训练/评价
  └─ 保存 checkpoint、日志和运行产物
```

服务器不安装、不登录 Codex CLI。所有 Codex 推理和联网都在 Windows 本机完成；
服务器只接受本机通过 SSH 发出的普通 Linux 命令。

## 2. SSH 配置

当前 `%USERPROFILE%/.ssh/config` 中的 `Host 5090` 已实际验证，不修改：

```text
Host 5090
HostName 2051.eea.edu.gr
Port 8888
User sa
IdentityFile C:\Users\songangwork.DESKTOP-E7SDGCJ\.ssh\id_rsa
```

已验证：

- `ssh 5090 "hostname && pwd"` 返回 `413ubuntu` 和 `/home/sa`；
- `nvidia-smi` 正常；此前异常不代表 GPU 损坏；
- 服务器可访问 GitHub，但下载速度慢，代码首次部署改用本机固定快照传输。

## 3. 两个服务器项目必须隔离

### 3.1 旧项目：只读保护

```text
/home/sa/Opposing-Magnet Pair System
```

该目录约12GB，当前位于旧 `main` 提交 `cd0b656...`，包含69个已跟踪修改、
5115个已跟踪删除和5088个未跟踪项。它可能保存历史代码、数据和结果。

禁止在该目录执行：

- `git pull`、切换 E06 分支、reset 或清理；
- 删除、覆盖或混入 E06 数据；
- 把它误当成当前论文的正式 E06 工作区。

当前只复用其中的 Python/PyTorch 虚拟环境，未修改环境内容。

### 3.2 E06 独立 Git 根目录

```text
/home/sa/opposing-magnet-e06
```

身份：

```text
branch: recovery/windows-20260817
HEAD:   5af05f2c8977872a85041aad68b863053a17272e
remote: https://github.com/song-ang521/opposing-magnet.git
```

仓库中的实际 Python 项目子目录仍有空格：

```text
/home/sa/opposing-magnet-e06/Opposing-Magnet Pair System
```

所有 E06 命令必须在这个子目录执行，并正确引用完整路径。

## 4. 数据位置与身份

服务器冻结数据：

```text
/home/sa/opposing-magnet-e06/Opposing-Magnet Pair System/data/simulated/D05_sim_v1
```

已验证：

- 文件总数606；
- 300个NPZ、301个JSON；
- `hashes.sha256` 中600项全部通过；
- 数据根摘要：
  `d792c659f4087df110d262545274f399ce98a8c6a02af3a1f57b31aa9c370678`。

数据不进入 Git，不得覆盖或重新生成后仍沿用同一数据 ID。

## 5. 服务器 Python 与 GPU 环境

Python/PyTorch解释器：

```text
/home/sa/Opposing-Magnet Pair System/venv/bin/python
```

E06 独立补充依赖：

```text
/home/sa/e06_deps
```

固定运行环境变量：

```text
CUDA_VISIBLE_DEVICES=0
PYTHONNOUSERSITE=1
PYTHONPATH=/home/sa/e06_deps
MPLBACKEND=Agg
```

验证环境：

- Python 3.12.3；
- NumPy 1.26.4；
- Matplotlib 3.9.4；
- PyTorch 2.11.0+cu128；
- CUDA runtime 12.8；
- 默认 GPU：NVIDIA GeForce RTX 5090，32GB；
- RTX 5090 和 Quadro RTX 5000 都通过实际 CUDA 张量测试。

不要使用系统 Python 执行 E06：系统 NumPy 2.4.3 与系统 Matplotlib 的二进制不兼容。

## 6. Codex 日常如何通过 SSH 工作

### 6.1 只读检查

Codex 可以从 Windows 直接运行：

```powershell
ssh 5090 "hostname"
ssh 5090 "nvidia-smi"
ssh 5090 "git -C '/home/sa/opposing-magnet-e06' status --short"
```

### 6.2 运行 E06 Python

通用形式：

```powershell
ssh 5090 "cd '/home/sa/opposing-magnet-e06/Opposing-Magnet Pair System' && CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONPATH=/home/sa/e06_deps MPLBACKEND=Agg '/home/sa/Opposing-Magnet Pair System/venv/bin/python' <脚本和参数>"
```

项目路径和旧虚拟环境路径都有空格，单引号不能省略。

### 6.3 修改代码的推荐方式

为保证科研可追溯，默认采用：

1. Codex 在 Windows 主工作区使用补丁修改源码；
2. 本地检查差异和测试；
3. 形成明确 Git 检查点或单独补丁；
4. 通过 SSH/SCP 把补丁送到独立服务器工作区；
5. 服务器先运行 `git apply --check`，通过后再应用；
6. 重跑对应测试、Smoke和审计；
7. 回传服务器产物。

服务器虽然可以直接修改，但不要用临时命令对正式源码做无法追踪的字符串替换。
冻结 E06 源码一旦变化，当前 `PRE_RUN_AUDIT_PASS` 立即失效，必须重新运行
13项测试、Smoke和pre-run audit。

### 6.4 GitHub较慢时

服务器可以访问 GitHub，但首次浅克隆速度过慢并发生过HTTP传输中断。当前可靠方式是：

- Windows 从固定提交生成最小浅快照；
- 计算压缩包SHA-256；
- SCP到服务器；
- 服务器校验后解压；
- 核验branch、HEAD和工作树身份。

小型后续改动优先传Git补丁，不反复重传整个仓库。

## 7. 2026-08-20 已完成的服务器验证

1. SSH身份与配置核验通过；
2. 两张GPU及CUDA张量运算通过；
3. 旧项目保持原样；
4. E06独立工作区固定到提交 `5af05f2`；
5. D05全部600项内容哈希和根摘要通过；
6. 13项无训练测试通过；
7. 静态preflight为 `STATIC_PREFLIGHT_PASS_NO_PARAMETER_UPDATE`；
8. 四组各2 epoch Smoke为 `SMOKE_PASS_NO_SCIENTIFIC_CONCLUSION`；
9. Smoke后13项测试再次通过；
10. pre-run audit为 `PRE_RUN_AUDIT_PASS`；
11. test数组未打开；
12. 正式训练授权未创建；
13. 12次正式训练未启动。

## 8. 训练前产物

Windows回传目录：

```text
C:\Users\songangwork.DESKTOP-E7SDGCJ\Desktop\E06_server_artifacts\2026-08-20_pre_run
```

回传压缩包SHA-256：

```text
db6dee03087f28e399b2be5259f8f0bf2d077dd5059e45d08d5ada3049f9370c
```

其中保存四组Smoke checkpoint/history、环境信息、GPU信息、产物哈希、13项测试、
静态preflight和pre-run audit。

## 9. 当前硬停止点

当前允许状态已经达到：

```text
PRE_RUN_AUDIT_PASS
```

它只表示训练前条件满足，不等于研究者已经授权正式训练。当前禁止：

- 创建 `formal_authorization.json`；
- 运行4组×3 seed的12次正式训练；
- 运行 locked-test；
- 根据Smoke loss修改模型或预注册方案。

下一步唯一任务：研究者检查本次训练前记录后，明确决定是否授权 E06 正式训练。
