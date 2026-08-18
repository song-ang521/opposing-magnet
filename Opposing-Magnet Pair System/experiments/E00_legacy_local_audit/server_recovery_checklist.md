# E00 服务器恢复清单

服务器重新上电后，目标是取得只读快照，不在服务器原项目中合并或清理文件。

## 禁止事项

- 不执行 `git pull`、`git checkout`、`git reset` 或批量清理；
- 不覆盖当前Windows项目；
- 不重新生成 `dataset/`；
- 不根据 `old`、`new`、`final` 等文件名判断版本；
- 不把包含凭据的远程地址或配置公开上传。

## 必须恢复

1. 服务器项目的完整源码和 `.git` 历史；
2. 原路径 `/mnt/backup/Opposing-Magnet Pair System/dataset/`；
3. 所有 `train*.npy`、`test*.npy` 的文件名、大小、修改时间和SHA-256；
4. `best_test_model.pt` 及其他 checkpoint，并计算SHA-256；
5. 训练日志、终端输出、结果图、逐样本预测和配置文件；
6. 当时的Python、PyTorch、CUDA版本及可用环境文件；
7. `git status`、当前分支、HEAD提交和最近提交记录。

## Windows 导入位置

服务器内容应放到当前Git仓库之外的新目录，例如：

```text
Opposing-Magnet_server_snapshot_YYYYMMDD/
```

导入后先比较文件哈希和Git历史，再决定复制哪些文件。任何文件在对照表完成前都不覆盖当前工作区。

## E00-B 开始条件

- checkpoint哈希已与本地版本比较；
- 原测试集文件数量和哈希已登记；
- 旧代码版本已固定；
- PyTorch环境可以只读加载checkpoint；
- 统一评估脚本先在少量样本上通过，再运行完整测试集。
