# D05_sim_v1 数据卡

- 模式：`formal`
- episode：300
- 每个episode帧数：256
- train/validation/test：162/54/84
- 物理模型：理想磁偶极子
- 噪声模型：无
- 磁源条件：同一pose下的单磁体与对置双磁体成对保存
- 姿态权威标签：完整旋转矩阵；同时保存严格C2等价旋转
- 限制：本数据不支持真实噪声、真机精度或Sim-to-Real结论
