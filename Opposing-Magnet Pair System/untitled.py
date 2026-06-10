import numpy as np

# 这是一个一维数组，形状为 (3,)
pos_1d = np.array([1.0, 2.0, 3.0])
print(pos_1d.shape)  # 输出: (3,)
print(pos_1d.ndim)   # 输出: 1 (1个维度)


# 这是一个二维数组，形状为 (1, 3)
pos_2d_row = np.array([[1.0, 2.0, 3.0]])
print(pos_2d_row.shape) # 输出: (1, 3)
print(pos_2d_row.ndim)  # 输出: 2 (2个维度)

# 或者形状为 (3, 1)
pos_2d_col = np.array([[1.0], [2.0], [3.0]])
print(pos_2d_col.shape) # 输出: (3, 1)
