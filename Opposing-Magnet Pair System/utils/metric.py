
import numpy as np
from scipy.spatial.transform import Rotation as R
import math

def get_quat_error(quat_true, quat_pred):   
    if quat_true.ndim == 1:
        abs_dist = np.abs((quat_true * quat_pred).sum())
        rot_err = 2*180/np.pi * np.arccos(abs_dist)
    elif quat_true.ndim == 2 and quat_true.shape[1] >= 3:
        rot_err = []
        for i in range(quat_true.shape[0]):
            abs_dist = np.abs((quat_true[i] * quat_pred[i]).sum())
            if abs_dist > 1:
                print("abs_dist: ", abs_dist)
                print("quat_true: ", quat_true[i])
                print("quat_pred: ", quat_pred[i])
            rot_err_i = 2*180/np.pi * np.arccos(abs_dist)
            rot_err = np.append(rot_err, rot_err_i)
    return rot_err

def get_rotation_error(R_true, R_pred):
    dis = abs(math.acos((np.trace(np.dot(np.linalg.inv(R_true), R_pred))-1)/2)) 
	
    return dis*180/math.pi

def angle_calc(s_val, c_val):
    angle = 180 / np.pi * np.arcsin(s_val)
    if c_val < 0:   
        if angle < 0:
            angle = -180 - angle
        else:
            angle = 180 - angle
    return angle

def euler5_to_euler(euler5):
    '''
    euler5 vector to alpha, beta, gamma
    '''
    if euler5.ndim == 1:
        alpha = angle_calc(euler5[0], euler5[1])
        beta = 180 / np.pi * np.arcsin(euler5[2])
        gamma = angle_calc(euler5[3], euler5[4])
    else:
        alpha_v = euler5[:, 0:2] / np.sqrt(np.sum(euler5[:, 0:2]**2))
        beta_v = np.clip(euler5[:, 2], a_min=-1, a_max=1).reshape(-1, 1)
        gamma_v = euler5[:, 3:] / np.sqrt(np.sum(euler5[:, 3:]**2))
        alpha = np.array(list(map(angle_calc, alpha_v[:, 0], alpha_v[:, 1]))).reshape(-1, 1)
        beta = 180 / np.pi * np.arcsin(beta_v[:, 0]).reshape(-1, 1)
        gamma = np.array(list(map(angle_calc, gamma_v[:, 0], gamma_v[:, 1]))).reshape(-1, 1)

        # alpha = np.array(list(map(angle_calc, euler5[:, 0], euler5[:, 1]))).reshape(-1, 1)
        # beta = 180 / np.pi * np.arcsin(euler5[:, 2]).reshape(-1, 1)
        # gamma = np.array(list(map(angle_calc, euler5[:, 3], euler5[:, 4]))).reshape(-1, 1)

    return np.concatenate((alpha, beta, gamma), axis=1)

def get_euler5_error(ori_true, ori_pred):
    euler_true = euler5_to_euler(ori_true)
    euler_pred = euler5_to_euler(ori_pred)
    # error = np.linalg.norm(euler_true-euler_pred, axis=1)
    R_true = R.from_euler("XYZ", euler_true, degrees=True)
    R_pred = R.from_euler("XYZ", euler_pred, degrees=True)
    error = np.array(list(map(get_rotation_error, R_true.as_matrix(), R_pred.as_matrix())))
    return error

# 圆环磁铁时的误差估计
# def get_euler6_error(ori_true, ori_pred):
#     '''
    
#     '''
#     alpha_dist = np.abs((ori_true[:, 0:2] * ori_pred[:, 0:2]).sum(axis=1)).reshape(-1, 1)
#     beta_dist = np.abs((ori_true[:, 2:4] * ori_pred[:, 2:4]).sum(axis=1)).reshape(-1, 1)
#     gamma_dist = np.abs((ori_true[:, 4:6] * ori_pred[:, 4:6]).sum(axis=1)).reshape(-1, 1)
#     alpha_dist = np.minimum(alpha_dist, 1)
#     beta_dist = np.minimum(beta_dist, 1)
#     gamma_dist = np.minimum(gamma_dist, 1)
#     alpha_err = 180/np.pi * np.arccos(alpha_dist)
#     beta_err = 180/np.pi * np.arccos(beta_dist)
#     gamma_err = 180/np.pi * np.arccos(gamma_dist)

#     return np.concatenate((alpha_err, beta_err, gamma_err), axis=1)
def get_euler6_error(ori_true, ori_pred):
    '''
    计算绝对真实的 6D 位姿角度误差 (范围 0~180度)
    去除了会掩盖二义性跳变的 abs() 操作
    '''
    # 1. 计算点积（不加 np.abs，保留真实的余弦值正负号！）
    alpha_dist = (ori_true[:, 0:2] * ori_pred[:, 0:2]).sum(axis=1).reshape(-1, 1)
    beta_dist = (ori_true[:, 2:4] * ori_pred[:, 2:4]).sum(axis=1).reshape(-1, 1)
    gamma_dist = (ori_true[:, 4:6] * ori_pred[:, 4:6]).sum(axis=1).reshape(-1, 1)
    
    # 2. 将数值严格限制在 [-1.0, 1.0] 区间，防止因浮点数精度（如 1.0000001）导致 arccos 报错
    alpha_dist = np.clip(alpha_dist, -1.0, 1.0)
    beta_dist = np.clip(beta_dist, -1.0, 1.0)
    gamma_dist = np.clip(gamma_dist, -1.0, 1.0)
    
    # 3. 计算真实的角距误差
    alpha_err = 180/np.pi * np.arccos(alpha_dist)
    beta_err = 180/np.pi * np.arccos(beta_dist)
    gamma_err = 180/np.pi * np.arccos(gamma_dist)

    return np.concatenate((alpha_err, beta_err, gamma_err), axis=1)

####################(m, n, p)################
def euler_to_mnp(alpha, beta, degrees=False):
    if degrees:
        alpha, beta = np.deg2rad(alpha), np.deg2rad(beta)
    m = np.sin(beta)
    n = -np.sin(alpha)*np.cos(beta)
    p = np.cos(alpha)*np.cos(beta)
    return (m, n, p)

def mnp_to_euler(m, n, p, degrees=False):
    alpha = np.arctan2(-n, p)
    beta = np.arcsin(m)
    if degrees:
        alpha = np.rad2deg(alpha)
        beta = np.rad2deg(beta)
    return (alpha, beta)

def get_mnp_error(mnp_true, mnp_pred, degrees=False):
    ori_dist = np.abs((mnp_true * mnp_pred).sum(axis=1)).reshape(-1, 1)
    ori_dist = np.minimum(ori_dist, 1)
    ori_err = np.arccos(ori_dist)
    if degrees:
        ori_err = np.rad2deg(ori_err)

    return ori_err

def get_alpha_error(alpha_true, alpha_pred):
    alpha_error1 = np.abs(alpha_true - alpha_pred)
    alpha_error2 = np.abs(alpha_true + alpha_pred)
    # alpha_error = np.where(alpha_error1<alpha_error2, alpha_error1, alpha_error2)
    alpha_error = np.minimum(alpha_error1, alpha_error2)
    return alpha_error

def get_beta_error(beta_true, beta_pred):
    beta_error = np.abs(beta_true - beta_pred)
    return beta_error


if __name__ == "__main__":
    angle = 186
    s_val = np.sin(np.radians(angle))
    c_val = np.cos(np.radians(angle))
    print(angle_calc(s_val, c_val))

    # ori_true = np.array([[-1.2246469e-16, -1.0000000e+00, 2.5881904e-01, 0.0000000e+00, 1.0000000e+00]])
    # ori_pred = np.array([[0.06467097, -1.1053913, 0.29333907, -0.00979767, 1.012554]])
    # ori_true = np.array([[-1.2246469e-16, -1.0000000e+00, 5.7357645e-01, 0.0000000e+00, 1.0000000e+00]])
    # ori_pred = np.array([[ 0.0476306, -1.1187593, 0.61612153, -0.01721186, 1.022432]])
    # ori_true = np.array([[-1.2246469e-16, -1.0000000e+00, 8.1915206e-01, 0.0000000e+00, 1.0000000e+00]])
    # ori_pred = np.array([[ 0.03557991, -1.1220186,  0.897192,  -0.02312537, 1.0270973 ]])

    # error = get_euler5_error(ori_true, ori_pred)
    # print("error: ", error)

    ori_true = np.array([[-1.2246469e-16, -1.0000000e+00, 9.6592581e-01, 0, 0.0000000e+00, 1.0000000e+00],
                         [-1.2246469e-16, -1.0000000e+00, 9.6592581e-01, 0, 0.0000000e+00, 1.0000000e+00]])
    ori_pred = np.array([[ 0.00520783, -1.0795594,  1.0060191, 0, -0.0271248,  1.0249786 ],
                         [ 0.00520783, -1.0795594,  1.0060191, 0, -0.0271248,  1.0249786 ]])
    angle1, angle2 = 45, 50
    s_val1 = np.sin(np.radians(angle1))
    c_val1 = np.cos(np.radians(angle1))
    s_val2 = np.sin(np.radians(angle2))
    c_val2 = np.cos(np.radians(angle2))
    print("pair value1 of angle1: ", s_val1, c_val1)
    print("pair value2 of angle1: ", s_val2, c_val2)
    ori_true[0, 0] = s_val1
    ori_true[0, 1] = c_val1
    ori_pred[0, 0] = s_val2
    ori_pred[0, 1] = c_val2
    print("ori_true: ", ori_true)
    print("ori_pred: ", ori_pred)

    alpha_err = get_euler6_error(ori_true, ori_pred)
    print("alpha_error: ", alpha_err)
