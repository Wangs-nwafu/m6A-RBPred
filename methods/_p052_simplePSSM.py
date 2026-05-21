import numpy as np
import os

def pssm(eachline):
    """解析 PSSM 文件的一行，返回 20 个氨基酸得分"""
    str_list = eachline.split()
    scores = [int(i) for i in str_list[2:22]]  # 第 3 到 22 列为 PSSM 分数
    return scores

def pad_trunc(pro_array, N):
    """填充或截断 PSSM 数组至指定长度 N"""
    protein = np.zeros((N, 20), dtype=np.int32)
    length = len(pro_array)
    if length <= N:
        protein[:length, :] = pro_array
    else:
        protein[:, :] = pro_array[:N, :]
    return protein

def simplifypssm(pssmdir, N):
    """简化 PSSM 文件，不返回值"""
    listfile = os.listdir(pssmdir)
    for eachfile in listfile:
        with open(os.path.join(pssmdir, eachfile), 'r') as inputpssm:
            pssm_array = []
            for i, line in enumerate(inputpssm):
                if i < 3 or not line.strip():  # 跳过头 3 行和空行
                    continue
                if i >= N + 3:  # 限制最大长度
                    break
                one_array = pssm(line)
                pssm_array.append(one_array)
            # 仅生成并填充数据，不存储或返回
            pad_trunc(np.array(pssm_array), N)