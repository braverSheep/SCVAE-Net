
import numpy as np
import torch
import os
import scipy
from torch.utils.data import Dataset, DataLoader
import random
from scipy.ndimage import zoom

SEED_data_dir = "D:/Granular-ball/SEED"
Data_root = os.path.join(SEED_data_dir, "dataset_seed")   # 生成的 .pth 存放处

seesion1_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
seesion2_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
seesion3_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
labels = [seesion1_label, seesion2_label, seesion3_label]

def eeg_transformer(x, data_process="Standardization"):
    if data_process == "Standardization" :
        return (x - x.mean()) / x.std()
    # if data_process == "min_max_normalization":
    #     return (x - x.min()) / (x.max - x.min() + 1e-8)



# 从SEED-IV数据集中提取单个受试者（subject）在某个会话（session）中的数据，并将其保存为一个PyTorch张量文件（.pth）
def single_subject_dataset(session_num=1, subj_num=1):

    sample_list = []        #存储处理后的样本数据
    sample_label_list = []  #存储样本对应的标签

    # 4.1 找到原始 mat 文件
    session_dir = os.path.join(SEED_data_dir, "seed_4s", str(session_num))
    for fname in os.listdir(session_dir):
        if int(fname.split("_")[0]) == subj_num:
            mat_path = os.path.join(session_dir, fname)
            break
    else:
        raise FileNotFoundError(f"未找到受试者 {subj_num} 的 mat 文件！")

    # 4.2 提取数据
    for trial in range(15):
        de = scipy.io.loadmat(mat_path)[f'de_LDS{trial + 1}']  # (chan, time, freq)
        y = int(labels[session_num - 1][trial])

        for t in range(de.shape[1]):
            x = torch.tensor(de[:, t, :]).float()
            x = eeg_transformer(x, "Standardization")
            sample_list.append(x)
            sample_label_list.append(y + 1)

    # 4.3 保存
    out_dir = os.path.join(Data_root, f"{session_num}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save({'data': sample_list, 'labels': sample_label_list},
               os.path.join(out_dir, f"subject{subj_num}.pth"))
    print(f"已保存 -> {out_dir}/subject{subj_num}.pth")


def load_subject(session_num=1, subj_num=1):
    pth_path = os.path.join(Data_root, f"{session_num}", f"subject{subj_num}.pth")
    if not os.path.exists(pth_path):
        print(f"路径不存在：{pth_path}")
        return None

    dic = torch.load(pth_path)
    data, label = dic['data'], dic['labels']
    print(f"subject: {subj_num}, samples_num: {len(data)}")
    uniq, cnt = np.unique(label, return_counts=True)
    print(dict(zip(uniq, cnt)))
    return label


if __name__ == "__main__":

    session_num = 1
    label = load_subject(session_num=session_num, subj_num=1)
    for subj in range(1,16):
        pth_path =  os.path.join(Data_root, f"{session_num}", f"subject{subj}.pth")
        

        if not os.path.exists(pth_path):
            print(f"缺失 -> 正在生成：{pth_path}")
            single_subject_dataset(session_num, subj)
        else:
            lbl = load_subject(session_num, subj)
            if torch.equal(torch.tensor(ref_label), torch.tensor(lbl)):
                print(f"subject {subj} 标签与 reference 一致。")





