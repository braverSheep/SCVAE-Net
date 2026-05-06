import numpy as np
import torch
import os
import scipy
from torch.utils.data import Dataset, DataLoader
import random
from scipy.ndimage import zoom

SEED_data_dir = "D:/Domian/SEED"
Data_root = os.path.join(SEED_data_dir, "dataset_seed")   # 生成的 .pth 存放处


seesion1_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
seesion2_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
seesion3_label = [1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
labels = [seesion1_label, seesion2_label, seesion3_label]


class SEED_dataset_all(Dataset):
    """
    加载 15 个被试所有数据
    - source domain: 14 人（有标签）
    - target domain: 1 人（无标签）
    """
    def __init__(self, subj_test, session_num):
        super(SEED_dataset_all, self).__init__()

        self.samples = []
        self.labels = []
        self.domain_ids = []   # 0=source, 1=target
        self.subj_ids = []     # 0~13 source, 14 target

        src_idx = 0

        for subj_num in range(1, 16):
            path = os.path.join(
                Data_root, f"{session_num}", f"subject{subj_num}.pth"
            )
            dataset_dict = torch.load(path)

            data = dataset_dict['data']
            label = dataset_dict['labels']

            # ---------- Target Domain ----------
            if subj_num == subj_test:
                for x in data:
                    self.samples.append(x)
                    self.labels.append(-100)          # 无标签
                    self.domain_ids.append(1)       # target
                    self.subj_ids.append(src_idx)        # target id

            # ---------- Source Domain ----------
            else:
                for x, y in zip(data, label):
                    self.samples.append(x)
                    self.labels.append(y)
                    self.domain_ids.append(0)       # source
                    self.subj_ids.append(src_idx)

            src_idx += 1   # source 被试编号 +1

        print(f"[Dataset-All] Total samples: {len(self.samples)}")
        print(f"  Source subjects: 14 | Target subject: {subj_test}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return (
            self.samples[index],
            self.labels[index],
            self.domain_ids[index],
            self.subj_ids[index],
        )


#定义训练数据集（14 subject）
class  SEED_dataset_train(Dataset):
    def __init__(self, subj_test, session_num):
        super(SEED_dataset_train, self).__init__()

        self.subj_test = subj_test
        self.session_num = session_num
        self.sample_lists = [[] for i in range(14)]
        self.sample_label_lists = [[] for i in range(14)]
        self.sample_list = []
        self.sample_label_list = []
        self.subj_id_list = []          # 每个样本对应的 0~13 编号
        # 记录“被试编号 → 在 14 人里的索引”


        i = 0
        for subj_num in range(1, 16):
            
            if subj_num == subj_test: 
                continue
            idx = i
            i = i + 1
                
            path = os.path.join(Data_root, f"{session_num}", f"subject{subj_num}.pth")
            dataset_dict = torch.load(path)

            data = dataset_dict['data']
            labels = dataset_dict['labels']
            self.sample_lists[i-1] = dataset_dict['data'] # 共享相同的引用。
            self.sample_label_lists[i-1] = dataset_dict['labels']
            # 关键：把当前人的编号重复 len(data) 次
            self.subj_id_list.extend([idx] * len(data))

        for i in range(14):
            self.sample_list.extend(self.sample_lists[i])
            self.sample_label_list.extend(self.sample_label_lists[i])
            
        print(len(self.sample_label_list))

    def __len__(self, ):

        return len(self.sample_list)

    def __getitem__(self, index):
        
        return self.sample_list[index], self.sample_label_list[index],self.subj_id_list[index] 





# 定义测试数据集（1 subject）
class  SEED_dataset_test(Dataset):
    def __init__(self, subj_test, session_num):
        super(SEED_dataset_test, self).__init__()

        self.subj_test = subj_test
        self.session_num = session_num
        self.sample_lists = []
        self.sample_label_list = []
        path = os.path.join(Data_root, f"{session_num}", f"subject{subj_test}.pth")
        dataset_dict = torch.load(path)
        self.sample_lists = dataset_dict['data'] 
        self.sample_label_list = dataset_dict['labels']
        self.subj_id_list = [0] * len(self.sample_label_list)

    def __len__(self, ):
        return len(self.sample_lists)
                                  
    def __getitem__(self, index):
        return self.sample_lists[index], self.sample_label_list[index],self.subj_id_list[index]


def getloader(subj_test=1, session_num=1, batch_size=8, is_drop_last=False, is_shuffle=True, is_train=True):
    if is_train:
        gen_dataset = SEED_dataset_train(subj_test=subj_test, session_num=session_num)
        for subj_idx, (data, label) in enumerate(gen_dataset.iter_subj()):
            # data  : 该人全部脑电样本（list 或 tensor）
            # label : 对应标签
            print(f'Person {subj_idx}: {len(label)} samples')

    else:
        gen_dataset = SEED_dataset_test(subj_test=subj_test, session_num=session_num)

    return DataLoader(
            gen_dataset,
            batch_size=batch_size,
            shuffle = is_shuffle, 
            num_workers=0, 
            drop_last=is_drop_last,
        )


def getloader_all(subj_test=1,session_num=1,batch_size=32,is_shuffle=True,is_drop_last=False,):
    dataset = SEED_dataset_all(subj_test=subj_test,session_num=session_num)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_shuffle,
        num_workers=0,
        drop_last=is_drop_last
    )

 

if __name__== "__main__":

    dataloader_train = getloader(subj_test=2, session_num=2, batch_size=32, is_drop_last=False, is_shuffle=True, is_train=True)
    dataloader_test = getloader(subj_test=2, session_num=1, batch_size=32, is_drop_last=False, is_shuffle=True, is_train=False)

    for step, (data_samples, labels) in enumerate(dataloader_train):
        batch_data = data_samples           # -> [14*batch_size, feat_dim]
        batch_labels = labels                      # -> [14*batch_size]
        print(data_samples[0].shape, step)
        print(batch_data.shape)
        # print(labels)

    print("test")

