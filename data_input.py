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




#定义训练数据集（14 subject）
class  SEED_dataset_train(Dataset):

    """
    Cross-session training dataset
    - 固定 subject
    - session_target_num 作为目标域
    - 其余 session 作为源域（训练集）
    """

    def __init__(self, subj_test=1, session_target_num=1):
        super(SEED_dataset_train, self).__init__()

        self.subj_test = subj_test
        self.session_target_num = session_target_num

        self.sample_list = []
        self.sample_label_list = []
        self.subj_id_list = []   # cross-session 下可统一为 0

        sessions = [1, 2, 3]

        # ===== source sessions = 除 target session 外的两个 =====
        source_sessions = [s for s in sessions if s != session_target_num]

        for session_source_num in source_sessions:
            path = os.path.join(Data_root,f"{session_source_num}",f"subject{subj_test}.pth")
            dataset_dict = torch.load(path)


            data = dataset_dict['data']
            labels = dataset_dict['labels']

            self.sample_list.extend(data)
            self.sample_label_list.extend(labels)

            # 所有样本都来自同一个 subject → subj_id 统一即可
            self.subj_id_list.extend([0] * len(data))
            
        print(len(self.sample_label_list))

    def __len__(self, ):

        return len(self.sample_list)

    def __getitem__(self, index):
        
        return self.sample_list[index], self.sample_label_list[index],self.subj_id_list[index] 





# 定义测试数据集（1 subject）
class  SEED_dataset_test(Dataset):

    """
    Cross-session / LOSO-session target dataset
    - 固定 subject
    - 只包含 target session
    """

    def __init__(self, subj_test, target_session):
        super(SEED_dataset_test, self).__init__()

        self.subj_test = subj_test
        self.target_session = target_session

        path = os.path.join(Data_root,f"{target_session}",f"subject{subj_test}.pth")

        dataset_dict = torch.load(path)

        self.sample_list = dataset_dict['data']
        self.sample_label_list = dataset_dict['labels']

        self.subj_id_list = [0] * len(self.sample_label_list)



    def __len__(self, ):
        return len(self.sample_list)
                                  
    def __getitem__(self, index):
        return self.sample_list[index], self.sample_label_list[index],self.subj_id_list[index]


def getloader(subj_test=1, session_num=1, batch_size=8, is_drop_last=False, is_shuffle=True, is_train=True):
    if is_train:
        gen_dataset = SEED_dataset_train(subj_test=subj_test, session_target_num=session_num)
        for subj_idx, (data, label) in enumerate(gen_dataset.iter_subj()):
            # data  : 该人全部脑电样本（list 或 tensor）
            # label : 对应标签
            print(f'Person {subj_idx}: {len(label)} samples')

    else:
        gen_dataset = SEED_dataset_test(subj_test=subj_test, target_session=session_num)

    return DataLoader(
            gen_dataset,
            batch_size=batch_size,
            shuffle = is_shuffle, 
            num_workers=0, 
            drop_last=is_drop_last,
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

