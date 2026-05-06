import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.optim import RAdam
from torch.nn import functional as F
import os, random
import math
from Main_model import *
from torch.utils.data import Dataset, DataLoader
from itertools import cycle
from metrics import *
import glob


# 设置随机数种子
def seed_torch(seed=12):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # 关闭自动选择最快算法的选项
    torch.backends.cudnn.deterministic = True # 让 CuDNN 以确定性的方式执行
seed_torch()
from data_input import getloader, SEED_dataset_train

# 整个训练脚本产生的结果都将存入这个脚本中，模型，log等等
def cre_prolog():
    # 获取当前脚本的绝对路径  
    current_script_path = os.path.abspath(__file__)  
    # 获取当前脚本的所在目录  
    parent_dir = os.path.dirname(current_script_path)  
    # 定义要创建的Pro_log目录的路径
    pro_log_dir_path = os.path.join(parent_dir, 'Pro_log')  
      
    # 检查Pro_log目录是否存在，如果不存在则创建  
    if not os.path.exists(pro_log_dir_path):  
        os.makedirs(pro_log_dir_path)  
        print(f"Directory '{pro_log_dir_path}' created.")  

    return pro_log_dir_path


data_dir = "../../../datasets/SEED/seed_4s/"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
exp_dir = cre_prolog()
log_file = f"{exp_dir}/log.txt"

# 迁移Encode


def train_subject(num_subj=1,session_num=1,batch_size = 32,lr = 0.001,epochs = 240,T_max = 40, drop_rate = 0,):

    net = model(feature_dim=5, hidden_dim=5, source_num=14, classs_num=3).to(device)

    

    ds = SEED_dataset_train(subj_test=num_subj, session_num=session_num)
    dataloader_source = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle = True, 
            num_workers=0, 
            drop_last=False,
        )
    dataloader_target = getloader(subj_test=num_subj, session_num=session_num, batch_size=batch_size , is_drop_last=False, is_shuffle=False, is_train=False)


    optimizer = optim.Adam(net.parameters(), lr=lr)# 0.0001 bs=128, weight_decay=0.0001



    best_acc =0
    best_epoch = 0

    len_dataloader = min(len(dataloader_source), len(dataloader_target))

    freeze_epochs = 40   # 例如前 10 个 epoch 冻结 encoder

    for epoch in range(epochs):
        tra_reconloss = 0.0
        tra_klloss = 0.0
        tra_mmdloss = 0.0
        tra_contrastloss = 0.0
        tra_classloss = 0.0


        data_source_iter = iter(dataloader_source)
        data_target_iter = cycle(dataloader_target) 

        
        for i in range(len_dataloader):
            data_samples_s, labels_s,subj_s = next(data_source_iter)
            data_samples_t, labels_t,subj_t= next(data_target_iter)
            data_samples_s, labels_s,subj_s = data_samples_s.to(device), labels_s.to(device), subj_s.to(device)
            data_samples_t, labels_t,subj_t = data_samples_t.to(device), labels_t.to(device), subj_t.to(device)

            net.train()

            reconloss,klloss,mmdloss,contrastloss,classloss,logits = net(data_samples_s, data_samples_t, labels_s)
            
            tra_reconloss += reconloss.item()
            tra_klloss += klloss.item()
            tra_mmdloss += mmdloss.item()
            tra_contrastloss += contrastloss.item()
            tra_classloss += classloss.item()

            loss = 0.001*reconloss + 0.052 * contrastloss + 0.1*mmdloss + 0.0012 * klloss+classloss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


            # ---------------------- 测试分类准确率 ----------------------
            net.eval()
            correct = 0
            total = 0

            with torch.no_grad():
                for data_t, label_t, subj_t in dataloader_target:
                    data_t, label_t = data_t.to(device), label_t.to(device)

                    logits = net.predict_class(data_t)    # 分类预测
                    pred = logits.argmax(dim=1)

                    correct += (pred == label_t).sum().item()
                    total += label_t.size(0)

            acc_test = correct / total
            # 保存最好主模型
            if acc_test > best_acc:
                        # 删除该受试者之前的最佳模型文件，只保留最新最好的
                old_model_pattern = os.path.join(exp_dir, f"best_ACC_subj{num_subj}_session{session_num}*.pth")
                for old_file in glob.glob(old_model_pattern):
                    try:
                        os.remove(old_file)
                        print(f"Removed old model: {old_file}")
                    except Exception as e:
                        print(f"Error removing {old_file}: {e}")

                best_acc = acc_test
                best_epoch = epoch + 1
                best_model_path = os.path.join(exp_dir, f"best_ACC_subj{num_subj}_session{session_num}.pth")
                torch.save(net.state_dict(), best_model_path)          

            print(f'\n Epoch {epoch} tes_acc={acc_test:.6f}, best_acc={best_acc:.6f}, best_epoch: {best_epoch} ')
            with open(log_file, 'a') as file:  
                line_to_write = f'Epoch {epoch} tes_acc={acc_test:.6f}, best_acc={best_acc:.6f}, best_epoch: {best_epoch} \n'  
                file.write(line_to_write) 

        avg_reconloss_train = tra_reconloss / len_dataloader
        avg_contrastloss_train = tra_contrastloss / len_dataloader
        avg_mmdloss_train = tra_mmdloss / len_dataloader
        avg_klloss_train = tra_klloss / len_dataloader
        avg_classloss_train = tra_classloss / len_dataloader



        if best_acc > 0.9999:
            break
    return best_acc, best_epoch

if __name__ == '__main__':

    # 超参数设置
    temperature = 0.1
    batch_size = 128 # 64
    lr = 0.0025# 5/6/7/8/9
    epoch = 300
    T_max = 18
    drop_rate = 0
  
    # 开始训练
    best_ACC = []
    for i in range(1, 16):
        print(f'------------------start subect:{i}--------------------- ')
        with open(log_file, 'a') as file:  
            file.write(f'\n---------------------------------------------------------------------start subect:{i}---------------------------------------------------------------------\n ')
        best_acc, best_epoch = train_subject(num_subj=i, session_num=1, batch_size=batch_size, lr=lr, epochs=epoch, T_max=T_max, drop_rate=drop_rate,)

        best_ACC.append(best_acc)

    result_lines = []
    for idx, acc in enumerate(best_ACC, 1):
        result_lines.append(f'subject{idx} ACC:{acc:.6f}\n')

    mean_acc = np.mean(best_ACC)
    std_acc  = np.std(best_ACC, ddof=0)
    result_lines.append(f'mean_ACC:{mean_acc:.6f}  std:{std_acc:.6f}')

    result_str = ''.join(result_lines)
    with open(log_file, 'a') as f:
        f.write(result_str)
    print(result_str)