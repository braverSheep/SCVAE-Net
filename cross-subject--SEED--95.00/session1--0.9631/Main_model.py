import numpy as np
import torch
import os
from torch import nn
import scipy
from torch.utils.data import Dataset, DataLoader
import random
from scipy.ndimage import zoom
import bisect
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import RAdam
from itertools import cycle
# from pre_model import *
# from pre_train import *
from torch.nn import init
from metrics import *
from utils import *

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



# 重构损失
def reconstruction_loss(x, x_recon):
    return F.l1_loss(x_recon, x)


# 有监督对比损失
class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss



class SE_Block(nn.Module):
    """Squeeze-and-Excitation 通道注意力模块"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, T = x.size()
        y = self.avg_pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1)
        return x * y.expand_as(x)



# VAE
class autocoder(nn.Module):
    """
    True VAE:
    Encoder: Conv → SE → Conv → flatten → μ & logσ²
    Decoder: Linear → reshape → Conv
    """
    def __init__(self, in_channels=62, latent_dim=512):  # ★ 从 256 改为 512
        super().__init__()

        self.in_channels = in_channels
        self.time_len = 5            # [B, 62, 5]
        self.latent_dim = latent_dim

        # -------- Encoder --------
        self.conv1 = nn.Conv1d(in_channels, 128, kernel_size=1)#[B,128,5]
        self.se1 = SE_Block(128, reduction=8)                   #[B,128,5]
        self.conv2 = nn.Conv1d(128, 128, kernel_size=1)         #[B,128,5]
        self.relu = nn.ReLU(inplace=True)

        encoder_out_dim = 128 * self.time_len  # 640

        self.fc_mu = nn.Linear(encoder_out_dim, latent_dim)      ##[B,512]
        self.fc_logvar = nn.Linear(encoder_out_dim, latent_dim)  ##[B,512]

        # -------- Decoder --------
        self.fc_decoder = nn.Linear(latent_dim, encoder_out_dim) #[B,640]
        self.decoder = nn.Conv1d(128, in_channels, kernel_size=1)


    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std       # [B, latent_dim]


    def forward(self, x):
        """
        x: [B, 62, 5]
        return:
            z: latent vector for cls/MMD
            x_rec: reconstructed output
            mu, logvar: VAE parameters
        """
        B = x.size(0)

        # ----------- Encoder ------------
        h = self.relu(self.conv1(x))        # [B,128,5]
        h = h + self.se1(h)
        h = self.relu(self.conv2(h))        # [B,128,5]

        h_flat = h.view(B, -1)              # [B, 128*5 = 640]

        mu = self.fc_mu(h_flat)             # [B, 512]
        logvar = self.fc_logvar(h_flat)     # [B, 512]
        z = self.reparameterize(mu, logvar) # [B, 512]

        # ----------- Decoder ------------
        dec_h = self.fc_decoder(z)          # [B, 128*5]
        dec_h = dec_h.view(B, 128, self.time_len)

        x_rec = self.decoder(dec_h)         # [B,62,5]

        return z, x_rec, mu, logvar




# 迁移自动编码器+分类（去掉对比loss，MMD改为目标域vs每个源域）
class model(nn.Module):
    def __init__(self, feature_dim=5, hidden_dim=5, source_num=14, classs_num=3):
        super(model, self).__init__()

        self.autocoder = autocoder(62, 256)
        
        self.supcon = SupConLoss()


        self.mmd_loss = MMDLoss(kernel_type='rbf',
                                kernel_mul=2.0,
                                kernel_num=5,
                                fix_sigma=None)

        self.feature_extractor1 = nn.Sequential(
            nn.Linear(256, 128),          # 第一层线性层
            # nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)

        )

        self.feature_extractor2 = nn.Sequential(
            nn.Linear(256, 128),          # 第一层线性层
            # nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)

        )
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(256, 256), 
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, classs_num)
        )       


    #分类预测准确率
    def predict_class(self, x):
        z,x_rec,mu,logvar= self.autocoder(x)        # z: [B,256,5]
        logits = self.classifier(mu)
        return logits

    def extract_feature(self, x):
        """
        用于 t-SNE / 测试阶段
        """
        z, x_rec, mu, logvar = self.autocoder(x)
        return mu   # 或者 return torch.cat([mu, torch.exp(0.5 * logvar)], dim=1)


    def forward(self, data_source, data_target, label_source=None):
        if self.training:

            z_s,x_s,mu_s,logvar_s = self.autocoder(data_source)      # [B,256,5]
            z_t,x_t,mu_t,logvar_t = self.autocoder(data_target)      # [B,256,5]

            # ------------- Reconstruction Loss -------------
            reconloss = reconstruction_loss(data_source, x_s) + reconstruction_loss(data_target, x_t)

            # ------------- KL Loss -------------
            kl_s = 0.5 * torch.mean(torch.sum(mu_s.pow(2) + logvar_s.exp() - logvar_s - 1, dim=1))
            kl_t = 0.5 * torch.mean(torch.sum(mu_t.pow(2) + logvar_t.exp() - logvar_t - 1, dim=1))
            klloss = kl_s + kl_t


            # -------------分类Loss -------------
            logits = self.classifier(mu_s) 
            classloss = F.cross_entropy(logits, label_source)

            # -------------mmd Loss -------------
            mmdloss = self.mmd_loss(mu_s, mu_t)

            # -------------多视图对比Loss -------------

            mu1_s = self.feature_extractor1(mu_s)
            mu2_s = self.feature_extractor2(mu_s)
            features = torch.stack([mu1_s, mu2_s], dim=1)
            contrastloss = self.supcon(features, labels=label_source)


            return reconloss,klloss,mmdloss,contrastloss,classloss,logits

        #测试 / 推理阶段 
        else:
            z_t,x_t,mu_t,logvar_t = self.autocoder(data_target)      # [B,256,5]
            logits = self.classifier(mu_t)
            return logits

