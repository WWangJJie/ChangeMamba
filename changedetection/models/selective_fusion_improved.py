import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AttentionGuidedSelectiveFusion(nn.Module):
    """
    方向1: 增强选择性机制的判别能力
    引入注意力引导的选择性融合模块，对每个位置进行"变化/背景/噪声"的显式判别
    """
    def __init__(self, channels, num_classes=3):
        super().__init__()
        self.channels = channels
        self.num_classes = num_classes  # 3: 变化、背景、噪声
        
        # 差异特征提取器
        self.diff_extractor = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        
        # 空间注意力，用于判断每个像素位置的类别
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, 3, kernel_size=1),  # 3类: 变化、背景、噪声
        )
        
        # 通道注意力，用于特征重校准
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 选择性状态空间的权重生成器
        self.ssm_weight_generator = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, pre_feat, post_feat):
        """
        输入: 双时相特征 [B, C, H, W]
        输出: 融合后的特征 [B, C, H, W]
        """
        # 1. 提取差异特征
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        diff_feat = self.diff_extractor(concat_feat)
        
        # 2. 计算每个位置的类别注意力 (变化/背景/噪声)
        class_attn = self.spatial_attention(diff_feat)  # [B, 3, H, W]
        class_prob = F.softmax(class_attn, dim=1)  # 归一化为概率
        
        # 3. 通道注意力校准
        channel_attn = self.channel_attention(diff_feat)  # [B, C, H, W]
        
        # 4. 生成SSM选择性权重
        ssm_weight = self.ssm_weight_generator(diff_feat)  # [B, C, H, W]
        
        # 5. 实现选择性机制: 根据类别决定保留/抑制
        # 类别0=变化(保留), 类别1=背景(中等抑制), 类别2=噪声(强抑制)
        retention_weight = class_prob[:, 0:1] + 0.5 * class_prob[:, 1:2] + 0.1 * class_prob[:, 2:3]
        retention_weight = retention_weight * channel_attn  # 结合通道注意力
        
        # 6. 选择性融合: 拼接+差分 -> 选择性加权
        concat_fused = torch.cat([pre_feat, post_feat], dim=1)
        diff_fused = torch.abs(pre_feat - post_feat)
        
        # 加权融合
        fused = concat_fused * retention_weight + diff_fused * (1 - retention_weight) * ssm_weight
        
        return fused


class SelectiveSSMModule(nn.Module):
    """
    方向1改进: 选择性状态空间模块，带显式类别判别
    """
    def __init__(self, channels, d_state=16):
        super().__init__()
        self.channels = channels
        self.d_state = d_state
        
        # 投影层
        self.in_proj = nn.Conv2d(channels * 2, channels * 2, kernel_size=1)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)
        
        # 选择性参数生成器 (核心改进)
        self.selector = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels * 3, kernel_size=1),  # 生成 Δ, B, C 的选择权重
        )
        
        # 类别判别器
        self.class_discriminator = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 3, kernel_size=1),  # 3类判别
        )
        
    def forward(self, pre_feat, post_feat):
        """
        带选择性判别的SSM融合
        """
        # 拼接双时相特征
        x = torch.cat([pre_feat, post_feat], dim=1)
        B, C2, H, W = x.shape
        C = C2 // 2
        
        # 投影
        x = self.in_proj(x)
        x1, x2 = x.chunk(2, dim=1)
        
        # 生成选择性参数
        sel_weights = self.selector(x)  # [B, C*3, H, W]
        delta, B_param, C_param = sel_weights.split([C, C, C], dim=1)
        
        # 强制选择性约束 (sigmoid使参数在0-1之间，实现选择性)
        delta = F.softplus(delta)  # Δ > 0
        B_param = torch.sigmoid(B_param)  # B ∈ (0,1)
        C_param = torch.sigmoid(C_param)  # C ∈ (0,1)
        
        # 类别判别 (辅助监督)
        class_logits = self.class_discriminator(x1 - x2)
        
        # 选择性状态更新
        # 简化版: y = selective * x1 + (1-selective) * x2
        selective_weight = delta / (delta + 1)  # 选择性权重
        y = selective_weight * x1 + (1 - selective_weight) * x2
        
        # 应用B,C参数调制
        y = y * (B_param + C_param) / 2
        
        # 输出投影
        y = self.out_proj(y)
        
        return y, class_logits


class ImprovedSelectiveFusionBlock(nn.Module):
    """
    方向1: 整合选择性判别能力的融合模块
    """
    def __init__(self, channels, drop_path=0.1):
        super().__init__()
        self.channels = channels
        
        # 核心改进: 显式类别感知的选择性融合
        self.attention_fusion = AttentionGuidedSelectiveFusion(channels)
        self.ssm_selective = SelectiveSSMModule(channels)
        
        # 轻量级FFN
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.GELU(),
            nn.DropPath(drop_path),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
        )
        
    def forward(self, pre_feat, post_feat):
        # 注意力引导的选择性融合
        attn_fused = self.attention_fusion(pre_feat, post_feat)
        
        # SSM选择性融合
        ssm_fused, class_logits = self.ssm_selective(pre_feat, post_feat)
        
        # 融合两种选择机制的结果
        fused = attn_fused + ssm_fused
        
        # FFN残差
        out = fused + self.ffn(fused)
        
        return out, class_logits
