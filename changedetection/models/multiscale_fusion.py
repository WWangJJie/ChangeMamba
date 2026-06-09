import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class MultiScaleSelectiveFusion(nn.Module):
    """
    方向2: 多尺度选择性融合模块
    在不同尺度上进行选择性融合，然后融合多尺度结果
    """
    def __init__(self, channels, scales=[1, 2, 4]):
        """
        scales: 多尺度的膨胀率列表，如[1, 2, 4]表示3种不同感受野
        """
        super().__init__()
        self.channels = channels
        self.scales = scales
        
        # 每个尺度的特征提取器
        self.scale_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=3, padding=d, dilation=d),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            )
            for d in scales
        ])
        
        # 每个尺度的选择性权重生成器
        self.scale_selectors = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, channels // 4, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(channels // 4, 1, kernel_size=1),
            )
            for _ in scales
        ])
        
        # 尺度间交互的注意力
        self.cross_scale_attention = nn.Sequential(
            nn.Conv2d(channels * len(scales), channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, len(scales), kernel_size=1),
            nn.Softmax(dim=1),
        )
        
        # 差异感知的空间注意力
        self.diff_aware_attention = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 多尺度融合器
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * len(scales), channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        多尺度选择性融合
        """
        B, C, H, W = pre_feat.shape
        
        multi_scale_outputs = []
        scale_weights_list = []
        
        for extractor, selector in zip(self.scale_extractors, self.scale_selectors):
            # 拼接双时相特征
            concat_feat = torch.cat([pre_feat, post_feat], dim=1)
            
            # 多尺度特征提取
            scale_feat = extractor(concat_feat)
            
            # 计算该尺度的选择权重
            scale_weight = selector(scale_feat)  # [B, 1, 1, 1]
            scale_weights_list.append(scale_weight)
            
            # 差异感知的空间调制
            diff = torch.abs(pre_feat - post_feat)
            spatial_attn = self.diff_aware_attention(torch.cat([pre_feat, post_feat], dim=1))
            
            # 应用选择性和空间注意力
            weighted_feat = scale_feat * scale_weight.view(B, 1, 1, 1) * spatial_attn
            multi_scale_outputs.append(weighted_feat)
        
        # 尺度间注意力融合
        concat_multi_scale = torch.cat(multi_scale_outputs, dim=1)
        cross_scale_attn = self.cross_scale_attention(concat_multi_scale)  # [B, num_scales, H, W]
        
        # 加权融合多尺度结果
        fused = torch.zeros_like(pre_feat)
        for i, scale_out in enumerate(multi_scale_outputs):
            fused += scale_out * cross_scale_attn[:, i:i+1]
        
        # 最终卷积融合
        out = self.fusion_conv(concat_multi_scale)
        
        return out


class CascadeMultiScaleFusion(nn.Module):
    """
    方向2: 逐级多尺度选择性融合 (从粗到细)
    """
    def __init__(self, channels, levels=3):
        super().__init__()
        self.channels = channels
        self.levels = levels
        
        # 多尺度提取器 (通过下采样创建不同尺度)
        self.scale_blocks = nn.ModuleList()
        for level in range(levels):
            scale_factor = 2 ** level
            self.scale_blocks.append(
                nn.Sequential(
                    nn.AvgPool2d(kernel_size=scale_factor, stride=scale_factor),
                    nn.Conv2d(channels * 2, channels, kernel_size=1),
                    nn.Upsample(size=(H, W), mode='bilinear', align_corners=False) if scale_factor > 1 else nn.Identity(),
                ) if level > 0 else
                nn.Conv2d(channels * 2, channels, kernel_size=1)
            )
        
        # 跨尺度选择性机制
        self.cross_scale_selector = nn.Sequential(
            nn.Conv2d(channels * levels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, levels, kernel_size=1),
            nn.Softmax(dim=1),
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * levels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        级联多尺度融合
        """
        B, C, H, W = pre_feat.shape
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        multi_level_features = []
        
        for level, block in enumerate(self.scale_blocks):
            if level == 0:
                # 原始尺度
                feat = block(concat_feat)
            else:
                # 下采样后的尺度
                scale_factor = 2 ** level
                # 对原始特征下采样
                downsampled_pre = F.avg_pool2d(pre_feat, kernel_size=scale_factor, stride=scale_factor)
                downsampled_post = F.avg_pool2d(post_feat, kernel_size=scale_factor, stride=scale_factor)
                concat_downsampled = torch.cat([downsampled_pre, downsampled_post], dim=1)
                feat = block(concat_downsampled)
                # 上采样回原始尺寸
                feat = F.interpolate(feat, size=(H, W), mode='bilinear', align_corners=False)
            
            multi_level_features.append(feat)
        
        # 跨尺度选择权重
        concat_levels = torch.cat(multi_level_features, dim=1)
        cross_scale_weights = self.cross_scale_selector(concat_levels)  # [B, levels, H, W]
        
        # 加权融合
        fused = torch.zeros_like(pre_feat)
        for i, level_feat in enumerate(multi_level_features):
            fused += level_feat * cross_scale_weights[:, i:i+1]
        
        # 最终融合
        out = self.fusion(concat_levels)
        
        return out


class AdaptiveScaleSelectionFusion(nn.Module):
    """
    方向2: 自适应尺度选择融合 (基于输入动态决定融合尺度)
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 尺度决策器: 根据输入特征决定最佳尺度组合
        self.scale_decider = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, 3, kernel_size=1),  # 3种尺度选择
            nn.Softmax(dim=1),
        )
        
        # 不同尺度的特征提取器
        self.scale1_extractor = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )  # 细尺度 - 局部细节
        
        self.scale2_extractor = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(channels),
        )  # 中尺度 - 区域上下文
        
        self.scale3_extractor = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm2d(channels),
        )  # 粗尺度 - 全局语义
        
        # 自适应融合
        self.adaptive_fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
    def forward(self, pre_feat, post_feat):
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        # 动态决定尺度权重
        scale_weights = self.scale_decider(concat_feat)  # [B, 3, 1, 1]
        
        # 三种尺度的特征提取
        feat1 = self.scale1_extractor(concat_feat)  # 细尺度
        feat2 = self.scale2_extractor(concat_feat)  # 中尺度
        feat3 = self.scale3_extractor(concat_feat)  # 粗尺度
        
        # 根据权重自适应融合
        w1, w2, w3 = scale_weights[:, 0:1], scale_weights[:, 1:2], scale_weights[:, 2:3]
        fused = w1 * feat1 + w2 * feat2 + w3 * feat3
        
        # 差异增强
        diff = torch.abs(pre_feat - post_feat)
        enhanced = fused + diff * 0.5
        
        return enhanced
