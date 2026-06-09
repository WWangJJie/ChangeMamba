"""
选择性融合模块的集成改进方案
方向1: 注意力引导的选择性机制 (增强判别能力)
方向2: 多尺度选择性融合 (捕获不同尺度变化)
方向3: 上下文感知的交互 (利用邻域信息)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntegratedSelectiveFusion(nn.Module):
    """
    整合三个改进方向的综合选择性融合模块
    """
    def __init__(self, channels, num_classes=3, scales=[1, 2, 4], num_iterations=2):
        super().__init__()
        self.channels = channels
        
        # ===== 方向1: 显式类别判别的选择性机制 =====
        self.spatial_classifier = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, num_classes, kernel_size=1),  # 3类: 变化、背景、噪声
        )
        
        # ===== 方向2: 多尺度特征提取 =====
        self.scale_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels * 2, channels, kernel_size=3, padding=d, dilation=d),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            )
            for d in scales
        ])
        
        # 多尺度融合权重
        self.scale_fusion_weights = nn.Sequential(
            nn.Conv2d(channels * len(scales), channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, len(scales), kernel_size=1),
            nn.Softmax(dim=1),
        )
        
        # ===== 方向3: 上下文感知模块 =====
        # 大卷积核捕获邻域信息
        self.context_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
        # 上下文选择性调制
        self.context_selective = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 递归上下文精炼
        self.num_iterations = num_iterations
        self.context_refiner = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
        # ===== 融合层 =====
        self.final_fusion = nn.Sequential(
            nn.Conv2d(channels * 4, 128, kernel_size=1),  # 输出固定为128通道，与原模型一致
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        综合选择性融合
        """
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        diff_feat = torch.abs(pre_feat - post_feat)
        
        # ========== 方向1: 类别判别 ==========
        class_logits = self.spatial_classifier(diff_feat)  # [B, 3, H, W]
        class_prob = F.softmax(class_logits, dim=1)
        
        # 变化/背景/噪声的保留权重
        retention_weight = class_prob[:, 0:1] + 0.5 * class_prob[:, 1:2] + 0.1 * class_prob[:, 2:3]
        
        # ========== 方向2: 多尺度融合 ==========
        multi_scale_features = []
        for extractor in self.scale_extractors:
            scale_feat = extractor(concat_feat)
            multi_scale_features.append(scale_feat)
        
        concat_scales = torch.cat(multi_scale_features, dim=1)
        scale_weights = self.scale_fusion_weights(concat_scales)  # [B, num_scales, H, W]
        
        multi_scale_fused = torch.zeros_like(pre_feat)
        for i, scale_feat in enumerate(multi_scale_features):
            multi_scale_fused += scale_feat * scale_weights[:, i:i+1]
        
        # ========== 方向3: 上下文感知 ==========
        # 初始上下文
        context_feat = self.context_conv(concat_feat)
        
        # 上下文选择性调制
        context_enhanced = torch.cat([diff_feat, context_feat], dim=1)
        context_selective = self.context_selective(context_enhanced)
        context_fused = context_feat * context_selective
        
        # 递归精炼上下文
        refined_context = context_feat.clone()
        for _ in range(self.num_iterations):
            refined_context = self.context_refiner(
                torch.cat([refined_context, pre_feat, post_feat], dim=1)
            )
        
        # ========== 综合融合 ==========
        # 差异特征 (受方向1调制)
        diff_guided = diff_feat * retention_weight
        
        # 融合所有增强的特征
        combined = torch.cat([
            diff_guided,          # 方向1调制的差异
            multi_scale_fused,    # 方向2多尺度
            context_fused,        # 方向3上下文
            refined_context,      # 方向3精炼上下文
        ], dim=1)
        
        # 最终融合
        out = self.final_fusion(combined)
        
        # 辅助输出: 类别预测用于监督
        return out, class_logits


class ImprovedChangeDecoder(nn.Module):
    """
    使用集成选择性融合模块的改进解码器
    可以直接替换原有的 ChangeDecoder
    """
    def __init__(self, encoder_dims, channel_first, norm_layer, ssm_act_layer, mlp_act_layer, 
                 use_integrated_fusion=True, **kwargs):
        super().__init__()
        
        self.channel_first = channel_first
        self.use_integrated_fusion = use_integrated_fusion
        
        # 使用集成选择性融合模块
        if use_integrated_fusion:
            self.fusion_block = IntegratedSelectiveFusion(
                channels=encoder_dims[-1],
                num_classes=3,
                scales=[1, 2, 4],
                num_iterations=2
            )
        else:
            # 回退到简单融合
            self.fusion_block = nn.Sequential(
                nn.Conv2d(encoder_dims[-1] * 2, encoder_dims[-1], kernel_size=1),
            )
        
        # 解码头
        self.decoder_head = nn.Sequential(
            nn.Conv2d(encoder_dims[-1], 128, kernel_size=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        
    def forward(self, pre_features, post_features):
        pre_feat_4 = pre_features[-1]
        post_feat_4 = post_features[-1]
        
        if self.use_integrated_fusion:
            fused_feat, class_logits = self.fusion_block(pre_feat_4, post_feat_4)
        else:
            concat_feat = torch.cat([pre_feat_4, post_feat_4], dim=1)
            fused_feat = self.fusion_block(concat_feat)
            class_logits = None
        
        output = self.decoder_head(fused_feat)
        
        return output, class_logits


# ========== 使用示例 ==========
def example_usage():
    """
    如何在 ChangeMambaBDA 中使用改进的选择性融合模块
    """
    # 原始代码:
    # from changedetection.models.ChangeDecoder import ChangeDecoder
    
    # 改进后可以:
    # from changedetection.models.selective_fusion_improved import ImprovedSelectiveFusionBlock
    # from changedetection.models.multiscale_fusion import MultiScaleSelectiveFusion
    # from changedetection.models.context_aware_fusion import ContextAwareSelectiveFusion
    # from changedetection.models.integrated_fusion import IntegratedSelectiveFusion
    
    # 使用方式1: 直接替换 ChangeDecoder 中的融合方式
    # 在 ChangeDecoder.__init__ 中:
    # self.st_block_41 = ImprovedSelectiveFusionBlock(channels=encoder_dims[-1])
    # 
    # 在 ChangeDecoder.forward 中:
    # p41, class_logits = self.st_block_41(pre_feat_4, post_feat_4)
    
    # 使用方式2: 使用集成的选择性融合模块
    # self.fusion_module = IntegratedSelectiveFusion(channels=encoder_dims[-1])
    # fused, class_logits = self.fusion_module(pre_feat_4, post_feat_4)
    
    # 辅助损失: 可以用 class_logits 计算辅助损失
    # if class_logits is not None:
    #     aux_loss = F.cross_entropy(class_logits, change_labels)
    
    pass


if __name__ == "__main__":
    # 测试集成模块
    B, C, H, W = 2, 128, 64, 64
    pre_feat = torch.randn(B, C, H, W)
    post_feat = torch.randn(B, C, H, W)
    
    model = IntegratedSelectiveFusion(channels=C)
    out, class_logits = model(pre_feat, post_feat)
    
    print(f"输入: {pre_feat.shape}")
    print(f"输出: {out.shape}")
    print(f"类别预测: {class_logits.shape}")  # [B, 3, H, W]
