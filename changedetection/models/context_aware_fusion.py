import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ContextAwareSelectiveFusion(nn.Module):
    """
    方向3: 上下文感知的选择性融合模块
    利用邻域信息辅助判断当前位置是否为真实变化
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 上下文建模: 使用大卷积核捕获邻域信息
        self.context_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
        # 差异特征提取
        self.diff_extractor = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
        # 上下文增强的选择性模块
        self.context_selective = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 邻域感知的空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, pre_feat, post_feat):
        """
        上下文感知的选择性融合
        """
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        # 1. 提取差异特征
        diff_feat = self.diff_extractor(concat_feat)
        
        # 2. 上下文建模 (大卷积核聚合邻域信息)
        context_feat = self.context_conv(concat_feat)
        
        # 3. 结合上下文信息生成选择性权重
        context_enhanced = torch.cat([diff_feat, context_feat], dim=1)
        selective_weight = self.context_selective(context_enhanced)
        
        # 4. 邻域感知的空间注意力
        spatial_attn = self.spatial_attention(context_feat)
        
        # 5. 选择性融合
        # 变化特征 = 原始差异 * 空间注意力
        # 上下文特征 = 上下文增强 * 选择性权重
        diff_fused = diff_feat * spatial_attn
        context_fused = context_feat * selective_weight
        
        # 最终融合
        out = diff_fused + context_fused
        
        return out


class NonLocalContextFusion(nn.Module):
    """
    方向3: 非局部上下文感知融合 (类似Non-Local的思想)
    捕获长距离依赖关系
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # Query, Key, Value 投影
        self.query = nn.Conv2d(channels, channels // 2, kernel_size=1)
        self.key = nn.Conv2d(channels, channels // 2, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        
        # 上下文增强
        self.context_enhance = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.ReLU(),
        )
        
        # 选择性调制
        self.selective_modulate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        非局部上下文感知的选择性融合
        """
        B, C, H, W = pre_feat.shape
        
        # 拼接双时相
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        # 生成Query, Key, Value
        q = self.query(concat_feat)  # [B, C/2, H, W]
        k = self.key(concat_feat)    # [B, C/2, H, W]
        v = self.value(concat_feat) # [B, C, H, W]
        
        # 计算上下文注意力图
        # 将空间维度展平用于计算注意力
        q_flat = q.view(B, -1, H * W).permute(0, 2, 1)  # [B, H*W, C/2]
        k_flat = k.view(B, -1, H * W)  # [B, C/2, H*W]
        v_flat = v.view(B, -1, H * W).permute(0, 2, 1)  # [B, H*W, C]
        
        # 注意力矩阵
        attn = torch.bmm(q_flat, k_flat)  # [B, H*W, H*W]
        attn = F.softmax(attn / (C // 2) ** 0.5, dim=-1)
        
        # 上下文聚合
        context_flat = torch.bmm(attn, v_flat)  # [B, H*W, C]
        context = context_flat.permute(0, 2, 1).view(B, C, H, W)  # [B, C, H, W]
        
        # 结合原始特征与上下文
        context_enhanced = self.context_enhance(torch.cat([concat_feat, context], dim=1))
        
        # 选择性调制
        selective = self.selective_modulate(context)
        
        # 最终融合
        out = self.fusion(torch.cat([pre_feat * selective, post_feat * selective], dim=1))
        
        return out


class GraphContextFusion(nn.Module):
    """
    方向3: 图结构上下文感知融合
    将每个像素视为图节点，利用图卷积进行上下文建模
    """
    def __init__(self, channels, k_neighbors=9):
        super().__init__()
        self.channels = channels
        self.k = k_neighbors
        
        # 边权重生成器 (判断两个像素是否应该交互)
        self.edge_generator = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=1),
        )
        
        # 节点特征更新
        self.node_updater = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
        # 选择性融合
        self.selective_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 简化图卷积 (使用1x1卷积模拟图传播)
        self.graph_propagation = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        基于图的上下文感知选择性融合
        """
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        # 简化图建模: 使用深度可分离卷积模拟K近邻交互
        # 1x1卷积 + 3x3卷积 模拟局部图传播
        local_context = self.graph_propagation(concat_feat)
        
        # 差异感知的边权重
        diff_pre = torch.abs(pre_feat - local_context)
        diff_post = torch.abs(post_feat - local_context)
        edge_weight = self.edge_generator(torch.cat([pre_feat, post_feat, diff_pre, diff_post], dim=1))
        edge_weight = torch.sigmoid(edge_weight)
        
        # 节点更新: 结合原始特征和上下文
        node_feat = self.node_updater(torch.cat([concat_feat, local_context], dim=1))
        
        # 选择性调制
        selective = self.selective_fusion(concat_feat)
        
        # 加权融合
        out = node_feat * selective + local_context * edge_weight * 0.5
        
        return out


class RecurrentContextFusion(nn.Module):
    """
    方向3: 递归上下文感知融合
    通过多轮迭代逐步精炼上下文信息
    """
    def __init__(self, channels, num_iterations=2):
        super().__init__()
        self.channels = channels
        self.num_iterations = num_iterations
        
        # 上下文精炼模块 (可共享权重)
        self.context_refiner = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        
        # 选择性记忆模块
        self.memory_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        
    def forward(self, pre_feat, post_feat):
        """
        递归精炼的上下文感知融合
        """
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        diff_feat = torch.abs(pre_feat - post_feat)
        
        # 初始化上下文
        context = diff_feat.clone()
        memory = diff_feat.clone()
        
        for _ in range(self.num_iterations):
            # 1. 精炼上下文
            refined_context = self.context_refiner(
                torch.cat([context, pre_feat, post_feat], dim=1)
            )
            
            # 2. 记忆门控 (选择性保留历史信息)
            gate = self.memory_gate(torch.cat([memory, refined_context], dim=1))
            memory = gate * memory + (1 - gate) * refined_context
            
            # 3. 更新上下文
            context = refined_context
        
        # 最终融合
        out = self.fusion(torch.cat([diff_feat, context], dim=1))
        
        return out
