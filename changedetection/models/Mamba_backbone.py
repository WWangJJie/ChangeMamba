from classification.models.vmamba import VSSM, LayerNorm2d

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionAlign(nn.Module):
    """层级交叉注意力对齐模块：在编码器中实现双时相特征的动态对齐"""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = dim ** -0.5
        
        # 使用1x1卷积进行线性投影，保持空间结构
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        
    def forward(self, pre_feat, post_feat):
        """
        Args:
            pre_feat: [B, C, H, W] - 前时相特征
            post_feat: [B, C, H, W] - 后时相特征
        Returns:
            aligned_pre: 对齐后的前时相特征
            aligned_post: 对齐后的后时相特征
        """
        B, C, H, W = pre_feat.shape
        
        # 线性投影
        q = self.q_proj(pre_feat)  # query: 使用pre特征作为查询
        k = self.k_proj(post_feat)  # key: 使用post特征作为键
        v = self.v_proj(post_feat)  # value: 使用post特征作为值
        
        # 展平为序列 [B, C, H, W] -> [B, C, N] -> [B, N, C]
        q_seq = q.flatten(2).transpose(1, 2)
        k_seq = k.flatten(2).transpose(1, 2)
        v_seq = v.flatten(2).transpose(1, 2)
        
        # 计算注意力权重
        attn_weights = torch.matmul(q_seq, k_seq.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # 注意力加权求和
        aligned_seq = torch.matmul(attn_weights, v_seq)
        
        # 还原为空间特征
        aligned_pre = aligned_seq.transpose(1, 2).view(B, C, H, W)
        aligned_pre = self.out_proj(aligned_pre)
        
        return aligned_pre, post_feat


class DiffGuidedEnhancement(nn.Module):
    """差异引导的特征调制模块：基于差异图增强变化特征，抑制背景噪声"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # 差异特征提取
        self.diff_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        
        # 门控生成
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )
        
    def forward(self, pre_feat, post_feat):
        """
        Args:
            pre_feat: [B, C, H, W] - 前时相特征
            post_feat: [B, C, H, W] - 后时相特征
        Returns:
            enhanced_pre, enhanced_post: 增强后的双时相特征
        """
        # 计算差异图
        diff = torch.abs(pre_feat - post_feat)
        
        # 拼接原始特征
        concat_feat = torch.cat([pre_feat, post_feat], dim=1)
        
        # 学习差异表示
        diff_feat = self.diff_conv(concat_feat)
        
        # 生成调制门控：变化区域接近1，背景区域接近0
        gate = self.gate_conv(diff_feat)
        
        # 特征调制：变化区域增强响应，背景区域抑制冗余
        enhanced_pre = pre_feat * (1 + gate)
        enhanced_post = post_feat * (1 + gate)
        
        return enhanced_pre, enhanced_post


class Backbone_VSSM(VSSM):
    def __init__(self, out_indices=(0, 1, 2, 3), pretrained=None, norm_layer='ln2d', **kwargs):
        # norm_layer='ln'
        kwargs.update(norm_layer=norm_layer)
        super().__init__(**kwargs)
        self.channel_first = (norm_layer.lower() in ["bn", "ln2d"])
        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            ln2d=LayerNorm2d,
            bn=nn.BatchNorm2d,
        )
        norm_layer: nn.Module = _NORMLAYERS.get(norm_layer.lower(), None)        
        self.out_indices = out_indices
        for i in out_indices:
            layer = norm_layer(self.dims[i])
            layer_name = f'outnorm{i}'
            self.add_module(layer_name, layer)
        # ==============================================
        # 添加特征对齐与增强模块（在编码器的每个输出层级）
        self.align_modules = nn.ModuleList()
        self.enhance_modules = nn.ModuleList()
        for i in out_indices:
            self.align_modules.append(CrossAttentionAlign(dim=self.dims[i]))
            self.enhance_modules.append(DiffGuidedEnhancement(dim=self.dims[i]))
        # =====================================================
        del self.classifier
        self.load_pretrained(pretrained)
    
    def load_pretrained(self, ckpt=None, key="model"):
        if ckpt is None:
            return
        
        try:
            _ckpt = torch.load(open(ckpt, "rb"), map_location=torch.device("cpu"))
            print(f"Successfully load ckpt {ckpt}")
            incompatibleKeys = self.load_state_dict(_ckpt[key], strict=False)
            print(incompatibleKeys)        
        except Exception as e:
            print(f"Failed loading checkpoint form {ckpt}: {e}")
    
    def forward(self, x):
        def layer_forward(l, x):
            x = l.blocks(x)
            y = l.downsample(x)
            return x, y

        x = self.patch_embed(x)
        outs = []
        for i, layer in enumerate(self.layers):
            o, x = layer_forward(layer, x) # (B, H, W, C)
            if i in self.out_indices:
                norm_layer = getattr(self, f'outnorm{i}')
                out = norm_layer(o)
                if not self.channel_first:
                    out = out.permute(0, 3, 1, 2).contiguous()
                outs.append(out)

        if len(self.out_indices) == 0:
            return x
        
        return outs
    # =========================================================
    def forward_with_alignment(self, pre_x, post_x):
        """
        在编码器中进行双时相特征的对齐和增强
        Args:
            pre_x: [B, C, H, W] - 前时相图像
            post_x: [B, C, H, W] - 后时相图像
        Returns:
            pre_outs: 对齐增强后的前时相特征列表
            post_outs: 对齐增强后的后时相特征列表
        """
        def layer_forward(l, x):
            x = l.blocks(x)
            y = l.downsample(x)
            return x, y

        # 分别提取双时相特征
        pre_x = self.patch_embed(pre_x)
        post_x = self.patch_embed(post_x)
        
        pre_outs = []
        post_outs = []
        idx = 0
        
        for i, layer in enumerate(self.layers):
            # 提取前时相特征
            pre_o, pre_x = layer_forward(layer, pre_x)
            # 提取后时相特征
            post_o, post_x = layer_forward(layer, post_x)
            
            if i in self.out_indices:
                # 归一化
                norm_layer = getattr(self, f'outnorm{i}')
                pre_out = norm_layer(pre_o)
                post_out = norm_layer(post_o)
                
                if not self.channel_first:
                    pre_out = pre_out.permute(0, 3, 1, 2).contiguous()
                    post_out = post_out.permute(0, 3, 1, 2).contiguous()
                
                # 特征对齐：在编码器中实时对齐双时相特征
                aligned_pre, aligned_post = self.align_modules[idx](pre_out, post_out)
                
                # 特征增强：基于差异图进行调制
                enhanced_pre, enhanced_post = self.enhance_modules[idx](aligned_pre, aligned_post)
                
                pre_outs.append(enhanced_pre)
                post_outs.append(enhanced_post)
                idx += 1

        return pre_outs, post_outs

