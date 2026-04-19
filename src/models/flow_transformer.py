"""
Flow Transformer 模型模块

实现了基于 2D 注意力机制的流式数据 Transformer 模型，用于网络流量分类和分析。

主要组件:
    - Flow2DEmbeddingPerFeature: 每个特征独立的 2D 嵌入层
    - Flow2DEmbeddingShared: 共享权重的 2D 嵌入层
    - AxialAttentionLayer: 轴向注意力层（时间和特征轴）
    - FullAttentionLayer: 全注意力层
    - FlowTransformer2DPerFeature: 主模型类
    - FeatureImportanceAnalyzer: 特征重要性分析器
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as FU
import torch.nn.init as init


class PLEEmbedding(nn.Module):
    """Piecewise Linear Encoding for a single numerical feature."""
    
    def __init__(self, n_bins: int, d_model: int):
        super().__init__()
        self.n_bins = n_bins
        self.bin_edges = nn.Parameter(torch.linspace(0, 1, n_bins + 1), requires_grad=False)
        self.linear = nn.Linear(n_bins, d_model)
    
    def forward(self, x):
        # x: [B, T, 1]
        edges = self.bin_edges
        left = edges[:-1]
        right = edges[1:]
        width = (right - left).clamp(min=1e-8)
        encoded = ((x.unsqueeze(-1) - left) / width).clamp(0, 1)  # [B, T, 1, n_bins]
        encoded = encoded.squeeze(2)  # [B, T, n_bins]
        return self.linear(encoded)  # [B, T, d_model]
 
 
class Flow2DEmbeddingPerFeature(nn.Module):
    """
    每个特征一个独立嵌入的 2D embedding，支持 PLE 和 feature bias:
    输入:  X [B, T, F]
    输出:  emb [B, T, F, d_model]
    """
 
    def __init__(self, num_features: int, d_model: int, max_len: int = 512,
                 use_ple: bool = False, n_bins: int = 32):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.max_len = max_len
        self.use_ple = use_ple
 
        if use_ple:
            self.feature_linears = nn.ModuleList(
                [PLEEmbedding(n_bins, d_model) for _ in range(num_features)]
            )
        else:
            self.feature_linears = nn.ModuleList(
                [nn.Linear(1, d_model) for _ in range(num_features)]
            )
 
        # 时间位置编码
        self.time_embed = nn.Embedding(max_len, d_model)
 
        # 特征位置编码
        self.feat_embed = nn.Embedding(num_features, d_model)
 
        # Feature bias: 独立于输入值的特征身份向量
        self.feature_biases = nn.Parameter(torch.zeros(num_features, d_model))
 
    def forward(self, x: torch.Tensor):
        B, T, F = x.shape
        assert F == self.num_features
        assert T <= self.max_len
 
        embeds = []
        for f in range(F):
            col = x[:, :, f:f+1]                  # [B, T, 1]
            e_f = self.feature_linears[f](col)     # [B, T, d_model]
            e_f = e_f + self.feature_biases[f]     # + feature bias
            embeds.append(e_f.unsqueeze(2))        # [B, T, 1, d_model]
 
        val_embed = torch.cat(embeds, dim=2)       # [B, T, F, d_model]
 
        time_ids = torch.arange(T, device=x.device)
        time_pos = self.time_embed(time_ids).view(1, T, 1, self.d_model)
 
        feat_ids = torch.arange(F, device=x.device)
        feat_pos = self.feat_embed(feat_ids).view(1, 1, F, self.d_model)
 
        emb = val_embed + time_pos + feat_pos
        return emb
 
 
class AxialAttentionLayer(nn.Module):
    """
    轴向注意力层，支持 skip_first_norm
    """
    
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1,
                 skip_first_norm: bool = False):
        super().__init__()
        self.d_model = d_model
        self.skip_first_norm = skip_first_norm
 
        self.attn_time = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.attn_feat = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
 
        self.ffn_time = FeedForward(d_model, dim_ff, dropout)
        self.ffn_feat = FeedForward(d_model, dim_ff, dropout)
 
        self.norm1_time = nn.LayerNorm(d_model)
        self.norm2_time = nn.LayerNorm(d_model)
        self.norm1_feat = nn.LayerNorm(d_model)
        self.norm2_feat = nn.LayerNorm(d_model)
 
        self.dropout = nn.Dropout(dropout)
 
    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        B, T, F, D = x.shape
 
        # ===== 时间轴自注意力 =====
        x_time = x.permute(0, 2, 1, 3).contiguous().view(B * F, T, D)
        
        if padding_mask is not None:
            mask = ~padding_mask
            pad = mask.unsqueeze(1).expand(B, F, T).reshape(B * F, T)
        else:
            pad = None
 
        # 第一层跳过第一个norm
        if self.skip_first_norm:
            x_time_norm = x_time
        else:
            x_time_norm = self.norm1_time(x_time)
        
        attn_out, _ = self.attn_time(x_time_norm, x_time_norm, x_time_norm, key_padding_mask=pad)
        x_time = x_time + self.dropout(attn_out)
        x_time = x_time + self.dropout(self.ffn_time(self.norm2_time(x_time)))
        x_time = x_time.view(B, F, T, D).permute(0, 2, 1, 3).contiguous()
 
        # ===== 特征轴自注意力 =====
        x_feat = x_time.view(B * T, F, D)
 
        # 特征轴也同步跳过
        if self.skip_first_norm:
            x_feat_norm = x_feat
        else:
            x_feat_norm = self.norm1_feat(x_feat)
        
        attn_out_feat, _ = self.attn_feat(x_feat_norm, x_feat_norm, x_feat_norm)
        x_feat = x_feat + self.dropout(attn_out_feat)
        x_feat = x_feat + self.dropout(self.ffn_feat(self.norm2_feat(x_feat)))
 
        x_out = x_feat.view(B, T, F, D)
        return x_out
 
 
# === FlowTransformer2DPerFeature 中需要改的部分 ===
 
# __init__ 里改 embedding 构造:
        if embedding_type == "shared":
            self.embedding = Flow2DEmbeddingShared(
                num_features=num_features,
                d_model=d_model,
                max_len=max_len,
            ).to(device)
        else:
            self.embedding = Flow2DEmbeddingPerFeature(
                num_features=num_features,
                d_model=d_model,
                max_len=max_len,
                use_ple=True,      # 开启PLE
                n_bins=32,         # bin数量
            ).to(device)
 
# __init__ 里改 layers 构造:
        self.layers = nn.ModuleList(
            [
                AxialAttentionLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_ff=dim_ff,
                    dropout=dropout,
                    skip_first_norm=(i == 0),  # 第一层跳过
                )
                for i in range(num_layers)
            ]
        ).to(device)

class Flow2DEmbeddingShared(nn.Module):
    """
    所有特征共用一个 Linear(1 -> d_model) 的 2D embedding:
    输入:  X [B, T, F]
    输出:  emb [B, T, F, d_model]
    """

    def __init__(self, num_features: int, d_model: int, max_len: int = 512):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.max_len = max_len

        # 所有特征共用一个线性层: 标量 -> d 维向量
        self.shared_linear = nn.Linear(1, d_model)

        # 时间位置编码 P_time[t]
        self.time_embed = nn.Embedding(max_len, d_model)

        # 特征位置编码 P_feat[f]
        self.feat_embed = nn.Embedding(num_features, d_model)

    def forward(self, x: torch.Tensor):
        """
        x: [B, T, F]  （数值型特征，建议先做基础预处理/压缩，如 log(1+Δt) 等）
        返回: [B, T, F, d_model]
        """
        B, T, F = x.shape
        assert F == self.num_features, f"Expected F={self.num_features}, got {F}"
        assert T <= self.max_len, f"T={T} > max_len={self.max_len}, 请增大 max_len"

        # 方法1: reshape后统一处理（推荐，更高效）
        x_reshaped = x.unsqueeze(-1)  # [B, T, F, 1]
        val_embed = self.shared_linear(x_reshaped)  # [B, T, F, d_model]

        # 时间位置编码: [T, d] -> [1, T, 1, d]
        time_ids = torch.arange(T, device=x.device)
        time_pos = self.time_embed(time_ids).view(1, T, 1, self.d_model)

        # 特征位置编码: [F, d] -> [1, 1, F, d]
        feat_ids = torch.arange(F, device=x.device)
        feat_pos = self.feat_embed(feat_ids).view(1, 1, F, self.d_model)

        emb = val_embed + time_pos + feat_pos    # [B, T, F, d]
        return emb


class FeedForward(nn.Module):
    """标准 Transformer FFN"""

    def __init__(self, d_model: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear1(x)
        x = FU.gelu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x



class FullAttentionLayer(nn.Module):
    """
    全注意力层：将 [B, T, F, D] 展平为 [B, T*F, D] 进行标准自注意力
    接口与 AxialAttentionLayer 一致
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # 标准多头自注意力
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

        # Feed Forward Network
        self.ffn = FeedForward(d_model, dim_ff, dropout)

        # Layer Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        x: [B, T, F, D]
        padding_mask: [B, T], True=valid, False=pad
        返回: [B, T, F, D]
        """
        B, T, F, D = x.shape
        assert D == self.d_model

        # 展平为 [B, T*F, D]
        x_flat = x.view(B, T * F, D)

        # 构建 key_padding_mask: [B, T*F]
        # padding_mask [B, T] -> 扩展到 [B, T*F]
        if padding_mask is not None:
            # padding_mask: True=valid, False=pad
            # key_padding_mask: True=pad, False=valid (MultiheadAttention 的约定)
            attn_mask = ~padding_mask.unsqueeze(-1).expand(-1, -1, F).reshape(B, T * F)
        else:
            attn_mask = None

        # 自注意力
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.self_attn(
            x_norm, x_norm, x_norm, key_padding_mask=attn_mask
        )
        x_flat = x_flat + self.dropout(attn_out)

        # Feed Forward
        x_norm2 = self.norm2(x_flat)
        x_flat = x_flat + self.dropout(self.ffn(x_norm2))

        # 还原回 [B, T, F, D]
        x_out = x_flat.view(B, T, F, D)
        return x_out


class FlowTransformer2DPerFeature(nn.Module):
    """
    使用"每个特征一个 Linear"的 2D Flow Transformer:
    - 输入:  X [B, T, F]
    - 输出:  logits [B, num_classes], hidden [B, mlp_hidden_dim]
    
    CLS token 版本：在时间维度 prepend 一个可学习的 CLS token，
    encoder 输出后取 CLS 位置的表示做分类，避免多次 mean pooling 丢信息。
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        device, 
        task: str = 'cls',
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 4,
        dim_ff: int = 1152,
        max_len: int = 512,
        dropout: float = 0.1,
        mlp_hidden_dim: int = 1024,
        embedding_type: str = "perfeature",
    ):
        super().__init__()
        self.task = task
        self.num_features = num_features
        self.d_model = d_model

        if embedding_type == "shared":
            self.embedding = Flow2DEmbeddingShared(
                num_features=num_features,
                d_model=d_model,
                max_len=max_len,
            ).to(device)
        else:
            self.embedding = Flow2DEmbeddingPerFeature(
                num_features=num_features,
                d_model=d_model,
                max_len=max_len,
            ).to(device)

        self.layers = nn.ModuleList(
            [
                AxialAttentionLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_ff=dim_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        ).to(device)
        self.norm_final = nn.LayerNorm(d_model).to(device)

        # CLS token: [1, 1, F, D]，在时间维度作为第0个位置
        if self.task in ('cls', 'analysis', 'attention_vis'):
            self.cls_token = nn.Parameter(
                torch.randn(1, 1, num_features, d_model) * 0.02
            ).to(device)

            self.mlp_hidden = nn.Linear(d_model, mlp_hidden_dim).to(device)
            self.mlp_out = nn.Linear(mlp_hidden_dim, num_classes).to(device)
            self.dropout = nn.Dropout(dropout).to(device)
        else:
            self.pretrain_head = nn.Linear(d_model, 1).to(device)

        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            for name, param in m.named_parameters():
                if 'weight' in name:
                    init.xavier_normal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        elif isinstance(m, nn.Embedding):
            init.normal_(m.weight, mean=0, std=0.01)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        x: [B, T, F]
        padding_mask: [B, T], True=valid, False=pad
        返回: h: [B, T(+1), F, D]  （cls任务时T+1，pretrain时T）
        """
        h = self.embedding(x)  # [B, T, F, D]
        B, T, F, D = h.shape

        if torch.isnan(h).any() or torch.isinf(h).any():
            raise ValueError("NaN/Inf detected in embedding output")

        # cls任务：prepend CLS token
        if self.task in ('cls', 'analysis', 'attention_vis'):
            cls_tokens = self.cls_token.expand(B, -1, -1, -1)  # [B, 1, F, D]
            h = torch.cat([cls_tokens, h], dim=1)  # [B, T+1, F, D]

            # padding_mask 也要扩展：CLS位置始终valid
            if padding_mask is not None:
                cls_mask = torch.ones(B, 1, dtype=torch.bool, device=x.device)
                padding_mask = torch.cat([cls_mask, padding_mask], dim=1)  # [B, T+1]

        for layer_idx, layer in enumerate(self.layers, start=1):
            h = layer(h, padding_mask=padding_mask)
            if torch.isnan(h).any() or torch.isinf(h).any():
                raise ValueError(f"NaN/Inf detected after layer {layer_idx}")

        h = self.norm_final(h)  # [B, T(+1), F, D]

        if torch.isnan(h).any() or torch.isinf(h).any():
            raise ValueError("NaN/Inf detected after final norm")

        return h

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        x: [B, T, F]
        padding_mask: [B, T], True=valid, False=pad
        返回:
            cls 任务: logits [B, num_classes], hidden [B, mlp_hidden_dim]
            pretrain 任务: pred [B, T, F]
        """
        B, T, F = x.shape
        assert F == self.num_features, f"Expected F={self.num_features}, got {F}"

        h = self.encode(x, padding_mask=padding_mask)

        if self.task in ('cls', 'analysis', 'attention_vis'):
            # h: [B, T+1, F, D]
            # 取 CLS token 位置 (index 0)
            h_cls = h[:, 0, :, :]  # [B, F, D]

            # 特征轴 mean pooling
            h_global = h_cls.mean(dim=1)  # [B, D]

            # MLP 分类头
            hidden = self.dropout(FU.gelu(self.mlp_hidden(h_global)))  # [B, mlp_hidden_dim]
            logits = self.mlp_out(hidden)  # [B, num_classes]

            return logits, hidden

        else:
            # pretrain: h is [B, T, F, D] (no CLS token prepended)
            pred = self.pretrain_head(h).squeeze(-1)  # [B, T, F]
            if torch.isnan(pred).any() or torch.isinf(pred).any():
                raise ValueError("NaN/Inf detected in MVM prediction")
            return pred
class FeatureImportanceAnalyzer:
    """
    特征重要性分析器
    
    使用多种方法计算特征重要性，无需修改原模型。
    
    支持的方法:
        - 梯度重要性 (gradient, gradient_x_input)
        - Integrated Gradients
        - Permutation Importance
        - Feature Ablation
    """

    def __init__(self, model: FlowTransformer2DPerFeature, device: str = 'cuda'):
        """
        Args:
            model: 训练好的 FlowTransformer2DPerFeature 模型
            device: 计算设备
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def gradient_importance(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        target_class: int | None = None,
        method: str = 'gradient'
    ) -> torch.Tensor:
        """
        基于梯度的特征重要性计算

        Args:
            x: 输入数据 [B, T, F]
            padding_mask: 填充掩码 [B, T], True=valid, False=pad
            target_class: 目标类别索引，None 表示使用预测类别
            method: 'gradient' (普通梯度) 或 'gradient_x_input' (梯度×输入)

        Returns:
            importance: [B, F] 每个样本每个特征的重要性分数
        """
        x = x.to(self.device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)

        x.requires_grad_(True)

        # 前向传播
        logits, _ = self.model(x, padding_mask)

        # 确定目标类别
        if target_class is None:
            target_class = logits.argmax(dim=-1)  # [B]
        else:
            target_class = torch.full((x.shape[0],), target_class, device=self.device)

        # 计算目标类别的 logit
        batch_indices = torch.arange(x.shape[0], device=self.device)
        target_logits = logits[batch_indices, target_class]

        # 反向传播
        self.model.zero_grad()
        target_logits.sum().backward()

        # 获取梯度
        gradients = x.grad  # [B, T, F]

        if method == 'gradient':
            # 方法1: 梯度绝对值的时间平均
            importance = gradients.abs().mean(dim=1)  # [B, F]
        elif method == 'gradient_x_input':
            # 方法2: 梯度 × 输入的绝对值的时间平均
            importance = (gradients * x).abs().mean(dim=1)  # [B, F]
        else:
            raise ValueError(f"Unknown method: {method}")

        # 归一化
        importance = importance / (importance.sum(dim=-1, keepdim=True) + 1e-8)

        x.requires_grad_(False)
        return importance.detach()

    def integrated_gradients(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        target_class: int | None = None,
        baseline: torch.Tensor | None = None,
        steps: int = 50
    ) -> torch.Tensor:
        """
        Integrated Gradients 方法计算特征重要性
        这是一种更精确的归因方法

        Args:
            x: 输入数据 [B, T, F]
            padding_mask: 填充掩码 [B, T]
            target_class: 目标类别索引
            baseline: 基线输入，默认为零
            steps: 积分步数

        Returns:
            importance: [B, F] 特征重要性分数
        """
        x = x.to(self.device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)

        if baseline is None:
            baseline = torch.zeros_like(x)
        else:
            baseline = baseline.to(self.device)

        # 确定目标类别
        with torch.no_grad():
            logits, _ = self.model(x, padding_mask)
            if target_class is None:
                target_class = logits.argmax(dim=-1)
            else:
                target_class = torch.full((x.shape[0],), target_class, device=self.device)

        # 积分路径
        scaled_inputs = [baseline + (float(i) / steps) * (x - baseline) for i in range(steps + 1)]

        # 计算每个点的梯度
        gradients = []
        for scaled_x in scaled_inputs:
            scaled_x = scaled_x.clone().detach().requires_grad_(True)
            logits, _ = self.model(scaled_x, padding_mask)
            batch_indices = torch.arange(x.shape[0], device=self.device)
            target_logits = logits[batch_indices, target_class]

            self.model.zero_grad()
            target_logits.sum().backward()
            gradients.append(scaled_x.grad.detach())

        # 积分（梯形法则）
        gradients = torch.stack(gradients, dim=0)  # [steps+1, B, T, F]
        avg_gradients = (gradients[:-1] + gradients[1:]).mean(dim=0) / 2  # [B, T, F]

        # Integrated Gradients = (x - baseline) * 平均梯度
        integrated_grads = (x - baseline) * avg_gradients  # [B, T, F]

        # 时间维度聚合
        importance = integrated_grads.abs().mean(dim=1)  # [B, F]

        # 归一化
        importance = importance / (importance.sum(dim=-1, keepdim=True) + 1e-8)

        return importance.detach()

    def permutation_importance(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        n_repeats: int = 10
    ) -> torch.Tensor:
        """
        Permutation Importance 方法
        通过打乱每个特征来衡量其对预测的影响

        Args:
            x: 输入数据 [B, T, F]
            padding_mask: 填充掩码 [B, T]
            n_repeats: 每个特征重复打乱的次数

        Returns:
            importance: [F] 特征重要性分数（全局）
        """
        x = x.to(self.device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)

        B, T, F = x.shape

        with torch.no_grad():
            # 原始预测
            logits_orig, _ = self.model(x, padding_mask)
            probs_orig = torch.softmax(logits_orig, dim=-1)
            pred_orig = probs_orig.argmax(dim=-1)  # [B]

            importance_scores = []

            for f_idx in range(F):
                score_drops = []

                for _ in range(n_repeats):
                    # 复制输入
                    x_permuted = x.clone()

                    # 打乱第 f_idx 个特征（在 batch 维度打乱）
                    perm_indices = torch.randperm(B, device=self.device)
                    x_permuted[:, :, f_idx] = x[perm_indices, :, f_idx]

                    # 预测
                    logits_perm, _ = self.model(x_permuted, padding_mask)
                    probs_perm = torch.softmax(logits_perm, dim=-1)

                    # 计算预测概率下降
                    batch_indices = torch.arange(B, device=self.device)
                    orig_confidence = probs_orig[batch_indices, pred_orig]
                    perm_confidence = probs_perm[batch_indices, pred_orig]

                    drop = (orig_confidence - perm_confidence).mean()
                    score_drops.append(drop)

                # 平均多次打乱的结果
                avg_drop = torch.stack(score_drops).mean()
                importance_scores.append(avg_drop)

            importance = torch.stack(importance_scores)  # [F]

            # 归一化（使用 ReLU 确保非负）
            importance = torch.relu(importance)
            importance = importance / (importance.sum() + 1e-8)

        return importance.detach()

    def feature_ablation(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        replace_value: float = 0.0
    ) -> torch.Tensor:
        """
        Feature Ablation 方法
        通过将每个特征替换为固定值来衡量其重要性

        Args:
            x: 输入数据 [B, T, F]
            padding_mask: 填充掩码 [B, T]
            replace_value: 替换值

        Returns:
            importance: [F] 特征重要性分数（全局）
        """
        x = x.to(self.device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)

        B, T, F = x.shape

        with torch.no_grad():
            # 原始预测
            logits_orig, _ = self.model(x, padding_mask)
            probs_orig = torch.softmax(logits_orig, dim=-1)
            pred_orig = probs_orig.argmax(dim=-1)

            importance_scores = []

            for f_idx in range(F):
                # 复制并消融特征
                x_ablated = x.clone()
                x_ablated[:, :, f_idx] = replace_value

                # 预测
                logits_abl, _ = self.model(x_ablated, padding_mask)
                probs_abl = torch.softmax(logits_abl, dim=-1)

                # 计算预测概率下降
                batch_indices = torch.arange(B, device=self.device)
                orig_confidence = probs_orig[batch_indices, pred_orig]
                abl_confidence = probs_abl[batch_indices, pred_orig]

                drop = (orig_confidence - abl_confidence).mean()
                importance_scores.append(drop)

            importance = torch.stack(importance_scores)  # [F]

            # 归一化
            importance = torch.relu(importance)
            importance = importance / (importance.sum() + 1e-8)

        return importance.detach()

    def analyze_all_methods(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        feature_names: list | None = None
    ) -> dict:
        """
        使用所有方法分析特征重要性

        Args:
            x: 输入数据 [B, T, F]
            padding_mask: 填充掩码 [B, T]
            feature_names: 特征名称列表

        Returns:
            包含各方法结果的字典
        """
        F = x.shape[2]
        if feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(F)]

        results = {}

        print("Computing Gradient Importance...")
        grad_imp = self.gradient_importance(x, padding_mask, method='gradient')
        results['gradient'] = grad_imp.mean(dim=0).cpu().numpy()  # 全局平均

        print("Computing Gradient × Input Importance...")
        grad_x_inp = self.gradient_importance(x, padding_mask, method='gradient_x_input')
        results['gradient_x_input'] = grad_x_inp.mean(dim=0).cpu().numpy()

        print("Computing Integrated Gradients...")
        ig_imp = self.integrated_gradients(x, padding_mask, steps=30)
        results['integrated_gradients'] = ig_imp.mean(dim=0).cpu().numpy()

        print("Computing Permutation Importance...")
        perm_imp = self.permutation_importance(x, padding_mask, n_repeats=5)
        results['permutation'] = perm_imp.cpu().numpy()

        print("Computing Feature Ablation...")
        abl_imp = self.feature_ablation(x, padding_mask)
        results['ablation'] = abl_imp.cpu().numpy()

        results['feature_names'] = feature_names

        return results


def plot_feature_importance(results: dict, save_path: str | None = None):
    """
    可视化特征重要性结果

    Args:
        results: analyze_all_methods 返回的结果字典
        save_path: 保存路径，None 表示显示
    """
    import matplotlib.pyplot as plt
    import numpy as np

    feature_names = results['feature_names']
    methods = ['gradient', 'gradient_x_input', 'integrated_gradients', 'permutation', 'ablation']
    method_labels = ['Gradient', 'Gradient×Input', 'Integrated Grad', 'Permutation', 'Ablation']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    # 绘制每种方法的结果
    for idx, (method, label) in enumerate(zip(methods, method_labels)):
        ax = axes[idx]
        importance = results[method]
        x_pos = np.arange(len(feature_names))

        bars = ax.bar(x_pos, importance, color='steelblue', alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(feature_names, rotation=45, ha='right')
        ax.set_ylabel('Importance Score')
        ax.set_title(f'{label}')
        ax.grid(axis='y', alpha=0.3)

    # 绘制综合排名
    ax = axes[5]
    avg_importance = np.mean([results[m] for m in methods], axis=0)
    sorted_indices = np.argsort(avg_importance)[::-1]

    x_pos = np.arange(len(feature_names))
    sorted_names = [feature_names[i] for i in sorted_indices]
    sorted_values = avg_importance[sorted_indices]

    bars = ax.barh(x_pos, sorted_values, color='darkgreen', alpha=0.8)
    ax.set_yticks(x_pos)
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Average Importance')
    ax.set_title('Overall Ranking (Average)')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

    plt.close()
