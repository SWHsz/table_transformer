import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as FU


class FieldTypeEmbeddingWithPrior(nn.Module):
    def __init__(
        self,
        num_fsu_types: int,
        d_model: int,
        prior_path: str,
        fsu_names: list[str],
        mode: str = "residual",
    ):
        super().__init__()
        if mode not in {"frozen", "finetune", "residual"}:
            raise ValueError(f"Unsupported fsu_prior_mode: {mode}")

        prior_data = torch.load(prior_path, map_location="cpu")
        prior_emb = prior_data["embeddings"].float()
        prior_names = prior_data.get("fsu_names")
        if prior_names is None:
            raise ValueError(f"Missing fsu_names in prior file: {prior_path}")
        if len(prior_names) != num_fsu_types:
            raise ValueError(
                f"Prior count mismatch: expected {num_fsu_types}, got {len(prior_names)} from {prior_path}"
            )
        if list(prior_names) != list(fsu_names):
            mismatch_idx = next(
                i for i, (expected, actual) in enumerate(zip(fsu_names, prior_names)) if expected != actual
            )
            raise ValueError(
                "FSU prior names do not match model feature order at index "
                f"{mismatch_idx}: expected '{fsu_names[mismatch_idx]}', got '{prior_names[mismatch_idx]}'"
            )

        self.mode = mode
        self.num_fsu_types = num_fsu_types
        self.d_model = d_model
        prior_dim = prior_emb.shape[1]

        if mode in {"frozen", "residual"}:
            self.register_buffer("prior_embeddings", prior_emb)
        else:
            self.prior_embeddings = nn.Parameter(prior_emb)

        self.projection = nn.Sequential(
            nn.Linear(prior_dim, d_model),
            nn.LayerNorm(d_model),
        )

        if mode == "residual":
            self.residual = nn.Embedding(num_fsu_types, d_model)

    def forward(self, fsu_indices: torch.Tensor):
        prior = self.prior_embeddings[fsu_indices]
        projected = self.projection(prior)
        if self.mode == "residual":
            projected = projected + self.residual(fsu_indices)
        return projected

    def reset_custom_parameters(self):
        if self.mode == "residual":
            nn.init.zeros_(self.residual.weight)


def build_field_type_embedding(
    num_fsu_types: int,
    d_model: int,
    fsu_names: list[str] | None = None,
    fsu_prior_path: str = "",
    fsu_prior_mode: str = "residual",
):
    if fsu_prior_path:
        if not os.path.exists(fsu_prior_path):
            warnings.warn(
                f"fsu_prior_path does not exist: {fsu_prior_path}. Falling back to random nn.Embedding.",
                stacklevel=2,
            )
        else:
            return FieldTypeEmbeddingWithPrior(
                num_fsu_types=num_fsu_types,
                d_model=d_model,
                prior_path=fsu_prior_path,
                fsu_names=fsu_names or [str(i) for i in range(num_fsu_types)],
                mode=fsu_prior_mode,
            )

    embedding = nn.Embedding(num_fsu_types, d_model)
    nn.init.normal_(embedding.weight, std=0.02)
    return embedding


class Flow2DEmbeddingPerFeature(nn.Module):
    """
    每个特征一个独立 Linear(1 -> d_model) 的 2D embedding:
    输入:  X [B, T, F]
    输出:  emb [B, T, F, d_model]
    """

    def __init__(
        self,
        num_features: int,
        d_model: int,
        max_len: int = 512,
        fsu_names: list[str] | None = None,
        fsu_prior_path: str = "",
        fsu_prior_mode: str = "residual",
        field_type_embedding: nn.Module | None = None,
    ):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.max_len = max_len

        # 针对每个特征一个独立的线性层: 标量 -> d 维向量
        self.feature_linears = nn.ModuleList(
            [nn.Linear(1, d_model) for _ in range(num_features)]
        )

        # 时间位置编码 P_time[t]
        self.time_embed = nn.Embedding(max_len, d_model)

        # 特征位置编码 P_feat[f]
        self.feat_embed = nn.Embedding(num_features, d_model)
        if field_type_embedding is not None:
            self.field_type_embedding = field_type_embedding
        else:
            self.field_type_embedding = build_field_type_embedding(
                num_fsu_types=num_features,
                d_model=d_model,
                fsu_names=fsu_names,
                fsu_prior_path=fsu_prior_path,
                fsu_prior_mode=fsu_prior_mode,
            )

    def forward(self, x: torch.Tensor):
        """
        x: [B, T, F]  （数值型特征，建议先做基础预处理/压缩，如 log(1+Δt) 等）
        返回: [B, T, F, d_model]
        """
        B, T, F = x.shape
        assert F == self.num_features, f"Expected F={self.num_features}, got {F}"
        assert T <= self.max_len, f"T={T} > max_len={self.max_len}, 请增大 max_len"

        # 针对每个特征列做独立 Linear
        embeds = []
        for f in range(F):
            col = x[:, :, f:f+1]                  # [B, T, 1]
            e_f = self.feature_linears[f](col)    # [B, T, d_model]
            embeds.append(e_f.unsqueeze(2))       # [B, T, 1, d_model]

        # 拼成 [B, T, F, d_model]
        val_embed = torch.cat(embeds, dim=2)

        # 时间位置编码: [T, d] -> [1, T, 1, d]
        time_ids = torch.arange(T, device=x.device)
        time_pos = self.time_embed(time_ids).view(1, T, 1, self.d_model)

        # 特征位置编码: [F, d] -> [1, 1, F, d]
        feat_ids = torch.arange(F, device=x.device)
        feat_pos = self.feat_embed(feat_ids).view(1, 1, F, self.d_model)
        field_type = self.field_type_embedding(feat_ids).view(1, 1, F, self.d_model)

        emb = val_embed + time_pos + feat_pos + field_type    # [B, T, F, d]
        return emb

    def reset_field_type_embedding(self):
        if isinstance(self.field_type_embedding, FieldTypeEmbeddingWithPrior):
            self.field_type_embedding.reset_custom_parameters()
        elif isinstance(self.field_type_embedding, nn.Embedding):
            nn.init.normal_(self.field_type_embedding.weight, std=0.02)

class Flow2DEmbeddingShared(nn.Module):
    """
    所有特征共用一个 Linear(1 -> d_model) 的 2D embedding:
    输入:  X [B, T, F]
    输出:  emb [B, T, F, d_model]
    """

    def __init__(
        self,
        num_features: int,
        d_model: int,
        max_len: int = 512,
        fsu_names: list[str] | None = None,
        fsu_prior_path: str = "",
        fsu_prior_mode: str = "residual",
        field_type_embedding: nn.Module | None = None,
    ):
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
        if field_type_embedding is not None:
            self.field_type_embedding = field_type_embedding
        else:
            self.field_type_embedding = build_field_type_embedding(
                num_fsu_types=num_features,
                d_model=d_model,
                fsu_names=fsu_names,
                fsu_prior_path=fsu_prior_path,
                fsu_prior_mode=fsu_prior_mode,
            )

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
        field_type = self.field_type_embedding(feat_ids).view(1, 1, F, self.d_model)

        emb = val_embed + time_pos + feat_pos + field_type    # [B, T, F, d]
        return emb

    def reset_field_type_embedding(self):
        if isinstance(self.field_type_embedding, FieldTypeEmbeddingWithPrior):
            self.field_type_embedding.reset_custom_parameters()
        elif isinstance(self.field_type_embedding, nn.Embedding):
            nn.init.normal_(self.field_type_embedding.weight, std=0.02)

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


class AxialAttentionLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # MultiheadAttention, batch_first=True: [B, L, d_model]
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
        assert D == self.d_model

        # ===== 时间轴自注意力 =====
        x_time = x.permute(0, 2, 1, 3).contiguous()
        x_time = x_time.view(B * F, T, D)
        mask = ~padding_mask  # 1=valid, 0=pad
        if mask is not None:
            pad = mask.unsqueeze(1).expand(B, F, T).reshape(B * F, T)
        else:
            pad = None

        x_time_norm = self.norm1_time(x_time)
        attn_out, _ = self.attn_time(
            x_time_norm, x_time_norm, x_time_norm, key_padding_mask=pad
        )

        x_time = x_time + self.dropout(attn_out)
        x_time_norm2 = self.norm2_time(x_time)
        x_time = x_time + self.dropout(self.ffn_time(x_time_norm2))

        # 还原回 [B, T, F, d]
        x_time = x_time.view(B, F, T, D).permute(0, 2, 1, 3).contiguous()

        # ===== 特征轴自注意力 =====
        x_feat = x_time.view(B * T, F, D)
        # x_feat = x.view(B * T, F, D)

        x_feat_norm = self.norm1_feat(x_feat)
        attn_out_feat, _ = self.attn_feat(
            x_feat_norm, x_feat_norm, x_feat_norm
        )


        x_feat = x_feat + self.dropout(attn_out_feat)
        x_feat_norm2 = self.norm2_feat(x_feat)
        x_feat = x_feat + self.dropout(self.ffn_feat(x_feat_norm2))


        # 还原回 [B, T, F, d]
        x_out = x_feat.view(B, T, F, D)
        return x_out



import torch.nn.init as init

class FlowTransformer2DPerFeature(nn.Module):
    """
    使用“每个特征一个 Linear”的 2D Flow Transformer:
    - 输入:  X [B, T, F]
    - 输出:  logits [B, num_classes], hidden [B, mlp_hidden_dim]
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        device, 
        task: str = 'cls',
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 256,
        max_len: int = 512,
        dropout: float = 0.1,
        mlp_hidden_dim: int = 1024,
        fsu_names: list[str] | None = None,
        fsu_prior_path: str = "",
        fsu_prior_mode: str = "residual",
        
    ):
        super().__init__()
        dim_ff = max(dim_ff, d_model * 3)
        self.task = task
        self.num_features = num_features
        shared_field_type_embedding = build_field_type_embedding(
            num_fsu_types=num_features,
            d_model=d_model,
            fsu_names=fsu_names,
            fsu_prior_path=fsu_prior_path,
            fsu_prior_mode=fsu_prior_mode,
        )

        self.embedding = Flow2DEmbeddingPerFeature(
            num_features=num_features,
            d_model=d_model,
            max_len=max_len,
            fsu_names=fsu_names,
            fsu_prior_path=fsu_prior_path,
            fsu_prior_mode=fsu_prior_mode,
            field_type_embedding=shared_field_type_embedding,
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

        # MLP 分类头
        if self.task in {"cls", "analysis", "attention_vis", "open_set_tls120"}:
            self.mlp_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True,
            ).to(device)
            self.mlp_hidden = nn.Linear(d_model, mlp_hidden_dim).to(device)

            self.mlp_out = nn.Linear(mlp_hidden_dim, num_classes).to(device)
            self.dropout = nn.Dropout(dropout).to(device)
        else:
            self.pretrain_head = nn.Linear(d_model, 1).to(device)
        # 权重初始化
        self.apply(self.init_weights)
        self.embedding.reset_field_type_embedding()

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            # 使用 He 初始化，适合 ReLU 激活函数
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.MultiheadAttention):
            # 为 MultiheadAttention 层的权重应用 Xavier 初始化
            for name, param in m.named_parameters():
                if 'weight' in name:
                    init.xavier_normal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

        elif isinstance(m, nn.Embedding):
            # 对嵌入层使用标准初始化
            init.normal_(m.weight, mean=0, std=0.01)

        elif isinstance(m, nn.LayerNorm):
            # 对 LayerNorm 层使用默认初始化
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        x: [B, T, F]
        padding_mask: [B, T], True=valid, False=pad
        返回: h: [B, T, F, D]
        """
        h = self.embedding(x)  # [B, T, F, D]
        B, T, F, D = h.shape

        if torch.isnan(h).any() or torch.isinf(h).any():
            raise ValueError("NaN/Inf detected in embedding output")

        for layer_idx, layer in enumerate(self.layers, start=1):
            h = layer(h, padding_mask=padding_mask)
            if torch.isnan(h).any() or torch.isinf(h).any():
                raise ValueError(f"NaN/Inf detected after layer {layer_idx}")

        h = self.norm_final(h)  # [B, T, F, D]

        if torch.isnan(h).any() or torch.isinf(h).any():
            raise ValueError("NaN/Inf detected after final norm")

        return h  # [B, T, F, D]
    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        """
        x: [B, T, F]
        padding_mask: [B, T], True=valid, False=pad
        返回:
            cls 任务: logits [B, num_classes], hidden [B, mlp_hidden_dim]
        """
        B, T, F = x.shape
        assert F == self.num_features, f"Expected F={self.num_features}, got {F}"
        h = self.encode(x, padding_mask=padding_mask)  # [B, T, F, D]
        B, T, F, D = h.shape
        
        if self.task in {"cls", "analysis", "attention_vis", "open_set_tls120"}:
            h = h.view(B * T, F, D)
        # 全局池化
            if padding_mask is not None:
                mask = padding_mask  # [B, T], False=pad, True=valid
                mask = mask.view(B * T)
                mask = mask.unsqueeze(-1).expand(-1, F)  # [B*T, F]
                # print(mask.shape)
                # mask = mask.unsqueeze(1).expand(-1, T, -1)  # [B, T, 1, 1]
                # h = h * mask
                # valid_len = mask.sum(dim=1, keepdim=True).clamp(min=1.0)   # [B,1,1,1]
                # h_time_pooled = h.sum(dim=1) / valid_len.squeeze(1)        # [B,F,D]
                # h_global = h_time_pooled.reshape(B, F * D)                 # [B, F*D]
            else:
                mask = None
                # print("Warning: No padding mask provided, using simple mean pooling.")
                # h_global = h.mean(dim=1).reshape(B, F * D)  # [B, d]
            attn_output, attn_weights = self.mlp_attn(h, h, h, key_padding_mask=~mask)
            attn_output = attn_output.mean(dim=1)
            # print(f"Attention Weights Shape: {attn_weights.shape}")
            attn_output = attn_output.view(B, T, D).mean(dim=1)  # [B, F, D] -> mean over time
            pre_hidden = self.mlp_hidden(attn_output)
            pre_hidden = self.dropout(pre_hidden)

            logits = self.mlp_out(pre_hidden)
            return logits, pre_hidden
        else:
            pred = self.pretrain_head(h).squeeze(-1)  # [B, T, F]
            if torch.isnan(pred).any() or torch.isinf(pred).any():
                print(f"NaN/Inf detected in MVM prediction: {pred}")
                raise ValueError("NaN/Inf detected in MVM prediction")
            return pred
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(f"NaN/Inf detected in final logits: {logits}")
            raise ValueError("NaN/Inf detected in final logits")


        return logits, h_global

class FeatureImportanceAnalyzer:
    """
    特征重要性分析器
    使用多种方法计算特征重要性，无需修改原模型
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
