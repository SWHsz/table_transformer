import torch
import torch.nn as nn
import torch.nn.functional as FU


class Flow2DEmbeddingPerFeature(nn.Module):
    """
    每个特征一个独立 Linear(1 -> d_model) 的 2D embedding:
    输入:  X [B, T, F]
    输出:  emb [B, T, F, d_model]
    """

    def __init__(self, num_features: int, d_model: int, max_len: int = 512):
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

        emb = val_embed + time_pos + feat_pos    # [B, T, F, d]
        return emb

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
        # print(f"Attention Weight: {_}")
        # 2. 自注意力后检查
        # print(f"After time attention")
        # if torch.isnan(attn_out).any() or torch.isinf(attn_out).any():
        #     print("NaN or Inf detected in attn_out after time attention!")

        x_time = x_time + self.dropout(attn_out)
        x_time_norm2 = self.norm2_time(x_time)
        x_time = x_time + self.dropout(self.ffn_time(x_time_norm2))

        # 还原回 [B, T, F, d]
        x_time = x_time.view(B, F, T, D).permute(0, 2, 1, 3).contiguous()

        # ===== 特征轴自注意力 =====
        x_feat = x_time.view(B * T, F, D)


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
        task: str = 'cls',
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 256,
        max_len: int = 512,
        dropout: float = 0.1,
        mlp_hidden_dim: int = 1024,
    ):
        super().__init__()
        dim_ff = max(dim_ff, d_model * 3)
        self.task = task
        self.num_features = num_features

        self.embedding = Flow2DEmbeddingShared(
            num_features=num_features,
            d_model=d_model,
            max_len=max_len,
        )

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
        )
        self.norm_final = nn.LayerNorm(d_model)

        # MLP 分类头
        if self.task == 'cls':
            self.mlp_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True,
            )
            self.mlp_hidden = nn.Linear(d_model, mlp_hidden_dim)

            self.mlp_out = nn.Linear(mlp_hidden_dim, num_classes)
            self.dropout = nn.Dropout(dropout)
        else:
            self.pretrain_head = nn.Linear(d_model, 1)
        # 权重初始化
        self.apply(self.init_weights)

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
        
        if self.task == 'cls':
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
