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
        # print(f"Input shape: {x.shape}")
        assert D == self.d_model

        # ===== 时间轴自注意力 =====
        x_time = x.permute(0, 2, 1, 3).contiguous()
        x_time = x_time.view(B * F, T, D)
        mask = ~padding_mask  # 1=valid, 0=pad
        if mask is not None:
            pad = mask.unsqueeze(1).expand(B, F, T).reshape(B * F, T)
        else:
            pad = None
        # print(pad)
        # if torch.isnan(pad).any() or torch.isinf(pad).any():
        #     print("NaN or Inf detected in padding mask!")
        # 1. 自注意力前检查
        # print(f"Before time attention")
        # if torch.isnan(x_time).any() or torch.isinf(x_time).any():
        #     print("NaN or Inf detected in x_time before attention!")

        x_time_norm = self.norm1_time(x_time)
        # print("After norm1_time")
        # if torch.isnan(x_time_norm).any() or torch.isinf(x_time_norm).any():
        #     print("NaN or Inf detected in x_time_norm before attention!")
        #     raise ValueError("NaN/Inf detected in x_time_norm before attention")
        # print("max:", torch.max(x_time_norm), "min:", torch.min(x_time_norm))
        # print("shape:", x_time_norm.shape)
        # Min-Max Normalization
        # x_min = torch.min(x_time_norm, dim=1, keepdim=True)[0]
        # x_max = torch.max(x_time_norm, dim=1, keepdim=True)[0]
        # x_time_norm = (x_time_norm - x_min) / (x_max - x_min + 1e-6)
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

        # 3. 自注意力后检查
        # print(f"After feedforward in time attention")
        # if torch.isnan(x_time).any() or torch.isinf(x_time).any():
        #     print("NaN or Inf detected in x_time after time feedforward!")

        # 还原回 [B, T, F, d]
        x_time = x_time.view(B, F, T, D).permute(0, 2, 1, 3).contiguous()

        # ===== 特征轴自注意力 =====
        x_feat = x_time.view(B * T, F, D)

        # 4. 自注意力前检查
        # print(f"Before feature attention")
        # if torch.isnan(x_feat).any() or torch.isinf(x_feat).any():
        #     print("NaN or Inf detected in x_feat before feature attention!")

        x_feat_norm = self.norm1_feat(x_feat)
        attn_out_feat, _ = self.attn_feat(
            x_feat_norm, x_feat_norm, x_feat_norm
        )

        # 5. 自注意力后检查
        # print(f"After feature attention")
        # if torch.isnan(attn_out_feat).any() or torch.isinf(attn_out_feat).any():
        #     print("NaN or Inf detectedprint in attn_out_feat after feature attention!")

        x_feat = x_feat + self.dropout(attn_out_feat)
        x_feat_norm2 = self.norm2_feat(x_feat)
        x_feat = x_feat + self.dropout(self.ffn_feat(x_feat_norm2))

        # 6. 自注意力后检查
        # print(f"After feedforward in feature attention")
        # if torch.isnan(x_feat).any() or torch.isinf(x_feat).any():
        #     print("NaN or Inf detected in x_feat after feature feedforward!")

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
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 256,
        max_len: int = 512,
        dropout: float = 0.3,
        mlp_hidden_dim: int = 128,
    ):
        super().__init__()
        self.embedding = Flow2DEmbeddingPerFeature(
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
        self.mlp_hidden = nn.Linear(num_features * d_model, mlp_hidden_dim)

        self.mlp_out = nn.Linear(mlp_hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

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

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        # 2D embedding: [B, T, F, d_model]
        h = self.embedding(x)
        B, T, F, D = h.shape
        # print(f"Padding_mask sum (valid lengths): {padding_mask.sum(dim=1)}")
        # with torch.no_grad():
        #     if h.size(0) >= 2:
        #         diff_emb = (h[0] - h[1]).abs().mean().item()
        #         print(f"[DEBUG] after embedding diff: {diff_emb:.4f}")
        # Check if embedding produces NaNs
        if torch.isnan(h).any() or torch.isinf(h).any():
            print(f"NaN/Inf detected in embedding output: {h}")
            raise ValueError("NaN/Inf detected in embedding output")
        cnt = 0
        # 堆叠多个 AxialAttention 层
        for layer in self.layers:
            h = layer(h, padding_mask=padding_mask)
            cnt += 1

            # Check after each layer
            if torch.isnan(h).any() or torch.isinf(h).any():
                print(f"NaN/Inf detected in layer output: {h}")
                raise ValueError(f"NaN/Inf detected after layer {cnt}")
        # with torch.no_grad():
        #     if h.size(0) >= 2:
        #         diff_after_layers = (h[0] - h[1]).abs().mean().item()
        #         print(f"[DEBUG] after all layers diff: {diff_after_layers:.4f}")


        # 最终 LayerNorm
        h = self.norm_final(h)  # [B, T, F, d]
        # with torch.no_grad():
        #     if h.size(0) >= 2:
        #         diff_norm = (h[0] - h[1]).abs().mean().item()
        #         print(f"[DEBUG] after norm_final diff: {diff_norm:.4f}")

        if torch.isnan(h).any() or torch.isinf(h).any():
            print(f"NaN/Inf detected after final norm: {h}")
            raise ValueError("NaN/Inf detected after final norm")

        # 全局池化
        if padding_mask is not None:
            mask = padding_mask  # [B, T], False=pad, True=valid
            # print(f"Mask sum (valid lengths): {mask.sum(dim=1)}")
            mask = mask.float().unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1]
            h = h * mask
            valid_len = mask.sum(dim=1, keepdim=True).clamp(min=1.0)   # [B,1,1,1]

            # 时间维做 masked mean，保留 F 和 d
            h_time_pooled = h.sum(dim=1) / valid_len.squeeze(1)        # [B,F,D]

            # 直接展平特征+通道
            h_global = h_time_pooled.reshape(B, F * D)                 # [B, F*D]
            # valid_len = mask.sum(dim=1, keepdim=True).clamp(min=1.0)   # [B,1,1,1]
            # h_time_pooled = h.sum(dim=1,keepdim=True) / valid_len                   # [B,F,d]

            # # 对特征维做 max pooling，比 mean 更不容易洗掉强特征
            # h_global = h_time_pooled.max(dim=2).values     
            # h_global = h_global.squeeze(1)                         # [B,d]
        else:
            print("Warning: No padding mask provided, using simple mean pooling.")
            h_global = h.mean(dim=1).reshape(B, F * D)  # [B, d]

        # Check after global pooling
        if torch.isnan(h_global).any() or torch.isinf(h_global).any():
            print(f"NaN/Inf detected after pooling: {h_global}")
            raise ValueError("NaN/Inf detected after pooling")
        # with torch.no_grad():
        #     if h_global.size(0) >= 2:
        #         diff_global = (h_global[0] - h_global[1]).abs().mean().item()
        #         print(f"[DEBUG] h_global diff: {diff_global:.4f}")
        # MLP 分类头
        # hidden = FU.gelu(self.mlp_hidden(h_global))
        # hidden = self.dropout(hidden)
        pre_hidden = self.mlp_hidden(h_global)
        # hidden = pre_hidden.clone()
        logits = self.mlp_out(pre_hidden)
        # with torch.no_grad():
        #     if logits.size(0) >= 2:
        #         diff_logits = (logits[0] - logits[1]).abs().mean().item()
        #         print(f"[DEBUG] logits diff: {diff_logits:.4f}")
        #     if pre_hidden.size(0) >= 2:
        #         diff_hidden = (pre_hidden[0] - pre_hidden[1]).abs().mean().item()
        #         print(f"[DEBUG] pre_hidden diff: {diff_hidden:.4f}")
        #     if hidden.size(0) >= 2:
        #         diff_hidden2 = (hidden[0] - hidden[1]).abs().mean().item()
        #         print(f"[DEBUG] hidden diff: {diff_hidden2:.4f}")
        # Check final logits
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(f"NaN/Inf detected in final logits: {logits}")
            raise ValueError("NaN/Inf detected in final logits")


        return logits, h_global
