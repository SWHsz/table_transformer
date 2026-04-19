"""
Flattened Sequence Transformer 模型模块

实现了基于标准1D Transformer的序列分类模型，用于网络流量字节序列分类。
输入是将网络包特征值转为hex字节后拼接的序列。

主要组件:
    - SinusoidalPositionalEncoding: 正弦位置编码
    - FlattenedSequenceTransformer: 主模型类
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.init as init


class SinusoidalPositionalEncoding(nn.Module):
    """
    正弦位置编码 (Sinusoidal Positional Encoding)
    
    使用正弦和余弦函数生成位置编码，公式如下:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    
    Args:
        d_model: 模型维度
        max_len: 最大序列长度
        dropout: dropout概率
    """

    def __init__(self, d_model: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵 [max_len, d_model]
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]

        # 计算div_term: 10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # [d_model/2]

        # 正弦位置编码用于偶数索引
        pe[:, 0::2] = torch.sin(position * div_term)
        # 余弦位置编码用于奇数索引
        pe[:, 1::2] = torch.cos(position * div_term)

        # 注册为buffer (不参与训练)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, d_model] 输入嵌入
        
        Returns:
            [B, L, d_model] 加上位置编码后的输出
        """
        seq_len = x.size(1)
        # 截取需要的位置编码并加到输入上
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class FlattenedSequenceTransformer(nn.Module):
    """
    标准1D Transformer序列分类模型
    
    用于处理字节序列（将网络包特征值转为hex字节后拼接）的分类任务。
    
    架构:
        1. 字节嵌入层 (Byte Embedding)
        2. 正弦位置编码 (Sinusoidal Positional Encoding)
        3. Transformer编码器 (Transformer Encoder)
        4. 全局平均池化 (Global Average Pooling, 排除padding)
        5. MLP分类头 (MLP Classification Head with Residual)
    
    Args:
        vocab_size: 词汇表大小 (256个字节值 + 1个PAD token = 257)
        d_model: 模型维度
        nhead: 注意力头数
        num_layers: Transformer层数
        dim_feedforward: FFN隐藏层维度
        dropout: dropout概率
        max_seq_len: 最大序列长度
        num_classes: 分类类别数
        pad_token_id: PAD token的ID (默认256)
    """

    def __init__(
        self,
        vocab_size: int = 257,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
        num_classes: int = 16,
        pad_token_id: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.pad_token_id = pad_token_id
        self.max_seq_len = max_seq_len

        # 1. 字节嵌入层: 256个字节值 + 1个PAD token
        self.byte_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_token_id,
        )

        # 2. 正弦位置编码
        self.pos_encoder = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_seq_len,
            dropout=dropout,
        )

        # 3. Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False,  # Post-LN (先attention/FFN再LayerNorm)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # 4. 分类头 (MLP with Residual)
        # MLP结构: Linear(d_model, d_model*2) → GELU → Dropout → Linear(d_model*2, d_model) → LayerNorm + 残差 → Dropout → Linear(d_model, num_classes)
        hidden_dim = d_model * 2
        self.mlp_fc1 = nn.Linear(d_model, hidden_dim)
        self.mlp_act = nn.GELU()
        self.mlp_dropout1 = nn.Dropout(dropout)
        self.mlp_fc2 = nn.Linear(hidden_dim, d_model)
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp_dropout2 = nn.Dropout(dropout)
        self.mlp_out = nn.Linear(d_model, num_classes)

        # 权重初始化
        self.apply(self.init_weights)

    def init_weights(self, m: nn.Module) -> None:
        """
        权重初始化
        
        - Linear: Kaiming初始化 (fan_in, relu)
        - Embedding: normal(0, 0.01)
        - LayerNorm: ones/zeros
        """
        if isinstance(m, nn.Linear):
            init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            init.normal_(m.weight, mean=0, std=0.01)
            # padding_idx的权重会被自动设置为0
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            # MultiheadAttention的权重使用Xavier初始化
            for name, param in m.named_parameters():
                if 'weight' in name:
                    init.xavier_normal_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)

    def encode(
        self,
        byte_seqs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        仅编码不分类，返回Transformer编码器输出

        Args:
            byte_seqs: [B, L] LongTensor, 字节序列
            padding_mask: [B, L] BoolTensor, True=padding位

        Returns:
            [B, L, d_model] 编码后的表示
        """
        B, L = byte_seqs.shape

        # 字节嵌入 [B, L] -> [B, L, d_model]
        x = self.byte_embedding(byte_seqs)

        # 正弦位置编码
        x = self.pos_encoder(x)

        # 处理padding mask
        # nn.TransformerEncoder需要src_key_padding_mask: True=padding位
        if padding_mask is not None:
            # padding_mask已经是True=padding位，直接使用
            src_key_padding_mask = padding_mask
        else:
            src_key_padding_mask = None

        # Transformer编码
        # [B, L, d_model]
        encoded = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        return encoded

    def forward(
        self,
        byte_seqs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            byte_seqs: [B, L] LongTensor, 字节序列
            padding_mask: [B, L] BoolTensor, True=padding位

        Returns:
            logits: [B, num_classes] 分类logits
            hidden: [B, d_model] 池化后的隐藏表示
        """
        B, L = byte_seqs.shape

        # 编码 [B, L, d_model]
        encoded = self.encode(byte_seqs, padding_mask)

        # 全局平均池化 (排除padding位置)
        if padding_mask is not None:
            # padding_mask: True=padding位, False=有效位
            # 我们需要有效位的mask: True=有效位
            valid_mask = ~padding_mask  # [B, L]
            valid_mask = valid_mask.unsqueeze(-1).float()  # [B, L, 1]

            # 计算有效位置的数量
            valid_count = valid_mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1, 1]

            # 加权求和并平均
            pooled = (encoded * valid_mask).sum(dim=1) / valid_count.squeeze(-1)  # [B, d_model]
        else:
            # 没有padding mask，简单平均
            pooled = encoded.mean(dim=1)  # [B, d_model]

        # MLP分类头 (带残差连接)
        # Linear(d_model, d_model*2) → GELU → Dropout → Linear(d_model*2, d_model) → LayerNorm + 残差 → Dropout → Linear(d_model, num_classes)
        x = self.mlp_fc1(pooled)  # [B, hidden_dim]
        x = self.mlp_act(x)
        x = self.mlp_dropout1(x)
        x = self.mlp_fc2(x)  # [B, d_model]
        x = self.mlp_norm(pooled + x)  # 残差连接 + LayerNorm
        x = self.mlp_dropout2(x)
        logits = self.mlp_out(x)  # [B, num_classes]

        # hidden是池化后的表示 (MLP前的表示)
        hidden = pooled

        return logits, hidden

    def get_num_params(self) -> int:
        """
        返回可训练参数量

        Returns:
            可训练参数的总数
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 简单测试
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建模型
    model = FlattenedSequenceTransformer(
        vocab_size=257,
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        max_seq_len=1024,
        num_classes=16,
        pad_token_id=256,
    ).to(device)
    
    print(f"模型参数量: {model.get_num_params():,}")
    
    # 测试输入
    batch_size = 4
    seq_len = 128
    byte_seqs = torch.randint(0, 256, (batch_size, seq_len), device=device)
    
    # 创建padding mask (模拟不同长度)
    padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    padding_mask[0, 100:] = True  # 第一个样本后28位是padding
    padding_mask[1, 80:] = True   # 第二个样本后48位是padding
    
    # 前向传播
    logits, hidden = model(byte_seqs, padding_mask)
    
    print(f"输入形状: {byte_seqs.shape}")
    print(f"Logits形状: {logits.shape}")
    print(f"Hidden形状: {hidden.shape}")
    print(f"Logits范围: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
    
    # 测试encode方法
    encoded = model.encode(byte_seqs, padding_mask)
    print(f"Encoded形状: {encoded.shape}")
    
    print("测试通过!")
