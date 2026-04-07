"""
Collate 函数模块

提供自定义的 PyTorch DataLoader collate 函数：
- flow_collate_fn: 有监督学习的 collate 函数
- unsupervised_collate_fn: 无监督学习的 collate 函数
"""

import torch
from typing import List, Tuple, Optional

from src.config import Config
from .loader import PAD_VALUE


def flow_collate_fn(batch):
    """
    有监督学习的 collate 函数。
    
    Args:
        batch: list of (x[T,F], label)
        
    Returns:
        tuple: (x, attn_mask, labels)
            - x: [B, T, F] 输入特征
            - attn_mask: [B, T] (1 = valid, 0 = pad)
            - labels: [B] 标签
    """
    xs, labels = [], []
    cfg_t = Config.training
    for sample in batch:
        if sample[0] is not None:  # 只有有效样本才加入
            if cfg_t.TASK in {"cls", "attention_vis", "analysis", "open_set_tls120", "extract_emb"}:
                x, label = sample
            else:
                x = sample[0]
                label = torch.tensor(-1).long()  # MVM 不需要标签，填充 -1
            xs.append(x)
            labels.append(label)
        else:
            print(f"Skipping None sample: {sample}")

    # 如果没有有效样本，则返回 None
    if len(xs) == 0:
        print("Warning: No valid samples in batch!")
        return None

    x = torch.stack(xs, dim=0)        # [B, T, F]
    labels = torch.stack(labels, 0)   # [B]

    # 简单构造 mask：若这一行（某个包）所有特征都为 PAD_VALUE，则认为是 padding
    with torch.no_grad():
        pad_row = torch.all(x == PAD_VALUE, dim=-1)  # [B, T]
        attn_mask = (~pad_row)             # 1 = valid, 0 = pad

    return x, attn_mask, labels


def unsupervised_collate_fn(batch):
    """
    无监督学习的 collate 函数。
    
    Args:
        batch: list of (x[T, F],)
        
    Returns:
        tuple: (x, attn_mask)
            - x: [B, T, F] 输入特征
            - attn_mask: [B, T] (True = valid, False = pad)
    """
    xs = []
    for sample in batch:
        if sample[0] is not None:
            xs.append(sample[0])
    
    if len(xs) == 0:
        print("Warning: No valid samples in batch!")
        return None
    
    x = torch.stack(xs, dim=0)  # [B, T, F]
    
    # 构造 mask：若这一行所有特征都为 PAD_VALUE，则认为是 padding
    with torch.no_grad():
        pad_row = torch.all(x == PAD_VALUE, dim=-1)  # [B, T]
        attn_mask = (~pad_row)  # True = valid, False = pad
    
    return x, attn_mask


def create_padding_mask(x: torch.Tensor, pad_value: float = PAD_VALUE) -> torch.Tensor:
    """
    从输入张量创建 padding mask
    
    Args:
        x: 输入张量 [B, T, F] 或 [B, T]
        pad_value: 填充值
        
    Returns:
        torch.Tensor: padding mask [B, T]，True 表示有效位置
    """
    if x.dim() == 3:
        pad_row = torch.all(x == pad_value, dim=-1)  # [B, T]
    else:
        pad_row = (x == pad_value)
    return ~pad_row  # True = valid
