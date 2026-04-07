"""
数据加载模块

提供 CSV 和 NPY 文件的加载功能，包括：
- CSV 文件解析和矩阵转换
- 前/中/后抽样策略
- NPY 数据加载和拼接
"""

import os
import glob
import numpy as np
import pandas as pd
from typing import List, Optional

from src.config import Config, FEATURE_COLUMNS


PAD_VALUE = -1.0


def parse_cell_value(x):
    """
    把 CSV 里的一格值转 float:
    - [PAD] / "" / None -> NaN
    - "269,241" -> 取第一个数字 269
    - "0x124" 这种 hex -> 转成十进制 float
    - 正常数字字符串 -> float
    """
    if isinstance(x, (int, float)):
        return float(x)

    if not isinstance(x, str):
        return np.nan

    s = x.strip()

    if s == "" or s.upper() == "[PAD]":
        return np.nan

    # 处理逗号形式 "269,241"
    if "," in s:
        s = s.strip('"').strip("'")
        first = s.split(",")[0]
        try:
            return float(first)
        except ValueError:
            return np.nan

    # 处理十六进制
    if s.startswith(("0x", "0X")):
        try:
            return float(int(s, 16))
        except ValueError:
            return np.nan

    # 普通数字字符串
    try:
        return float(s)
    except ValueError:
        return np.nan


def select_early_middle_late_indices(L: int, x: int, y: int, z: int) -> np.ndarray:
    """
    给定总长度 L 和 (x, y, z)，返回要保留的下标：
      - 前 x 个
      - 中间均匀采样 y 个
      - 最后 z 个
    如果 L <= x+y+z，则直接返回 [0..L-1]，后面再 PAD。
    """
    T = x + y + z

    if L <= T:
        return np.arange(0, L)
    
    # 前 x
    early_idx = np.arange(0, x)

    # 后 z
    late_idx = np.arange(L - z, L)

    # 中间区域 [x, L - z)
    mid_start = x
    mid_end = L - z
    mid_idx = np.linspace(mid_start, mid_end - 1, num=y, dtype=int)

    idx = np.concatenate([early_idx, mid_idx, late_idx])
    return idx


def load_flow_csv_as_matrix(
    csv_path: str,
    x: int,
    y: int,
    z: int,
    feature_cols: Optional[List[str]] = None,
    pad_value: float = PAD_VALUE
) -> Optional[np.ndarray]:
    """
    从一个 flow CSV 读出数据，按"前 x + 中 y + 后 z"抽样，
    如果长度 < T (x + y + z)，直接舍去。返回形状为 [T, F] 的有效矩阵。
    
    Args:
        csv_path: CSV 文件路径
        x: 前 x 个包
        y: 中间 y 个包
        z: 后 z 个包
        feature_cols: 特征列名列表，默认使用 FEATURE_COLUMNS
        pad_value: 填充值
        
    Returns:
        np.ndarray: 形状为 [T, F] 的矩阵，如果长度不足则返回 None
    """
    feature_cols = feature_cols or FEATURE_COLUMNS
    T = x + y + z

    df = pd.read_csv(csv_path)

    # 确保每个需要的特征列存在，不存在就填 [PAD]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = "[PAD]"

    # 固定列顺序
    df = df[feature_cols]

    # 逐列解析成 float
    for col in feature_cols:
        df[col] = df[col].apply(parse_cell_value)

    # NaN / inf -> pad_value
    arr = df.to_numpy(dtype=np.float32)
    arr = np.nan_to_num(arr, nan=pad_value, posinf=pad_value, neginf=pad_value)

    L, F = arr.shape

    # 选 indices
    idx = select_early_middle_late_indices(L, x, y, z)
    if len(idx) < T:
        # padding
        return arr[idx]  # [L, F], 后面由 Dataset 负责 padding
    arr_sel = arr[idx]        # [L_sel, F]
    L_sel = arr_sel.shape[0]

    # 如果长度符合要求，返回有效的数据
    return arr_sel  # [T, F]


def load_flow_csv_as_matrix_mvm(
    csv_path: str,
    x: int,
    y: int,
    z: int,
    feature_cols: Optional[List[str]] = None,
    pad_value: float = PAD_VALUE
) -> np.ndarray:
    """
    从一个 flow CSV 读取数据，解析为 float，并按固定长度 T = x+y+z 分组：
    - 每 T 行组成一个 group
    - 最后一个 group 不足 T 则 PAD
    返回形状 [G, T, F] 的 numpy 数组
    
    Args:
        csv_path: CSV 文件路径
        x: 前 x 个包
        y: 中间 y 个包
        z: 后 z 个包
        feature_cols: 特征列名列表，默认使用 FEATURE_COLUMNS
        pad_value: 填充值
        
    Returns:
        np.ndarray: 形状为 [G, T, F] 的矩阵
    """
    feature_cols = feature_cols or FEATURE_COLUMNS
    T = x + y + z

    df = pd.read_csv(csv_path)

    # 1) 缺列补 PAD
    for col in feature_cols:
        if col not in df.columns:
            df[col] = "[PAD]"

    # 固定列顺序
    df = df[feature_cols]

    # 2) 单元格解析
    for col in feature_cols:
        df[col] = df[col].apply(parse_cell_value)

    # NaN/inf 处理
    arr = df.to_numpy(dtype=np.float32)
    arr = np.nan_to_num(arr, nan=pad_value, posinf=pad_value, neginf=pad_value)

    L, F = arr.shape
    num_groups = (L + T - 1) // T  # ceil(L / T)

    # 3) 创建输出矩阵 (G, T, F)
    out = np.full((num_groups, T, F), pad_value, dtype=np.float32)

    # 4) 复制到每个 group
    for i in range(num_groups):
        start = i * T
        end = min((i + 1) * T, L)
        length = end - start
        out[i, :length, :] = arr[start:end, :]

    return out


def load_npy_data(x_path: str, y_path: Optional[str] = None) -> tuple:
    """
    从 NPY 文件加载数据
    
    Args:
        x_path: X 数据文件路径
        y_path: Y 数据文件路径（可选）
        
    Returns:
        tuple: (X, y) 或 (X, None)
    """
    X = np.load(x_path)
    y = np.load(y_path) if y_path else None
    return X, y


def concatenate_npy_files(file_list: List[str], axis: int = 0) -> np.ndarray:
    """
    拼接多个 NPY 文件
    
    Args:
        file_list: NPY 文件路径列表
        axis: 拼接轴
        
    Returns:
        np.ndarray: 拼接后的数组
    """
    arrays = [np.load(f) for f in file_list]
    return np.concatenate(arrays, axis=axis)
