"""
无监督学习的 Flow Matrix Dataset
用于自监督预训练（如 MVM、对比学习等）
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ==========================
# 配置
# ==========================
PAD_VALUE = -1.0


# ==========================
# 工具函数
# ==========================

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


def select_early_middle_late_indices(L, x, y, z):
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


def load_flow_csv_as_matrix(csv_path, x, y, z, feature_cols, pad_value=PAD_VALUE):
    """
    从一个 flow CSV 读出数据，按"前 x + 中 y + 后 z"抽样。
    返回形状为 [L_sel, F] 的矩阵（可能 < T，由调用者负责 padding）。
    """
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
    arr_sel = arr[idx]  # [L_sel, F]

    return arr_sel


# ==========================
# 无监督 Dataset
# ==========================

class UnsupervisedFlowMatrixDataset(Dataset):
    """
    无监督学习的流矩阵数据集。
    
    目录结构：
      root_dir/
        class_a/
          flow_0001.csv
          ...
        class_b/
          ...
        或者直接：
        flow_0001.csv
        flow_0002.csv
        ...
    
    不需要标签，只加载流数据用于自监督预训练。
    """

    def __init__(self, root_dir, x, y, z,
                 feature_cols,
                 min_packets=1,
                 max_samples=None,
                 cache_in_memory=False,
                 verbose=True):
        """
        :param root_dir: 数据根目录
        :param x, y, z: 前/中/后包数，T = x + y + z
        :param feature_cols: 特征列名列表
        :param min_packets: 最小包数，少于此数的流会被跳过
        :param max_samples: 最大样本数（用于调试或限制数据量），None 表示不限制
        :param cache_in_memory: 是否预加载到内存
        :param verbose: 是否打印统计信息
        """
        self.root_dir = root_dir
        self.x, self.y, self.z = x, y, z
        self.T = x + y + z
        self.feature_cols = feature_cols
        self.min_packets = min_packets
        self.max_samples = max_samples
        self.cache_in_memory = cache_in_memory
        self.verbose = verbose
        
        self.samples = []  # list of csv_path
        self._build_index()
        
        self.cache = {} if cache_in_memory else None

    def _build_index(self):
        """扫描目录，构建样本索引"""
        # 递归查找所有 CSV 文件
        csv_files = glob.glob(os.path.join(self.root_dir, "**", "*.csv"), recursive=True)
        csv_files = sorted(csv_files)
        
        if self.verbose:
            print(f"[UnsupervisedFlowMatrixDataset] Found {len(csv_files)} CSV files in {self.root_dir}")
        
        valid_count = 0
        skipped_count = 0
        
        for csv_path in csv_files:
            # 快速检查文件行数（不完全加载）
            try:
                with open(csv_path, 'r') as f:
                    # 计算行数（减去 header）
                    line_count = sum(1 for _ in f) - 1
                
                if line_count < self.min_packets:
                    skipped_count += 1
                    continue
                
                self.samples.append(csv_path)
                valid_count += 1
                
                # 检查是否达到最大样本数
                if self.max_samples and valid_count >= self.max_samples:
                    break
                    
            except Exception as e:
                if self.verbose:
                    print(f"Warning: Error reading {csv_path}: {e}")
                skipped_count += 1
                continue
        
        if self.verbose:
            print(f"[UnsupervisedFlowMatrixDataset] Valid samples: {len(self.samples)}")
            print(f"[UnsupervisedFlowMatrixDataset] Skipped (too short or error): {skipped_count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        csv_path = self.samples[idx]
        
        # 检查缓存
        if self.cache is not None and idx in self.cache:
            x_mat = self.cache[idx]
        else:
            x_mat = load_flow_csv_as_matrix(
                csv_path,
                self.x, self.y, self.z,
                feature_cols=self.feature_cols,
                pad_value=PAD_VALUE,
            )  # [L_sel, F]
            
            # Padding 到 T
            if x_mat.shape[0] < self.T:
                x_mat_padded = np.full((self.T, x_mat.shape[1]), PAD_VALUE, dtype=np.float32)
                x_mat_padded[:x_mat.shape[0], :] = x_mat
                x_mat = x_mat_padded
            
            if self.cache is not None:
                self.cache[idx] = x_mat
        
        x = torch.from_numpy(x_mat).float()  # [T, F]
        
        return (x,)  # 返回 tuple 以保持与有监督版本一致


class UnsupervisedMultiDirFlowDataset(Dataset):
    """
    支持从多个目录加载无监督数据。
    可以指定每个目录的采样权重或最大样本数。
    """
    
    def __init__(self, dir_list, x, y, z,
                 feature_cols,
                 min_packets=1,
                 samples_per_dir=None,
                 cache_in_memory=False,
                 verbose=True):
        """
        :param dir_list: 目录列表，例如 ['/path/to/dataset1', '/path/to/dataset2']
        :param x, y, z: 前/中/后包数
        :param feature_cols: 特征列名列表
        :param min_packets: 最小包数
        :param samples_per_dir: 每个目录最多采样多少，None 表示全部
        :param cache_in_memory: 是否预加载到内存
        :param verbose: 是否打印统计信息
        """
        self.x, self.y, self.z = x, y, z
        self.T = x + y + z
        self.feature_cols = feature_cols
        self.min_packets = min_packets
        self.cache_in_memory = cache_in_memory
        self.verbose = verbose
        
        self.samples = []  # list of csv_path
        self.dir_stats = {}  # 每个目录的统计
        
        for dir_path in dir_list:
            self._add_directory(dir_path, samples_per_dir)
        
        if verbose:
            print(f"[UnsupervisedMultiDirFlowDataset] Total samples: {len(self.samples)}")
            for dir_path, count in self.dir_stats.items():
                print(f"  - {dir_path}: {count} samples")
        
        self.cache = {} if cache_in_memory else None

    def _add_directory(self, dir_path, max_samples):
        """添加一个目录的样本"""
        csv_files = glob.glob(os.path.join(dir_path, "**", "*.csv"), recursive=True)
        csv_files = sorted(csv_files)
        
        count = 0
        for csv_path in csv_files:
            try:
                with open(csv_path, 'r') as f:
                    line_count = sum(1 for _ in f) - 1
                
                if line_count < self.min_packets:
                    continue
                
                self.samples.append(csv_path)
                count += 1
                
                if max_samples and count >= max_samples:
                    break
                    
            except Exception:
                continue
        
        self.dir_stats[dir_path] = count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        csv_path = self.samples[idx]
        
        if self.cache is not None and idx in self.cache:
            x_mat = self.cache[idx]
        else:
            x_mat = load_flow_csv_as_matrix(
                csv_path,
                self.x, self.y, self.z,
                feature_cols=self.feature_cols,
                pad_value=PAD_VALUE,
            )
            
            if x_mat.shape[0] < self.T:
                x_mat_padded = np.full((self.T, x_mat.shape[1]), PAD_VALUE, dtype=np.float32)
                x_mat_padded[:x_mat.shape[0], :] = x_mat
                x_mat = x_mat_padded
            
            if self.cache is not None:
                self.cache[idx] = x_mat
        
        x = torch.from_numpy(x_mat).float()
        return (x,)


# ==========================
# Collate 函数
# ==========================

def unsupervised_collate_fn(batch):
    """
    无监督学习的 collate 函数。
    
    batch: list of (x[T, F],)
    输出：
      x: [B, T, F]
      attn_mask: [B, T]  (1 = valid, 0 = pad)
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


# ==========================
# 从 Npy 加载的无监督 Dataset
# ==========================

class UnsupervisedNpyFlowDataset(Dataset):
    """
    从预处理好的 npy 文件加载无监督数据。
    """
    
    def __init__(self, x_path):
        """
        :param x_path: X 数据的 npy 文件路径，形状 [N, T, F]
        """
        self.X = np.load(x_path)
        print(f"[UnsupervisedNpyFlowDataset] Loaded X with shape: {self.X.shape}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]).float(),)