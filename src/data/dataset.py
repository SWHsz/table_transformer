"""
Dataset 模块

提供有监督和无监督的 PyTorch Dataset 实现：
- ISCXVPN_FlowMatrixDataset: 有监督数据集
- UnsupervisedFlowMatrixDataset: 无监督数据集
- UnsupervisedMultiDirFlowDataset: 多目录无监督数据集
- NpyFlowDataset: NPY 文件有监督数据集
- Unlabeled_NpyFlowDataset: NPY 文件无标签数据集
- UnsupervisedNpyFlowDataset: NPY 文件无监督数据集
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Dict, Tuple

from src.config import Config, FEATURE_COLUMNS
from .loader import parse_cell_value, select_early_middle_late_indices, load_flow_csv_as_matrix, PAD_VALUE


class ISCXVPN_FlowMatrixDataset(Dataset):
    """
    有监督学习的流矩阵数据集。
    
    目录结构假设：
      root_dir/
        vpn_aim_chat1a/
          flow_0001.csv
          ...
        vpn_bittorrent/
          ...
        ...

    子目录名先映射为应用类型，再映射为整数类别。
    """

    def __init__(
        self,
        root_dir: str,
        x: int,
        y: int,
        z: int,
        feature_cols: Optional[List[str]] = None,
        app_type_by_dir: Optional[Dict[str, str]] = None,
        app_label_map: Optional[Dict[str, int]] = None,
        cache_in_memory: bool = False
    ):
        """
        Args:
            root_dir: matrix 根目录
            x, y, z: 前/中/后包数，T = x + y + z
            feature_cols: 特征列名列表
            app_type_by_dir: dict: 目录名 -> 应用类型字符串
            app_label_map: dict: 应用类型字符串 -> 整数标签
            cache_in_memory: 是否把所有 flow 预加载到内存
        """
        self.root_dir = root_dir
        self.x, self.y, self.z = x, y, z
        self.T = x + y + z
        self.feature_cols = feature_cols or FEATURE_COLUMNS
        self.cache_in_memory = cache_in_memory
        
        self.app_type_by_dir = app_type_by_dir or {}
        self.app_label_map = app_label_map or {}
        self.samples = []   # list of (csv_path, label_idx)
        self._build_index()

        self.cache = {} if cache_in_memory else None

    def _build_index(self):
        label_count = {}
        class_dirs = [d for d in glob.glob(os.path.join(self.root_dir, "*"))
                    if os.path.isdir(d)]
        class_dirs = sorted(class_dirs)

        skipped = 0
        invalid_samples = 0

        for d in class_dirs:
            class_name = os.path.basename(d)  # e.g., "vpn_aim_chat1a"

            app_type = self.app_type_by_dir.get(class_name, None)
            if app_type is None:
                # 这个目录没定义应用类型，跳过
                skipped += 1
                continue

            if app_type not in self.app_label_map:
                raise ValueError(f"应用类型 {app_type} 没在 app_label_map 里定义！")

            label_idx = self.app_label_map[app_type]

            csv_files = glob.glob(os.path.join(d, "*.csv"))
            for csv_path in csv_files:
                # 加载该 CSV 样本，并检查它的长度是否符合要求
                x_mat = load_flow_csv_as_matrix(
                    csv_path,
                    self.x,
                    self.y,
                    self.z,
                    feature_cols=self.feature_cols,
                    pad_value=PAD_VALUE,
                )  # [T, F]

                if x_mat is None:
                    # 如果该样本长度小于 T，跳过并记录
                    invalid_samples += 1
                    continue  # 跳过该样本
                elif x_mat.shape[0] < self.T:
                    # padding到 T
                    x_mat_padded = np.full((self.T, x_mat.shape[1]), PAD_VALUE, dtype=np.float32)
                    x_mat_padded[:x_mat.shape[0], :] = x_mat
                    x_mat = x_mat_padded

                self.samples.append((csv_path, label_idx))
                if label_idx not in label_count:
                    label_count[label_idx] = 0
                label_count[label_idx] += 1

        print(f"[FlowMatrixDataset] Label distribution: {label_count}")
        print(f"[FlowMatrixDataset] Found {len(self.samples)} valid flows.")
        print(f"[FlowMatrixDataset] App label map: {self.app_label_map}")
        print(f"[FlowMatrixDataset] Skipped {skipped} dirs not in APP_TYPE_BY_DIR.")
        print(f"[FlowMatrixDataset] Skipped {invalid_samples} invalid samples due to length.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        csv_path, label_idx = self.samples[idx]

        x_mat = load_flow_csv_as_matrix(
            csv_path,
            self.x,
            self.y,
            self.z,
            feature_cols=self.feature_cols,
            pad_value=PAD_VALUE,
        )  # [T, F]

        # 检查流的长度是否符合要求
        if x_mat is None:
            return None  # 直接返回 None
        elif x_mat.shape[0] < self.T:
            # padding到 T
            x_mat_padded = np.full((self.T, x_mat.shape[1]), PAD_VALUE, dtype=np.float32)
            x_mat_padded[:x_mat.shape[0], :] = x_mat
            x_mat = x_mat_padded

        if self.cache_in_memory:
            self.cache[idx] = x_mat

        x = torch.from_numpy(x_mat)          # [T, F]
        label = torch.tensor(label_idx).long()

        return x, label

    def get_valid_sample(self, idx):
        """
        该函数用来获取有效样本，跳过长度不足的流
        """
        # 使用 while 循环来跳过无效的样本
        while True:
            x, label = self[idx]
            if x is not None:  # 如果样本有效
                return x, label
            idx += 1
            if idx >= len(self.samples):  # 遍历完所有样本后跳出
                raise StopIteration


class UnsupervisedFlowMatrixDataset(Dataset):
    """
    无监督学习的流矩阵数据集。
    用于自监督预训练（如 MVM、对比学习等）
    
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

    def __init__(
        self,
        root_dir: str,
        x: int,
        y: int,
        z: int,
        feature_cols: List[str],
        min_packets: int = 1,
        max_samples: Optional[int] = None,
        cache_in_memory: bool = False,
        verbose: bool = True
    ):
        """
        Args:
            root_dir: 数据根目录
            x, y, z: 前/中/后包数，T = x + y + z
            feature_cols: 特征列名列表
            min_packets: 最小包数，少于此数的流会被跳过
            max_samples: 最大样本数（用于调试或限制数据量），None 表示不限制
            cache_in_memory: 是否预加载到内存
            verbose: 是否打印统计信息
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
    
    def __init__(
        self,
        dir_list: List[str],
        x: int,
        y: int,
        z: int,
        feature_cols: List[str],
        min_packets: int = 1,
        samples_per_dir: Optional[int] = None,
        cache_in_memory: bool = False,
        verbose: bool = True
    ):
        """
        Args:
            dir_list: 目录列表，例如 ['/path/to/dataset1', '/path/to/dataset2']
            x, y, z: 前/中/后包数
            feature_cols: 特征列名列表
            min_packets: 最小包数
            samples_per_dir: 每个目录最多采样多少，None 表示全部
            cache_in_memory: 是否预加载到内存
            verbose: 是否打印统计信息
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

    def _add_directory(self, dir_path: str, max_samples: Optional[int]):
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


class NpyFlowDataset(Dataset):
    """
    从预处理好的 NPY 文件加载有监督数据。
    """
    
    def __init__(self, x_path: str, y_path: str):
        """
        Args:
            x_path: X 数据文件路径，形状 [N, T, F]
            y_path: Y 数据文件路径，形状 [N]
        """
        self.X = np.load(x_path)     # [N, T, F]
        self.y = np.load(y_path)     # [N]
        
        # 获取 MVM 特征索引
        cfg_p = Config.pretrain
        self.mvm_idx = cfg_p.MVM_FEATURE_IDX

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        # 除了MVM_IDX都赋值为PAD_VALUE
        x_sample = self.X[idx].copy()  # [T, F]
        mask = np.ones_like(x_sample, dtype=bool)  # 初始化全True
        mask[:, self.mvm_idx] = False  # MVM_IDX位置设为False
        x_sample[mask] = PAD_VALUE  # 非MVM_IDX位置赋值为PAD_VALUE
        self.X[idx] = x_sample
        return (
            torch.from_numpy(self.X[idx]).float(),
            torch.tensor(self.y[idx]).long()
        )


class Unlabeled_NpyFlowDataset(Dataset):
    """
    从预处理好的 NPY 文件加载无标签数据。
    """
    
    def __init__(self, x_path: str):
        """
        Args:
            x_path: X 数据文件路径，形状 [N, T, F]
        """
        self.X = np.load(x_path)     # [N, T, F]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]).float(),
        )


class UnsupervisedNpyFlowDataset(Dataset):
    """
    从预处理好的 npy 文件加载无监督数据。
    """
    
    def __init__(self, x_path: str):
        """
        Args:
            x_path: X 数据的 npy 文件路径，形状 [N, T, F]
        """
        self.X = np.load(x_path)
        print(f"[UnsupervisedNpyFlowDataset] Loaded X with shape: {self.X.shape}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (torch.from_numpy(self.X[idx]).float(),)
