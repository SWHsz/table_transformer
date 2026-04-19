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
import math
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


class FlattenedByteSequenceDataset(Dataset):
    """
    将流量数据转换为扁平化字节序列的数据集。
    
    将 [N, T, F] 的流量数据按真实网络包头结构打包为字节序列。
    模拟真实包头的字节布局，多个字段按位打包共享字节。
    
    处理流程：
    1. 从 NPY 文件加载数据 [N, T, F]
    2. 按真实包头结构打包每个包的特征：
       - Frame: frame.time_delta (uint16, 2 bytes)
       - IP Layer: version+hdr_len (1 byte), dscp (1 byte), len (2 bytes), 
                   flags+frag_offset (2 bytes), proto (1 byte)
       - TCP Layer: len (2 bytes), hdr_len (1 byte), flags (1 byte), 
                    time_delta (2 bytes), segment (2 bytes), segment.count (2 bytes)
       - UDP Layer: length (2 bytes)
       - Other: direction (1 byte)
    3. 每包总计 22 字节，20 包 = 440 tokens
    
    输出格式：
    - byte_sequence: [T * BYTES_PER_PACKET] LongTensor，值范围 [0, 256]
      （0-255 为字节值，256 为 PAD token）
    - label: LongTensor
    """
    
    PAD_TOKEN_ID = 256  # 特殊的 padding token ID
    BYTES_PER_PACKET = 22  # 每包打包后的字节数
    
    def __init__(self, x_path: str, y_path: str, mvm_feature_names: List[str], 
                 all_feature_names: List[str], num_packets: int = 20):
        """
        Args:
            x_path: flows_X.npy 路径，形状 [N, T, F]
            y_path: flows_y.npy 路径，形状 [N]
            mvm_feature_names: 要提取的 MVM 特征名称列表（23个），保留参数保持接口兼容
            all_feature_names: 完整特征名称列表（56个），用于计算索引和位打包
            num_packets: 使用的包数量（默认20）
        """
        # 加载原始数据
        self.X = np.load(x_path)  # [N, T, F]
        self.y = np.load(y_path)  # [N]
        self.num_samples = self.X.shape[0]
        self.num_packets = min(num_packets, self.X.shape[1])
        
        # 存储完整特征名到索引的映射（用于位打包时查找特征值）
        self.feature_name_to_idx = {name: idx for idx, name in enumerate(all_feature_names)}
        
        # 保留 mvm_feature_names 以保持接口兼容
        self.mvm_feature_names = mvm_feature_names
        
        print(f"[FlattenedByteSequenceDataset] Loaded X with shape: {self.X.shape}")
        print(f"[FlattenedByteSequenceDataset] Sequence length: {self.num_packets} packets")
        print(f"[FlattenedByteSequenceDataset] Bytes per packet: {self.BYTES_PER_PACKET}")
        print(f"[FlattenedByteSequenceDataset] Output token sequence length: {self.num_packets * self.BYTES_PER_PACKET}")
        
        # 预计算所有样本的字节序列
        self.byte_sequences = []
        self.labels = []
        self._preprocess_all_samples()
    
    def _float_to_uint16_bytes(self, value: float) -> Tuple[int, int]:
        """将 float 值量化为 uint16 并返回 (high_byte, low_byte)"""
        if value < 0:
            return (0, 0)
        clamped = int(max(0, min(65535, value)))
        return ((clamped >> 8) & 0xFF, clamped & 0xFF)
    
    def _float_to_uint8(self, value: float) -> int:
        """将 float 值量化为 uint8"""
        if value < 0:
            return 0
        return int(max(0, min(255, value)))
    
    def _is_pad_packet(self, packet_features: np.ndarray) -> bool:
        """检查整个包是否为 padding"""
        return np.all(packet_features < 0)
    
    def _pack_packet_to_bytes(self, packet_raw: np.ndarray) -> List[int]:
        """
        将单个包的特征值按真实包头布局打包为字节序列。
        
        Args:
            packet_raw: np.ndarray，该包的所有特征值 [F]
            
        Returns:
            List[int]: 字节列表，每个值 0-255
        """
        byte_seq = []
        
        # 通过特征名获取值的辅助函数
        def fval(name):
            idx = self.feature_name_to_idx.get(name, -1)
            if idx < 0 or idx >= packet_raw.shape[0]:
                return 0.0
            v = packet_raw[idx]
            return 0.0 if v < 0 else float(v)
        
        # === Frame ===
        # frame.time_delta → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('frame.time_delta'))
        byte_seq.extend([h, l])
        
        # === IP Layer ===
        # ip.version(4bit) | ip.hdr_len(4bit) → 1 byte
        version = int(fval('ip.version')) & 0x0F
        hdr_len = int(fval('ip.hdr_len')) & 0x0F
        byte_seq.append((version << 4) | hdr_len)
        
        # ip.dsfield.dscp → 1 byte
        byte_seq.append(self._float_to_uint8(fval('ip.dsfield.dscp')))
        
        # ip.len → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('ip.len'))
        byte_seq.extend([h, l])
        
        # ip.flags.mf(1bit) + ip.frag_offset(13bit) → uint16 (2 bytes)
        mf = int(fval('ip.flags.mf')) & 0x01
        frag = int(fval('ip.frag_offset')) & 0x1FFF
        combined = (mf << 13) | frag
        byte_seq.extend([(combined >> 8) & 0xFF, combined & 0xFF])
        
        # ip.proto → 1 byte
        byte_seq.append(self._float_to_uint8(fval('ip.proto')))
        
        # === TCP Layer ===
        # tcp.len → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('tcp.len'))
        byte_seq.extend([h, l])
        
        # tcp.hdr_len → 1 byte
        byte_seq.append(self._float_to_uint8(fval('tcp.hdr_len')))
        
        # 8 TCP flags packed into 1 byte
        flags = 0
        flags |= (int(fval('tcp.flags.res')) & 1) << 7
        flags |= (int(fval('tcp.flags.cwr')) & 1) << 6
        flags |= (int(fval('tcp.flags.urg')) & 1) << 5
        flags |= (int(fval('tcp.flags.ack')) & 1) << 4
        flags |= (int(fval('tcp.flags.push')) & 1) << 3
        flags |= (int(fval('tcp.flags.reset')) & 1) << 2
        flags |= (int(fval('tcp.flags.syn')) & 1) << 1
        flags |= (int(fval('tcp.flags.fin')) & 1)
        byte_seq.append(flags)
        
        # tcp.time_delta → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('tcp.time_delta'))
        byte_seq.extend([h, l])
        
        # tcp.segment → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('tcp.segment'))
        byte_seq.extend([h, l])
        
        # tcp.segment.count → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('tcp.segment.count'))
        byte_seq.extend([h, l])
        
        # === UDP Layer ===
        # udp.length → uint16 (2 bytes)
        h, l = self._float_to_uint16_bytes(fval('udp.length'))
        byte_seq.extend([h, l])
        
        # === Other ===
        # direction → 1 byte
        byte_seq.append(self._float_to_uint8(fval('direction')))
        
        return byte_seq
    
    def _preprocess_all_samples(self):
        """预处理所有样本，将特征按真实包头结构转换为字节序列。"""
        seq_length = self.num_packets * self.BYTES_PER_PACKET
        
        for i in range(self.num_samples):
            byte_seq = []
            
            for p in range(self.num_packets):
                # 获取该包的所有特征
                packet_raw = self.X[i, p, :]
                
                # 检查是否为 padding 包
                if self._is_pad_packet(packet_raw):
                    byte_seq.extend([self.PAD_TOKEN_ID] * self.BYTES_PER_PACKET)
                    continue
                
                # 打包该包为字节序列
                packet_bytes = self._pack_packet_to_bytes(packet_raw)
                byte_seq.extend(packet_bytes)
            
            # 转为 LongTensor
            byte_tensor = torch.tensor(byte_seq, dtype=torch.long)
            label_tensor = torch.tensor(self.y[i], dtype=torch.long)
            
            self.byte_sequences.append(byte_tensor)
            self.labels.append(label_tensor)
        
        print(f"[FlattenedByteSequenceDataset] Preprocessed {self.num_samples} samples")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        Returns:
            tuple: (byte_sequence_tensor, label_tensor)
                - byte_sequence_tensor: [seq_length] LongTensor，值范围 [0, 256]
                - label_tensor: scalar LongTensor
        """
        return (self.byte_sequences[idx], self.labels[idx])


class FlattenedPerDimTokenDataset(Dataset):
    """
    消融实验对照：每个 MVM 特征维度直接量化为一个 token (0-255)。
    
    与 FlattenedByteSequenceDataset 的区别：
    - FlattenedByteSequenceDataset: 按真实包头布局位级打包，22 bytes/packet
    - FlattenedPerDimTokenDataset: 每个特征 = 1 个 token，23 tokens/packet
    
    每包 23 个 token，20 包 → 460 tokens
    """
    PAD_TOKEN_ID = 256
    
    def __init__(self, x_path, y_path, mvm_feature_names, all_feature_names, num_packets=20):
        """
        Args:
            x_path: flows_X.npy 路径，形状 [N, T, F]
            y_path: flows_y.npy 路径，形状 [N]
            mvm_feature_names: 要提取的 MVM 特征名称列表（23个）
            all_feature_names: 完整特征名称列表（56个），用于计算索引
            num_packets: 使用的包数量（默认20）
        """
        # 加载原始数据
        self.X = np.load(x_path)  # [N, T, F]
        self.y = np.load(y_path)  # [N]
        self.num_samples = self.X.shape[0]
        self.num_packets = min(num_packets, self.X.shape[1])
        
        # 计算 MVM 特征索引
        self.feature_name_to_idx = {name: idx for idx, name in enumerate(all_feature_names)}
        self.mvm_feature_indices = [
            self.feature_name_to_idx[name] for name in mvm_feature_names
            if name in self.feature_name_to_idx
        ]
        
        if len(self.mvm_feature_indices) != len(mvm_feature_names):
            missing = set(mvm_feature_names) - set(all_feature_names)
            print(f"[WARNING] Missing features: {missing}")
        
        print(f"[FlattenedPerDimTokenDataset] Loaded X with shape: {self.X.shape}")
        print(f"[FlattenedPerDimTokenDataset] Sequence length: {self.num_packets} packets")
        print(f"[FlattenedPerDimTokenDataset] Features per packet: {len(self.mvm_feature_indices)}")
        print(f"[FlattenedPerDimTokenDataset] Output token sequence length: {self.num_packets * len(self.mvm_feature_indices)}")
        
        # 预计算所有样本的 token 序列
        self.token_sequences = []
        self.labels = []
        self._preprocess_all_samples()
    
    def _preprocess_all_samples(self):
        """预处理所有样本，将每个特征维度量化为一个 token。"""
        num_features = len(self.mvm_feature_indices)
        seq_length = self.num_packets * num_features
        
        for i in range(self.num_samples):
            token_seq = []
            
            # 分两步索引：先取前 num_packets 行，再取 MVM 特征列
            sample_packets = self.X[i, :self.num_packets, :]  # [num_packets, F]
            sample_features = sample_packets[:, self.mvm_feature_indices]  # [num_packets, num_features]
            
            for p in range(self.num_packets):
                for f in range(num_features):
                    value = sample_features[p, f]
                    if value < 0:
                        # PAD 值
                        token_seq.append(self.PAD_TOKEN_ID)
                    else:
                        # 量化为 0-255
                        token = int(max(0, min(255, value)))
                        token_seq.append(token)
            
            # 转为 LongTensor
            token_tensor = torch.tensor(token_seq, dtype=torch.long)
            label_tensor = torch.tensor(self.y[i], dtype=torch.long)
            
            self.token_sequences.append(token_tensor)
            self.labels.append(label_tensor)
        
        print(f"[FlattenedPerDimTokenDataset] Preprocessed {self.num_samples} samples")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        Returns:
            tuple: (token_sequence_tensor, label_tensor)
                - token_sequence_tensor: [seq_length] LongTensor，值范围 [0, 256]
                - label_tensor: scalar LongTensor
        """
        return (self.token_sequences[idx], self.labels[idx])


class FlattenedBitSequenceDataset(Dataset):
    """
    比特级特征数据集：将特征按真实包头字段比特宽度展开。
    
    支持两种模式：
    - mvm23模式：23个MVM特征，每包 161 bits，20 包 → 3220 bits/tokens
    - full56模式：全部56个特征，每包 702 bits，20 包 → 14040 bits/tokens
    
    值域：{0, 1, 2(PAD)}
    
    MVM23比特布局（共 161 bits/packet）：
    | # | 字段 | 特征名 | 比特数 |
    |---|------|--------|--------|
    | 1 | Frame IAT | frame.time_delta | 16 (对数量化) |
    | 2 | IP Version | ip.version | 4 |
    | 3 | IP Header Len | ip.hdr_len | 4 |
    | 4 | IP DSCP | ip.dsfield.dscp | 6 |
    | 5 | IP Total Len | ip.len | 16 |
    | 6 | IP MF Flag | ip.flags.mf | 1 |
    | 7 | IP Frag Offset | ip.frag_offset | 13 |
    | 8 | IP Protocol | ip.proto | 8 |
    | 9 | TCP Length | tcp.len | 16 |
    | 10 | TCP Header Len | tcp.hdr_len | 4 |
    | 11 | TCP Flags ×8 | res/cwr/urg/ack/push/reset/syn/fin | 8 |
    | 12 | TCP IAT | tcp.time_delta | 16 (对数量化) |
    | 13 | TCP Segment | tcp.segment | 16 |
    | 14 | TCP Seg Count | tcp.segment.count | 16 |
    | 15 | UDP Length | udp.length | 16 |
    | 16 | Direction | direction | 1 |
    """
    
    # MVM23 模式的常量
    MVM23_BITS_PER_PACKET = 161
    PAD_TOKEN_ID = 2  # 注意：PAD是2，不是256（因为值域只有0/1/2）
    
    # MVM23Plus 模式的额外特征 (在 MVM23 基础上追加)
    # (feature_name, num_bits, encoding_type)
    MVM23PLUS_EXTRA_FEATURES = [
        # ('ip.id',          16, 'int'),
        # ('tcp.seq',        16, 'norm16'),
        # ('tcp.nxtseq',     16, 'norm16'),
        # ('tcp.ack',        16, 'norm16'),
        ('tcp.checksum',   16, 'int'),
    ]
    MVM23PLUS_BITS_PER_PACKET = 161 + 16  # 241
    
    # 全部56个特征的比特布局 (feature_name, num_bits, encoding_type)
    # encoding_type: 'flag'(1bit), 'int'(取整), 'norm16'(归一化[0,1]→uint16), 'raw32'(大整数→uint32), 'iat_log'(对数量化)
    FULL_FEATURE_LAYOUT = [
        # === Frame Layer ===
        ('frame.encap_type',              4,  'int'),
        ('frame.time_epoch',             32,  'raw32'),
        ('frame.time_delta',             16,  'norm16'),   # 归一化IAT
        ('frame.time_relative',          16,  'norm16'),
        ('frame.number',                 32,  'raw32'),
        ('frame.len',                    16,  'norm16'),
        ('frame.marked',                  1,  'flag'),
        # === IP Layer ===
        ('ip.version',                    4,  'int'),
        ('ip.hdr_len',                   16,  'norm16'),   # 归一化
        ('ip.dsfield',                    8,  'int'),
        ('ip.dsfield.dscp',               6,  'int'),
        ('ip.dsfield.ecn',                2,  'int'),
        ('ip.len',                       16,  'norm16'),   # 归一化
        ('ip.id',                        16,  'int'),
        ('ip.flags',                      2,  'int'),
        ('ip.flags.rb',                   1,  'flag'),
        ('ip.flags.df',                   1,  'flag'),
        ('ip.flags.mf',                   1,  'flag'),
        ('ip.frag_offset',               16,  'int'),
        ('ip.ttl',                       16,  'norm16'),   # 归一化
        ('ip.proto',                     16,  'norm16'),   # 归一化
        ('ip.checksum',                  16,  'int'),
        ('ip.checksum.status',            2,  'int'),
        # === TCP Layer ===
        ('tcp.stream',                   16,  'int'),
        ('tcp.len',                      16,  'int'),      # ALL_PAD → 全0
        ('tcp.seq',                      16,  'norm16'),
        ('tcp.nxtseq',                   16,  'norm16'),
        ('tcp.ack',                      16,  'norm16'),
        ('tcp.hdr_len',                  16,  'norm16'),   # 归一化
        ('tcp.flags',                    16,  'int'),
        ('tcp.flags.res',                 1,  'flag'),
        ('tcp.flags.cwr',                 1,  'flag'),
        ('tcp.flags.urg',                 1,  'flag'),
        ('tcp.flags.ack',                 1,  'flag'),
        ('tcp.flags.push',                1,  'flag'),
        ('tcp.flags.reset',               1,  'flag'),
        ('tcp.flags.syn',                 1,  'flag'),
        ('tcp.flags.fin',                 1,  'flag'),
        ('tcp.window_size',              16,  'norm16'),
        ('tcp.window_size_scalefactor',  16,  'int'),
        ('tcp.checksum',                 16,  'int'),
        ('tcp.checksum.status',           2,  'int'),
        ('tcp.urgent_pointer',            1,  'flag'),
        ('tcp.time_relative',            16,  'norm16'),
        ('tcp.time_delta',               16,  'norm16'),   # 归一化IAT
        ('tcp.analysis.bytes_in_flight', 16,  'int'),
        ('tcp.analysis.push_bytes_sent', 32,  'raw32'),
        ('tcp.segment',                  32,  'raw32'),
        ('tcp.segment.count',             4,  'int'),
        ('tcp.reassembled.length',       16,  'norm16'),
        # === UDP Layer ===
        ('udp.length',                   16,  'int'),      # ALL_PAD → 全0
        ('udp.checksum',                 16,  'int'),
        ('udp.checksum.status',           2,  'int'),
        ('udp.stream',                   32,  'raw32'),
        # === Other ===
        ('l4_payload_len',               16,  'norm16'),
        ('direction',                     1,  'flag'),
    ]
    
    # 计算 full56 模式的每包比特数 (应为 642)
    FULL56_BITS_PER_PACKET = sum(bits for _, bits, _ in FULL_FEATURE_LAYOUT)
    
    def __init__(self, x_path: str, y_path: str, mvm_feature_names: List[str], 
                 all_feature_names: List[str], num_packets: int = 20, 
                 use_all_features: bool = False, feature_mode: str = None):
        """
        Args:
            x_path: flows_X.npy 路径，形状 [N, T, F]
            y_path: flows_y.npy 路径，形状 [N]
            mvm_feature_names: 要提取的 MVM 特征名称列表（23个），保留参数保持接口兼容
            all_feature_names: 完整特征名称列表（56个），用于计算索引
            num_packets: 使用的包数量（默认20）
            use_all_features: 是否使用全部56个特征（已废弃，保留向后兼容）
            feature_mode: 特征模式，可选 'mvm23', 'mvm23plus', 'full56'（默认 'mvm23'）
        """
        # 加载原始数据
        self.X = np.load(x_path)  # [N, T, F]
        self.y = np.load(y_path)  # [N]
        self.num_samples = self.X.shape[0]
        self.num_packets = min(num_packets, self.X.shape[1])
        
        # 模式设置（向后兼容 use_all_features 参数）
        if feature_mode is not None:
            self.feature_mode = feature_mode
        elif use_all_features:
            self.feature_mode = 'full56'
        else:
            self.feature_mode = 'mvm23'
        
        # 根据模式设置 BITS_PER_PACKET
        if self.feature_mode == 'full56':
            self.BITS_PER_PACKET = self.FULL56_BITS_PER_PACKET
        elif self.feature_mode == 'mvm23plus':
            self.BITS_PER_PACKET = self.MVM23PLUS_BITS_PER_PACKET
        else:
            self.BITS_PER_PACKET = self.MVM23_BITS_PER_PACKET
        
        # 特征名 → 索引映射
        self.feature_name_to_idx = {name: idx for idx, name in enumerate(all_feature_names)}
        
        # 保留 mvm_feature_names 以保持接口兼容
        self.mvm_feature_names = mvm_feature_names
        
        print(f"[FlattenedBitSequenceDataset] Mode: {self.feature_mode}")
        print(f"[FlattenedBitSequenceDataset] Loaded X with shape: {self.X.shape}")
        print(f"[FlattenedBitSequenceDataset] Sequence length: {self.num_packets} packets")
        print(f"[FlattenedBitSequenceDataset] Bits per packet: {self.BITS_PER_PACKET}")
        print(f"[FlattenedBitSequenceDataset] Total sequence length: {self.num_packets * self.BITS_PER_PACKET}")
        
        # 预计算所有样本
        self.bit_sequences = []
        self.labels = []
        self._preprocess_all_samples()
    
    def _int_to_bits(self, value: int, num_bits: int) -> List[int]:
        """将整数转为指定位数的二进制列表（高位在前）"""
        value = max(0, min((1 << num_bits) - 1, int(value)))
        return [(value >> (num_bits - 1 - i)) & 1 for i in range(num_bits)]
    
    def _encode_iat_to_bits(self, value: float) -> List[int]:
        """
        将IAT值（秒）对数量化编码为16个比特。
        
        步骤：
        1. 转微秒: us = value * 1e6
        2. 对数映射: log_val = log2(us + 1)，范围约 [0, 20]
        3. 线性缩放: quantized = int(log_val / 20.0 * 65535)，clamp [0, 65535]
        4. 转16位二进制（高位在前）
        """
        if value <= 0:
            return [0] * 16
        us = value * 1e6
        log_val = math.log2(us + 1)
        quantized = int(log_val / 20.0 * 65535)
        quantized = max(0, min(65535, quantized))
        return self._int_to_bits(quantized, 16)
    
    def _preprocess_all_samples(self):
        """预处理所有样本，将特征按比特布局展开为二进制序列。"""
        seq_length = self.num_packets * self.BITS_PER_PACKET
        
        for i in range(self.num_samples):
            bit_seq = []
            
            for p in range(self.num_packets):
                packet_raw = self.X[i, p, :]
                
                if np.all(packet_raw < 0):  # PAD包
                    bit_seq.extend([self.PAD_TOKEN_ID] * self.BITS_PER_PACKET)
                    continue
                
                # 根据模式选择打包方法
                if self.feature_mode == 'full56':
                    bit_seq.extend(self._pack_packet_to_bits_full(packet_raw))
                elif self.feature_mode == 'mvm23plus':
                    # mvm23plus 模式：先获取 MVM 特征子集（未使用），再追加额外字段
                    bit_seq.extend(self._pack_packet_to_bits_mvm23plus(packet_raw, packet_raw))
                else:  # mvm23
                    bit_seq.extend(self._pack_packet_to_bits(packet_raw))
            
            self.bit_sequences.append(torch.tensor(bit_seq, dtype=torch.long))
            self.labels.append(torch.tensor(self.y[i], dtype=torch.long))
        
        print(f"[FlattenedBitSequenceDataset] Preprocessed {self.num_samples} samples")
    
    def _pack_packet_to_bits(self, packet_raw: np.ndarray) -> List[int]:
        """将单个包转为161-bit序列 (MVM23模式)"""
        
        def fval(name: str) -> float:
            idx = self.feature_name_to_idx.get(name, -1)
            if idx < 0 or idx >= packet_raw.shape[0]:
                return 0.0
            v = packet_raw[idx]
            return 0.0 if v < 0 else float(v)
        
        bits = []
        
        # frame.time_delta → 16 bits (对数量化)
        bits.extend(self._encode_iat_to_bits(fval('frame.time_delta')))
        
        # ip.version → 4 bits
        bits.extend(self._int_to_bits(int(fval('ip.version')), 4))
        
        # ip.hdr_len → 4 bits
        bits.extend(self._int_to_bits(int(fval('ip.hdr_len')), 4))
        
        # ip.dsfield.dscp → 6 bits
        bits.extend(self._int_to_bits(int(fval('ip.dsfield.dscp')), 6))
        
        # ip.len → 16 bits
        bits.extend(self._int_to_bits(int(fval('ip.len')), 16))
        
        # ip.flags.mf → 1 bit
        bits.append(int(fval('ip.flags.mf')) & 1)
        
        # ip.frag_offset → 13 bits
        bits.extend(self._int_to_bits(int(fval('ip.frag_offset')), 13))
        
        # ip.proto → 8 bits
        bits.extend(self._int_to_bits(int(fval('ip.proto')), 8))
        
        # tcp.len → 16 bits
        bits.extend(self._int_to_bits(int(fval('tcp.len')), 16))
        
        # tcp.hdr_len → 4 bits
        bits.extend(self._int_to_bits(int(fval('tcp.hdr_len')), 4))
        
        # tcp.flags: res, cwr, urg, ack, push, reset, syn, fin → 8 bits
        for flag_name in ['tcp.flags.res', 'tcp.flags.cwr', 'tcp.flags.urg', 
                          'tcp.flags.ack', 'tcp.flags.push', 'tcp.flags.reset',
                          'tcp.flags.syn', 'tcp.flags.fin']:
            bits.append(int(fval(flag_name)) & 1)
        
        # tcp.time_delta → 16 bits (对数量化)
        bits.extend(self._encode_iat_to_bits(fval('tcp.time_delta')))
        
        # tcp.segment → 16 bits
        bits.extend(self._int_to_bits(int(fval('tcp.segment')), 16))
        
        # tcp.segment.count → 16 bits
        bits.extend(self._int_to_bits(int(fval('tcp.segment.count')), 16))
        
        # udp.length → 16 bits
        bits.extend(self._int_to_bits(int(fval('udp.length')), 16))
        
        # direction → 1 bit
        bits.append(int(fval('direction')) & 1)
        
        assert len(bits) == self.MVM23_BITS_PER_PACKET, f"Expected {self.MVM23_BITS_PER_PACKET} bits, got {len(bits)}"
        return bits
    
    def _pack_packet_to_bits_mvm23plus(self, packet_features: np.ndarray, packet_raw: np.ndarray) -> List[int]:
        """
        MVM23 + 5个额外字段 = 241 bits/packet
        
        Args:
            packet_features: MVM23 特征子集 [23] (未使用，仅保持接口一致性)
            packet_raw: 全部56维特征 [F]，用于提取额外字段
            
        Returns:
            List[int]: 241 bits
        """
        # 先用现有方法得到 161 bits
        bits = self._pack_packet_to_bits(packet_raw)
        
        # 追加额外字段 (80 bits)
        for feat_name, num_bits, enc_type in self.MVM23PLUS_EXTRA_FEATURES:
            idx = self.feature_name_to_idx.get(feat_name, -1)
            if idx < 0 or idx >= packet_raw.shape[0]:
                val = 0.0
            else:
                val = float(packet_raw[idx])
                if val < 0:
                    val = 0.0
            
            if enc_type == 'int':
                bits.extend(self._int_to_bits(int(val), num_bits))
            elif enc_type == 'norm16':
                quantized = int(max(0, min(1.0, val)) * 65535)
                bits.extend(self._int_to_bits(quantized, 16))
        
        assert len(bits) == self.MVM23PLUS_BITS_PER_PACKET, f"Expected {self.MVM23PLUS_BITS_PER_PACKET} bits, got {len(bits)}"
        return bits
    
    def _pack_packet_to_bits_full(self, packet_raw: np.ndarray) -> List[int]:
        """
        将单个包按全部56个特征的比特布局打包 (full56模式)。
        总计 702 bits/packet。
        """
        bits = []
        
        for feat_name, num_bits, enc_type in self.FULL_FEATURE_LAYOUT:
            idx = self.feature_name_to_idx.get(feat_name, -1)
            if idx < 0 or idx >= packet_raw.shape[0]:
                val = 0.0
            else:
                val = float(packet_raw[idx])
                if val < 0:
                    val = 0.0
            
            if enc_type == 'flag':
                # 直接取 0/1，1 bit
                bits.append(int(val) & 1)
            elif enc_type == 'int':
                # 取整后转二进制，指定位数
                bits.extend(self._int_to_bits(int(val), num_bits))
            elif enc_type == 'norm16':
                # 归一化 [0,1] → uint16
                quantized = int(max(0, min(1.0, val)) * 65535)
                bits.extend(self._int_to_bits(quantized, 16))
            elif enc_type == 'raw32':
                # 大整数 → uint32
                quantized = int(max(0, min(4294967295, val)))
                bits.extend(self._int_to_bits(quantized, 32))
            elif enc_type == 'iat_log':
                # IAT 对数量化，16 bits（保留但full56模式不使用）
                bits.extend(self._encode_iat_to_bits(val))
        
        assert len(bits) == self.FULL56_BITS_PER_PACKET, f"Expected {self.FULL56_BITS_PER_PACKET} bits, got {len(bits)}"
        return bits
    
    def get_flat_numpy(self):
        """
        返回 [N, seq_length] 的 numpy 矩阵，供 XGBoost 使用。
        
        根据特征模式返回不同维度：
        - mvm23: [N, 3220]
        - mvm23plus: [N, 4820]
        - full56: [N, 12840]
        
        PAD位 (2) 被替换为 0。
        """
        all_bits = np.stack([seq.numpy() for seq in self.bit_sequences])
        # 将PAD token (2) 替换为 0
        all_bits[all_bits == self.PAD_TOKEN_ID] = 0
        all_labels = np.array([l.item() for l in self.labels])
        return all_bits, all_labels
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        Returns:
            tuple: (bit_sequence_tensor, label_tensor)
                - bit_sequence_tensor: [seq_length] LongTensor，值范围 [0, 1, 2]
                - label_tensor: scalar LongTensor
        """
        return (self.bit_sequences[idx], self.labels[idx])
