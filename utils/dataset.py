import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ==========================
# 1. 配置：特征列 & PAD 值
# ==========================

FEATURE_COLUMNS = [
    "frame.len",
    "frame.time_delta",
    "frame.time_relative",
    "ip.len",
    "ip.ttl",
    "ip.proto",
    "tcp.flags.syn",
    "tcp.flags.ack",
    "tcp.flags.fin",
    "tcp.flags.reset",
    "tcp.window_size",
    "tcp.time_delta",
    "l4_payload_len",
    "direction",
]

PAD_VALUE = 0.0  # 对于缺失特征统一 PAD 为 0.0


# ==========================
# 2. ISCX VPN 应用类型映射
# ==========================

ISCX_VPN_APP_TYPE_BY_DIR = {
    # Chat / IM
    "vpn_aim_chat1a": "chat",
    "vpn_aim_chat1b": "chat",
    "vpn_facebook_chat1a": "chat",
    "vpn_facebook_chat1b": "chat",
    "vpn_hangouts_chat1a": "chat",
    "vpn_hangouts_chat1b": "chat",
    "vpn_icq_chat1a": "chat",
    "vpn_icq_chat1b": "chat",
    "vpn_skype_chat1a": "chat",
    "vpn_skype_chat1b": "chat",

    # Email
    "vpn_email2a": "email",
    "vpn_email2b": "email",

    # File transfer
    "vpn_ftps_A": "file_transfer",
    "vpn_ftps_B": "file_transfer",
    "vpn_sftp_A": "file_transfer",
    "vpn_sftp_B": "file_transfer",
    "vpn_skype_files1a": "file_transfer",
    "vpn_skype_files1b": "file_transfer",

    # P2P
    "vpn_bittorrent": "p2p",

    # Video streaming
    "vpn_netflix_A": "video_streaming",
    "vpn_vimeo_A": "video_streaming",
    "vpn_vimeo_B": "video_streaming",
    "vpn_youtube_A": "video_streaming",

    # Music streaming
    "vpn_spotify_A": "music_streaming",

    # Audio calls / VoIP
    "vpn_facebook_audio2": "audio_call",
    "vpn_hangouts_audio1": "audio_call",
    "vpn_hangouts_audio2": "audio_call",
    "vpn_skype_audio1": "audio_call",
    "vpn_skype_audio2": "audio_call",
    "vpn_voipbuster1a": "audio_call",
    "vpn_voipbuster1b": "audio_call",
}

ISCX_VPN_APP_LABEL_MAP = {
    "chat": 0,
    "audio_call": 1,
    "video_streaming": 2,
    "music_streaming": 3,
    "file_transfer": 4,
    "email": 5,
    "p2p": 6,
}


# ==========================
# 3. 工具函数：单元格解析 & 抽样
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
    # print(f"Selecting indices from length {L} with x={x}, y={y}, z={z}")
    if L < 8:
        return None
    if L <= T:
        return np.arange(0, L)
    # 前 x
    early_idx = np.arange(0, x)

    # 后 z
    late_idx = np.arange(L - z, L)

    # 中间区域 [x, L - z)
    mid_start = x
    mid_end = L - z
    mid_len = max(mid_end - mid_start, 1)

    mid_idx = np.linspace(mid_start, mid_end - 1, num=y, dtype=int)

    idx = np.concatenate([early_idx, mid_idx, late_idx])
    return idx


def load_flow_csv_as_matrix(csv_path, x, y, z, feature_cols=None, pad_value=PAD_VALUE):
    """
    从一个 flow CSV 读出数据，按“前 x + 中 y + 后 z”抽样，
    如果长度 < T (x + y + z)，直接舍去。返回形状为 [T, F] 的有效矩阵。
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

    # 如果流的长度小于 T（x + y + z），直接舍去
    if L < 8:
        return None  # 直接返回 None，表示该样本会被舍去

    # 选 indices
    idx = select_early_middle_late_indices(L, x, y, z)
    if len(idx) < T:
        # padding
        return arr[idx]  # [L, F], 后面由 Dataset 负责 padding
    arr_sel = arr[idx]        # [L_sel, F]
    L_sel = arr_sel.shape[0]

    # 如果长度符合要求，返回有效的数据
    return arr_sel  # [T, F]


# ==========================
# 4. Dataset：按“应用类型”打标签
# ==========================
class ISCXVPN_FlowMatrixDataset(Dataset):
    """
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

    def __init__(self, root_dir, x, y, z,
                 feature_cols=None,
                 app_type_by_dir=None,
                 app_label_map=None,
                 cache_in_memory=False):
        """
        :param root_dir: matrix 根目录，例如 /root/table_transformer/dataset/iscxvpn2016/matrix
        :param x, y, z: 前/中/后包数，T = x + y + z
        :param feature_cols: 特征列名列表
        :param app_type_by_dir: dict: 目录名 -> 应用类型字符串
        :param app_label_map: dict: 应用类型字符串 -> 整数标签
        :param cache_in_memory: 是否把所有 flow 预加载到内存
        """
        self.root_dir = root_dir
        self.x, self.y, self.z = x, y, z
        self.T = x + y + z
        self.feature_cols = feature_cols or FEATURE_COLUMNS
        self.cache_in_memory = cache_in_memory
        
        self.app_type_by_dir = app_type_by_dir or ISCX_VPN_APP_TYPE_BY_DIR
        self.app_label_map = app_label_map or ISCX_VPN_APP_LABEL_MAP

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
                # 这个目录没定义应用类型，跳过（比如你 matrix 里还有别的东西）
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
        print(f"[FlowMatrixDataset] Skipped {skipped} dirs not in ISCX_VPN_APP_TYPE_BY_DIR.")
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
            print(f"Skipping {csv_path} because its length {x_mat.shape[0] if x_mat is not None else 'None'} is less than {self.T}")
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




# ==========================
# 5. collate_fn：打 batch + 构造 mask
# ==========================

def flow_collate_fn(batch):
    """
    batch: list of (x[T,F], label)
    输出：
      x: [B, T, F]
      attn_mask: [B, T]  (1 = valid, 0 = pad)
      labels: [B]
    """
    xs, labels = [], []
    
    for sample in batch:
        if sample[0] is not None:  # 只有有效样本才加入
            x, label = sample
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


debug = True  # 是否启用调试打印
class NpyFlowDataset(torch.utils.data.Dataset):
    def __init__(self, x_path, y_path):
        self.X = np.load(x_path)     # [N, T, F]
        self.y = np.load(y_path)     # [N]
        if debug:
            # 打印原始数据形状
            print(f"原始 X 形状: {self.X.shape}")  # 例如 (1000, 64, 30)

            # 随机选几个样本（比如前3个），打印它们在第24、25列（索引23,24）的值
            num_samples_to_show = 3
            time_step_to_show = 0  # 也可以改成 -1 表示最后一个时间步，或遍历多个时间步

            print(f"\n正在检查要删除的特征（第24、25列，即索引23和24）在前 {num_samples_to_show} 个样本、时间步 {time_step_to_show} 的值：")
            for i in range(min(num_samples_to_show, self.X.shape[0])):
                feat_24 = self.X[i, time_step_to_show, 23]
                feat_25 = self.X[i, time_step_to_show, 24]
                print(f"样本 {i}: 第24列={feat_24:.4f}, 第25列={feat_25:.4f}")
        # delete_features = [23,24,25,26,53,54]
        # self.X = np.delete(self.X, delete_features, axis=2)  # 删除指定特征列
        

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]).float(),
            torch.tensor(self.y[idx]).long()
        )