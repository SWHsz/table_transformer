import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from config import Config
from utils.dataset import parse_cell_value
from utils.dataset import (
    ISCXVPN_FlowMatrixDataset,
    load_flow_csv_as_matrix
)
from utils.unsupervised_dataset import (UnsupervisedFlowMatrixDataset, load_flow_csv_as_matrix)
import os
PAD_VALUE=-1
dataset_name = Config.dataset.dataset_name
cfg_d = Config.dataset
# print(f"CFG_D: {cfg_d.__dict__}")
# dataset = ISCXVPN_FlowMatrixDataset(
#     root_dir=cfg_d.MATRIX_DIR,
#     x=cfg_d.X,
#     y=cfg_d.Y,
#     z=cfg_d.Z,
#     feature_cols=cfg_d.FEATURE_COLUMNS,
#     app_type_by_dir=cfg_d.APP_TYPE_BY_DIR,
#     app_label_map=cfg_d.APP_LABEL_MAP,
#     cache_in_memory=True,
# )

dataset = UnsupervisedFlowMatrixDataset(
    root_dir=cfg_d.MATRIX_DIR,
    x=cfg_d.X,
    y=cfg_d.Y,
    z=cfg_d.Z,
    feature_cols=cfg_d.FEATURE_COLUMNS,
    cache_in_memory=True,
)

def normalize_mvm_features_inplace(X: np.ndarray,
                                   M: np.ndarray,
                                   feature_cols: list[str],
                                   pad_value: float = -1.0):
    """
    对 MVM 相关特征做“协议语义”的归一化（in-place 修改 X）：
      - 只处理 MVM_FEATURES 中的列
      - 只在 M=True 的时间步上归一化，pad 位置保持 pad_value
      - 每个流内的数据独立归一化
    X: [N, T, F]
    M: [N, T]  True=有效，False=pad
    """
    print(X.shape)
    N, T, F = X.shape
    # 有效位置布尔 mask: [N,T]
    valid_mask = M

    # 快捷函数：只在 valid 位置上操作某一列
    def apply_on_col(col_name, func):
        if col_name not in feature_cols:
            return
        j = feature_cols.index(col_name)
        v = X[..., j]  # [N,T]
        # 只对有效位置进行处理
        mask = valid_mask
        if not np.any(mask):
            return
        v_valid = v[mask]
        X[..., j][mask] = func(v_valid)

        # pad 位置统一置为 pad_value
        X[..., j][~mask] = pad_value

    # 1) 长度类：0~1500 → [0,1]
    def len_norm(v):
        v = np.clip(v, 0.0, 1500.0)
        return v / 1500.0

    for name in ["l4_payload_len", "frame.len", "ip.len", "tcp.reassembled.length", "ip.hdr_len", "tcp.hdr_len"]:
        apply_on_col(name, len_norm)

    # 2) IAT: log(1+t) / log(1+max_t)，max_t 这里先假设 3 秒，可按你数据调
    def iat_norm(v, max_t=8.0):
        v = np.clip(v, 0.0, max_t)
        return np.log1p(v) / np.log1p(max_t)

    for name in ["frame.time_delta", "tcp.time_delta"]:
        apply_on_col(name, iat_norm)

    # 3) 相对时间：按 flow 内最大时间归一化到 [0,1]
    for name in ["frame.time_relative", "tcp.time_relative"]:
        if name not in feature_cols:
            continue
        j = feature_cols.index(name)
        v = X[..., j]  # [N,T]
        for i in range(N):
            mask_i = valid_mask[i]  # [T]
            if not np.any(mask_i):
                continue
            max_t = v[i, mask_i].max()
            if max_t <= 0:
                X[i, mask_i, j] = 0.0
            else:
                X[i, mask_i, j] = np.clip(v[i, mask_i], 0.0, max_t) / max_t
            X[i, ~mask_i, j] = pad_value

    # 4) direction 就保持 0/1，不动；pad 位置设为 0
    if "direction" in feature_cols:
        j = feature_cols.index("direction")
        X[..., j][~valid_mask] = 0.0

    # 5) tcp.window_size: 0~65535 → [0,1]
    def win_norm(v):
        v = np.clip(v, 0.0, 65535.0)
        return v / 65535.0

    apply_on_col("tcp.window_size", win_norm)

    # 6) 对于 flow 内的 tcp.seq, tcp.nxtseq, tcp.ack 等字段，按流进行排序后映射到 [1, 2, 3, ...] 
    def sequence_map(v):
        # 对每个流内的序列号进行排序并映射到排序序号
        for i in range(N):
            mask_i = valid_mask[i]  # [T]
            if not np.any(mask_i):
                continue
            sorted_values = np.sort(v[i, mask_i])  # 排序
            value_to_rank = {val: idx + 1 for idx, val in enumerate(sorted_values)}  # 排序序号映射
            v[i, mask_i] = np.array([value_to_rank[val] for val in v[i, mask_i]])  # 使用排序序号替代原值
            v[i, ~mask_i] = pad_value  # pad位置设置为pad_value
        return v / (T + 1)  # 归一化到 [0, 1] 范围内

    for name in ["tcp.seq", "tcp.nxtseq", "tcp.ack"]:
        if name in feature_cols:
            j = feature_cols.index(name)
            v = X[..., j]  # [N,T]
            X[..., j] = sequence_map(v)

    # 7) ip.frag_offset: 按最大值归一化到 [0,1]
    def frag_offset_norm(v):
        v = np.clip(v, 0.0, 8191.0)  # 假设最大值为 8191
        return v / 8191.0

    apply_on_col("ip.frag_offset", frag_offset_norm)

    # 8) ip.ttl: 通常为 1 到 255，归一化到 [0, 1]
    def ttl_norm(v):
        v = np.clip(v, 0.0, 255.0)
        return v / 255.0

    apply_on_col("ip.ttl", ttl_norm)

    # 9) ip.proto: 按最大值 255 归一化
    def proto_norm(v):
        v = np.clip(v, 0.0, 255.0)
        return v / 255.0

    apply_on_col("ip.proto", proto_norm)

    # 10) ip.flags.df, ip.flags.mf: 这些字段是二进制（0 或 1），所以无需归一化，但确保 pad 位置为 0
    for name in ["ip.flags.df", "ip.flags.mf"]:
        if name in feature_cols:
            j = feature_cols.index(name)
            X[..., j][~valid_mask] = 0.0

    # 11) ip.flags.rb, ip.flags: 这些字段也是二进制的，保持原样，pad 位置设为 0
    for name in ["ip.flags.rb", "ip.flags"]:
        if name in feature_cols:
            j = feature_cols.index(name)
            X[..., j][~valid_mask] = 0.0

def load_flow_csv_as_matrix_mvm(
    csv_path,
    x, y, z,
    feature_cols=None,
    pad_value=PAD_VALUE
):
    """
    从一个 flow CSV 读取数据，解析为 float，并按固定长度 T = x+y+z 分组：
    - 每 T 行组成一个 group
    - 最后一个 group 不足 T 则 PAD
    返回形状 [G, T, F] 的 numpy 数组
    """

    feature_cols = feature_cols or Config.dataset.FEATURE_COLUMNS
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
def preprocess_to_npy(dataset, out_x=f"./dataset/{dataset_name}/npy/flows_X.npy", out_y=f"./dataset/{dataset_name}/npy/flows_y.npy"):
    cfg_d = Config.dataset



    X = []
    Y = []
    print(len(dataset.samples))
    for i, (csv_path, label) in enumerate(dataset.samples):
        print(i)
        mat = load_flow_csv_as_matrix(
            csv_path,
            cfg_d.X, cfg_d.Y, cfg_d.Z,
            feature_cols=cfg_d.FEATURE_COLUMNS,
        )
        T = cfg_d.X + cfg_d.Y + cfg_d.Z
        PAD_VALUE = -1.0
        if mat is None:
            print(f"Skipping {csv_path} because its length {mat.shape[0] if mat is not None else 'None'} is less than {T}")
            return None
        elif mat.shape[0] < T:
            # padding到 T
            mat_padded = np.full((T, mat.shape[1]), PAD_VALUE, dtype=np.float32)
            mat_padded[:mat.shape[0], :] = mat
            mat = mat_padded

        # 将 mat 转换为 numpy 数组
        mat = np.array(mat, dtype=np.float32)

        # 获取有效的时间步标记
        valid_mask = mat != PAD_VALUE

        # 归一化

        X.append(mat)
        Y.append(label)

        if i % 500 == 0:
            print(f"[INFO] Processed {i}/{len(dataset.samples)}...")

    X = np.stack(X, axis=0)        # [N, T, F]
    M = (X != PAD_VALUE).any(axis=-1) 
    normalize_mvm_features_inplace(X, M, cfg_d.FEATURE_COLUMNS, pad_value=PAD_VALUE)

    Y = np.array(Y, dtype=np.int64)

    np.save(out_x, X)
    np.save(out_y, Y)

    print(f"[OK] Saved: {out_x}, {out_y}")
def build_pretrain_dataset_npy(
    dataset, 
    root_dir=f"./dataset/{dataset_name}/matrix",
    x=Config.dataset.X, y=Config.dataset.Y, z=Config.dataset.Z,
    feature_cols=None,
    pad_value=0.0,
    out_x_path=f"./dataset/{dataset_name}/npy/X_mvm.npy",
    out_m_path=f"./dataset/{dataset_name}/npy/M_mvm.npy",
):
    """
    从 root_dir 下递归读取所有 csv，构造大矩阵并保存：
    - X: [N, T, F]  (预训练用输入特征，部分列已做协议归一化)
    - M: [N, T]     (padding_mask, True = 有效时间步，False = pad)
    """
    from pathlib import Path

    feature_cols = feature_cols or Config.dataset.FEATURE_COLUMNS
    T = x + y + z

    pattern = os.path.join(root_dir, "**", "*.csv")
    csv_files = sorted(glob.glob(pattern, recursive=True))

    print(f"发现 CSV 文件数量: {len(csv_files)}")
    if not csv_files:
        raise RuntimeError("没有找到任何 CSV 文件，请检查路径！")

    all_data = []

    for idx, csv_path in enumerate(csv_files):
        try:
            # 注意：这里用 pad_value 参数，不要写死 -1
            data = load_flow_csv_as_matrix_mvm(
                csv_path,
                x, y, z,
                feature_cols=feature_cols,
                pad_value=PAD_VALUE,
            )  # 期望返回 [num_seg, T, F]
        except Exception as e:
            print(f"[WARN] 解析失败，跳过文件: {csv_path}, 错误: {e}")
            continue

        if data.ndim == 2:
            # 如果单个 flow 只返回 [T,F]，统一扩为 [1,T,F]
            data = data[None, ...]
        all_data.append(data)

        if (idx + 1) % 50 == 0:
            print(f"  已处理 {idx+1}/{len(csv_files)} 个文件")

    if not all_data:
        raise RuntimeError("所有 CSV 都解析失败，无法构建预训练数据。")

    X = np.concatenate(all_data, axis=0)    # [N, T, F]
    print(f"原始拼接后数据形状: X = {X.shape}")

    # 构造 padding_mask: 只要这一时间步有任意一列 ≠ pad_value 就认为是有效
    # X: [N,T,F]
    M = (X != PAD_VALUE).any(axis=-1)       # [N,T], bool

    # 对 MVM 相关特征做协议归一化（in-place）
    normalize_mvm_features_inplace(X, M, feature_cols, pad_value=PAD_VALUE)

    print(f"归一化后数据形状: X = {X.shape}, M = {M.shape}")

    out_x_path = Path(out_x_path)
    out_m_path = Path(out_m_path)
    out_x_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(out_x_path, X.astype(np.float32))
    np.save(out_m_path, M.astype(np.bool_))

    print(f"已保存: {out_x_path}")
    print(f"已保存: {out_m_path}")


if __name__ == "__main__":
    # preprocess_to_npy(dataset)
    build_pretrain_dataset_npy(dataset)
