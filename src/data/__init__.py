"""
Table Transformer 数据处理模块

提供完整的数据加载、预处理、Dataset 和 Collate 功能：

- loader: CSV/NPY 数据加载和解析
- dataset: PyTorch Dataset 实现
- preprocessor: 数据预处理和归一化
- collate: 自定义 collate 函数

使用示例:
    from src.data import ISCXVPN_FlowMatrixDataset, flow_collate_fn
    from src.data import load_flow_csv_as_matrix, normalize_mvm_features_inplace
    
    # 加载数据
    dataset = ISCXVPN_FlowMatrixDataset(
        root_dir="./dataset/matrix",
        x=100, y=0, z=0,
        feature_cols=FEATURE_COLUMNS,
        app_type_by_dir=APP_TYPE_BY_DIR,
        app_label_map=APP_LABEL_MAP,
    )
    
    # 创建 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=16,
        collate_fn=flow_collate_fn
    )
"""

# 从 loader 模块导出
from .loader import (
    PAD_VALUE,
    parse_cell_value,
    select_early_middle_late_indices,
    load_flow_csv_as_matrix,
    load_flow_csv_as_matrix_mvm,
    load_npy_data,
    concatenate_npy_files,
)

# 从 dataset 模块导出
from .dataset import (
    ISCXVPN_FlowMatrixDataset,
    UnsupervisedFlowMatrixDataset,
    UnsupervisedMultiDirFlowDataset,
    NpyFlowDataset,
    Unlabeled_NpyFlowDataset,
    UnsupervisedNpyFlowDataset,
)

# 从 preprocessor 模块导出
from .preprocessor import (
    normalize_mvm_features_inplace,
    preprocess_to_npy,
    build_pretrain_dataset_npy,
)

# 从 collate 模块导出
from .collate import (
    flow_collate_fn,
    unsupervised_collate_fn,
    create_padding_mask,
)


__all__ = [
    # loader
    "PAD_VALUE",
    "parse_cell_value",
    "select_early_middle_late_indices",
    "load_flow_csv_as_matrix",
    "load_flow_csv_as_matrix_mvm",
    "load_npy_data",
    "concatenate_npy_files",
    # dataset
    "ISCXVPN_FlowMatrixDataset",
    "UnsupervisedFlowMatrixDataset",
    "UnsupervisedMultiDirFlowDataset",
    "NpyFlowDataset",
    "Unlabeled_NpyFlowDataset",
    "UnsupervisedNpyFlowDataset",
    # preprocessor
    "normalize_mvm_features_inplace",
    "preprocess_to_npy",
    "build_pretrain_dataset_npy",
    # collate
    "flow_collate_fn",
    "unsupervised_collate_fn",
    "create_padding_mask",
]
