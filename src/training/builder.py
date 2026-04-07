"""
Table Transformer 构建模块

提供模型和数据加载器的构建功能：
- build_model: 构建模型
- build_dataloaders_npy: 构建基于 NPY 的 DataLoader（8:1:1 划分）
- build_dataloaders: 构建基于 CSV 的 DataLoader（8:2 划分）
- build_optimizer: 构建优化器
- build_scheduler: 构建学习率调度器
- build_criterion: 构建损失函数
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import StepLR
from typing import Tuple, Optional
import os

from src.config import Config
from src.data import NpyFlowDataset, Unlabeled_NpyFlowDataset, flow_collate_fn
from src.models import FlowTransformer2DPerFeature


# 全局变量：训练类别权重
train_class_weight = None


def build_model(num_classes: int, device: torch.device, task: str = None) -> FlowTransformer2DPerFeature:
    """
    构建 FlowTransformer2DPerFeature 模型
    
    Args:
        num_classes: 类别数量
        device: 计算设备
        task: 任务类型，默认为 None（从配置读取）
    
    Returns:
        model: 构建好的模型
    """
    cfg_d = Config.dataset
    cfg_m = Config.model
    cfg_t = Config.training
    
    # 如果未指定 task，使用配置中的默认值
    if task is None:
        task = cfg_t.TASK
    
    model = FlowTransformer2DPerFeature(
        device=device,
        num_features=len(cfg_d.FEATURE_COLUMNS),
        d_model=cfg_m.D_MODEL,
        nhead=cfg_m.N_HEAD,
        num_layers=cfg_m.N_LAYERS,
        num_classes=num_classes,
        task=task,
    )
    model.to(device)
    return model


def build_dataloaders_npy() -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """
    构建基于 NPY 文件的训练/验证/测试 DataLoader
    按 8:1:1 划分：
        80% -> train
        10% -> val
        10% -> test
    
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        num_classes: 类别数量
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    global train_class_weight

    dataset = NpyFlowDataset(
        x_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_X.npy"),
        y_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_y.npy"),
    )
    num_classes = len(cfg_d.APP_LABEL_MAP)

    # 打印完整数据集的类别分布
    label_count = {}
    for _, label in dataset:
        label = label.item()
        if label not in label_count:
            label_count[label] = 0
        label_count[label] += 1
    print(f"[INFO] Full dataset class distribution: {label_count}")

    # 8:1:1 划分 train / val / test
    n_total = len(dataset)
    train_size = int(n_total * 0.8)
    val_size = int(n_total * 0.1)
    test_size = n_total - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(cfg_t.SEED)
    )

    # DataLoader 构建
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    # 根据 train 计算类别权重
    train_class_count = {}
    for _, label in train_dataset:
        label = label.item()
        if label not in train_class_count:
            train_class_count[label] = 0
        train_class_count[label] += 1

    print(f"[INFO] Train class distribution: {train_class_count}")

    train_class_weight = torch.tensor(
        [1.0 / train_class_count[i] for i in range(num_classes)],
        dtype=torch.float32
    )
    train_class_weight = train_class_weight / train_class_weight.sum() * num_classes
    print(f"[INFO] Train class weights: {train_class_weight.tolist()}")

    print(
        f"[INFO] Split sizes -> "
        f"Train: {len(train_dataset)}, "
        f"Val: {len(val_dataset)}, "
        f"Test: {len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader, num_classes


def build_dataloaders() -> Tuple[DataLoader, DataLoader, int]:
    """
    构建基于 CSV 文件的训练/验证 DataLoader（8:2 划分）
    
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_classes: 类别数量
    """
    from src.data import ISCXVPN_FlowMatrixDataset
    
    cfg_d = Config.dataset
    cfg_t = Config.training
    global train_class_weight
    
    dataset = ISCXVPN_FlowMatrixDataset(
        root_dir=cfg_d.MATRIX_DIR,
        x=cfg_d.X,
        y=cfg_d.Y,
        z=cfg_d.Z,
        feature_cols=cfg_d.FEATURE_COLUMNS,
        app_type_by_dir=cfg_d.APP_TYPE_BY_DIR,
        app_label_map=cfg_d.APP_LABEL_MAP,
        cache_in_memory=False,
    )

    num_classes = len(cfg_d.APP_LABEL_MAP)
    label_count = {}
    for _, label in dataset:
        label = label.item()
        if label not in label_count:
            label_count[label] = 0
        label_count[label] += 1
    print(f"[INFO] Full dataset class distribution: {label_count}")

    # 按 8:2 划分 train / val
    val_ratio = 0.2
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    
    def label_count_based_split(dataset, train_size, val_size):
        from collections import defaultdict
        label_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            label_to_indices[label.item()].append(idx)
        
        train_indices = []
        val_indices = []
        
        for label, indices in label_to_indices.items():
            n_total = len(indices)
            n_val = int(n_total * val_ratio)
            n_train = n_total - n_val
            
            train_indices.extend(indices[:n_train])
            val_indices.extend(indices[n_train:n_train + n_val])
        
        return train_indices, val_indices
    
    train_indices, val_indices = label_count_based_split(dataset, train_size, val_size)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )
    
    train_class_count = {}
    for _, label in train_dataset:
        label = label.item()
        if label not in train_class_count:
            train_class_count[label] = 0
        train_class_count[label] += 1
    print(f"[INFO] Train class distribution: {train_class_count}")
    
    train_class_weight = torch.tensor(
        [1.0 / train_class_count[i] for i in range(num_classes)],
        dtype=torch.float32
    )
    train_class_weight = train_class_weight / train_class_weight.sum() * num_classes
    print(f"[INFO] Train class weights: {train_class_weight.tolist()}")
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )
    
    print(f"[INFO] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    return train_loader, val_loader, num_classes


def build_unlabeled_dataloader() -> Tuple[DataLoader, int]:
    """
    构建无标签数据加载器（用于预训练）
    
    Returns:
        train_loader: 训练数据加载器
        num_classes: None（无监督）
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    
    dataset = Unlabeled_NpyFlowDataset(
        x_path=os.path.join(cfg_d.ROOT_DIR, "npy/X_mvm.npy"),
    )
    num_classes = None
    
    train_loader = DataLoader(
        dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )
    
    return train_loader, num_classes


def build_optimizer(model: nn.Module, lr: float = None, weight_decay: float = 1e-4) -> optim.Optimizer:
    """
    构建优化器
    
    Args:
        model: 模型
        lr: 学习率，默认从配置读取
        weight_decay: 权重衰减
    
    Returns:
        optimizer: 优化器
    """
    cfg_t = Config.training
    if lr is None:
        lr = cfg_t.LEARNING_RATE
    
    return optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )


def build_optimizer_for_finetune(model: nn.Module, lr: float = None) -> optim.Optimizer:
    """
    构建用于微调的优化器（只优化 MLP 层）
    
    Args:
        model: 模型
        lr: 学习率
    
    Returns:
        optimizer: 优化器
    """
    cfg_t = Config.training
    if lr is None:
        lr = cfg_t.LEARNING_RATE
    
    head_param = [p for n, p in model.named_parameters() if n.startswith("mlp_") and p.requires_grad]
    return optim.Adam(head_param, lr=lr, weight_decay=1e-4)


def build_scheduler(optimizer: optim.Optimizer, step_size: int = 50, gamma: float = 0.8) -> StepLR:
    """
    构建学习率调度器
    
    Args:
        optimizer: 优化器
        step_size: 学习率衰减步长
        gamma: 衰减系数
    
    Returns:
        scheduler: 学习率调度器
    """
    return StepLR(optimizer, step_size=step_size, gamma=gamma)


def build_criterion(device: torch.device, use_weight: bool = False) -> nn.Module:
    """
    构建损失函数
    
    Args:
        device: 计算设备
        use_weight: 是否使用类别权重
    
    Returns:
        criterion: 损失函数
    """
    global train_class_weight
    
    if use_weight and train_class_weight is not None:
        return nn.CrossEntropyLoss(weight=train_class_weight.to(device))
    else:
        return nn.CrossEntropyLoss()


def load_pretrained_weights(
    model: nn.Module, 
    checkpoint_path: str, 
    device: torch.device,
    filter_mlp: bool = True,
    strict: bool = False
) -> Tuple[list, list]:
    """
    加载预训练权重
    
    Args:
        model: 模型
        checkpoint_path: 检查点路径
        device: 计算设备
        filter_mlp: 是否过滤 MLP 层参数
        strict: 是否严格匹配
    
    Returns:
        missing_keys: 缺失的键
        unexpected_keys: 意外的键
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if filter_mlp:
        filtered_state_dict = {
            k: v for k, v in checkpoint.items() 
            if not k.startswith("mlp_")
        }
        skipped_keys = [k for k in checkpoint.keys() if k.startswith("mlp_")]
        if skipped_keys:
            print("[INFO] Skipped MLP parameters:", skipped_keys)
    else:
        filtered_state_dict = checkpoint
    
    missing, unexpected = model.load_state_dict(filtered_state_dict, strict=strict)
    print("[INFO] Loaded pretrained weights with:")
    print("  Missing keys   :", missing)
    print("  Unexpected keys:", unexpected)
    
    return missing, unexpected


def freeze_encoder(model: nn.Module):
    """
    冻结编码器参数，只保留 MLP 层可训练
    
    Args:
        model: 模型
    """
    for name, param in model.named_parameters():
        if name.startswith("mlp_"):
            param.requires_grad = True
        else:
            param.requires_grad = False


def get_train_class_weight() -> Optional[torch.Tensor]:
    """获取训练类别权重"""
    global train_class_weight
    return train_class_weight
