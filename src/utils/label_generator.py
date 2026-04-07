"""
标签生成工具模块

提供从数据集目录结构自动生成标签映射的功能。
支持使用配置中的标签映射或从目录动态生成。
"""

import os
from typing import Dict, List, Optional

from src.config import DatasetConfig


def generate_label_map_from_directory(root_dir: str) -> Dict[str, int]:
    """
    从目录结构生成标签映射。
    
    遍历指定目录下的所有子目录，按字典序排序后为每个子目录分配一个标签 ID。
    
    Args:
        root_dir: 数据集目录路径（如 '/root/dataset/iscxvpn2016/matrix'）
        
    Returns:
        标签映射字典，格式为 {目录名: 标签ID}
        
    Raises:
        FileNotFoundError: 如果指定的目录不存在
    """
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"Directory not found: {root_dir}")
    
    # 仅保留文件夹
    subdirs = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]

    # 排序
    subdirs = sorted(subdirs)

    # 生成映射
    label_map = {name: idx for idx, name in enumerate(subdirs)}

    return label_map


def print_label_map(label_map: Dict[str, int], title: str = "APP_LABEL_MAP") -> None:
    """
    以可复制的格式打印标签映射。
    
    Args:
        label_map: 标签映射字典
        title: 输出的变量名
    """
    print(f"{title} = {{")
    for name, idx in label_map.items():
        print(f'    "{name}": {idx},')
    print("}")


def get_label_map(
    dataset_name: Optional[str] = None,
    use_config: bool = True
) -> Dict[str, int]:
    """
    获取标签映射。
    
    优先从配置中获取，如果配置中不存在或 use_config=False，
    则从数据集目录动态生成。
    
    Args:
        dataset_name: 数据集名称，如果为 None 则使用配置中的默认数据集
        use_config: 是否优先使用配置中的标签映射
        
    Returns:
        标签映射字典
    """
    if dataset_name is None:
        dataset_name = DatasetConfig.dataset_name
    
    # 优先使用配置中的标签映射
    if use_config and DatasetConfig.APP_LABEL_MAP:
        print(f"Using label map from config for dataset: {dataset_name}")
        return DatasetConfig.APP_LABEL_MAP
    
    # 从目录生成
    root_dir = DatasetConfig.MATRIX_DIR
    print(f"Generating label map from directory: {root_dir}")
    
    label_map = generate_label_map_from_directory(root_dir)
    print(f"Generated label map for dataset: {dataset_name}")
    print_label_map(label_map)
    
    return label_map


def validate_label_map(label_map: Dict[str, int]) -> bool:
    """
    验证标签映射的有效性。
    
    检查：
    1. 标签 ID 是否从 0 开始连续
    2. 是否有重复的标签 ID
    
    Args:
        label_map: 标签映射字典
        
    Returns:
        如果标签映射有效返回 True，否则返回 False
    """
    if not label_map:
        print("Warning: Empty label map")
        return False
    
    ids = sorted(label_map.values())
    expected_ids = list(range(len(ids)))
    
    if ids != expected_ids:
        print(f"Warning: Label IDs are not continuous from 0")
        print(f"  Expected: {expected_ids}")
        print(f"  Got: {ids}")
        return False
    
    if len(ids) != len(set(ids)):
        print("Warning: Duplicate label IDs found")
        return False
    
    print(f"Label map validation passed: {len(ids)} classes")
    return True


def get_class_names(label_map: Optional[Dict[str, int]] = None) -> List[str]:
    """
    获取类别名称列表（按标签 ID 排序）。
    
    Args:
        label_map: 标签映射字典，如果为 None 则使用配置中的标签映射
        
    Returns:
        按标签 ID 排序的类别名称列表
    """
    if label_map is None:
        label_map = DatasetConfig.APP_LABEL_MAP
    
    if not label_map:
        return []
    
    # 按标签 ID 排序获取类别名称
    sorted_items = sorted(label_map.items(), key=lambda x: x[1])
    return [name for name, _ in sorted_items]


def get_num_classes(label_map: Optional[Dict[str, int]] = None) -> int:
    """
    获取类别数量。
    
    Args:
        label_map: 标签映射字典，如果为 None 则使用配置中的标签映射
        
    Returns:
        类别数量
    """
    if label_map is None:
        label_map = DatasetConfig.APP_LABEL_MAP
    
    return len(label_map)


if __name__ == "__main__":
    # 示例：生成并打印当前配置数据集的标签映射
    label_map = get_label_map(use_config=False)
    print("\nFinal label map:")
    print_label_map(label_map)
    
    # 验证标签映射
    validate_label_map(label_map)
    
    # 打印类别信息
    print(f"\nNumber of classes: {get_num_classes(label_map)}")
    print(f"Class names: {get_class_names(label_map)}")
