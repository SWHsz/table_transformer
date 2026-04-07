"""
Table Transformer 推理模块

提供推理和嵌入提取功能：

嵌入提取:
    - extract_and_save_embeddings: 提取并保存嵌入到 npz 文件
    - extract_embeddings_streaming: 流式提取嵌入
    - extract_single_sample_embedding: 提取单个样本的嵌入

使用示例:
    from src.inference import extract_and_save_embeddings
    from src.training import build_model, build_dataloaders_npy
    
    model = build_model(num_classes=None, device=device)
    train_loader, val_loader, test_loader, _ = build_dataloaders_npy()
    
    extract_and_save_embeddings(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_path="embeddings",
        dataset_name="ciper",
        sample_ratio=0.05
    )
"""

from .embeddings import (
    extract_and_save_embeddings,
    extract_embeddings_streaming,
    extract_single_sample_embedding,
)

__all__ = [
    "extract_and_save_embeddings",
    "extract_embeddings_streaming",
    "extract_single_sample_embedding",
]
