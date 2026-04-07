"""
Table Transformer 推理模块 - 嵌入提取

提供嵌入提取和保存功能：
- extract_and_save_embeddings: 提取并保存嵌入
- extract_embeddings_streaming: 流式提取嵌入
"""

import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict
import os
from typing import Tuple, List, Set, Dict, Any

from src.config import Config


def extract_and_save_embeddings(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    save_path: str,
    dataset_name: str,
    sample_ratio: float = 0.05
):
    """
    流式提取 encoder 嵌入并保存到单个 npz 文件
    对每个标签采样指定比例的数据
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        device: 计算设备
        save_path: 保存路径
        dataset_name: 数据集名称
        sample_ratio: 采样比例
    """
    model.eval()
    
    # 获取标签映射
    label_map = Config.dataset.APP_LABEL_MAP
    
    # 创建输出目录
    os.makedirs(save_path, exist_ok=True)
    output_file = os.path.join(save_path, f"{dataset_name}_embeddings.npz")
    
    # 获取嵌入维度
    with torch.no_grad():
        sample_x, sample_mask, _ = next(iter(train_loader))
        sample_x = sample_x[:1].to(device)
        sample_mask = sample_mask[:1].to(device)
        sample_h = model.encode(sample_x, padding_mask=sample_mask)
        _, T, F, D = sample_h.shape
    
    print(f"[INFO] Embedding shape per sample: [T={T}, F={F}, D={D}]")
    print(f"[INFO] Sample ratio: {sample_ratio}")
    
    # 按标签收集样本索引
    label_to_indices = defaultdict(list)
    global_idx = 0
    
    print("[INFO] Collecting label distribution...")
    skipped_invalid = 0
    for loader, name in [(train_loader, "train"), (val_loader, "val"), (test_loader, "test")]:
        dataset = loader.dataset
        # 处理 Subset 的情况
        if hasattr(dataset, 'dataset'):
            base_dataset = dataset.dataset
            indices = dataset.indices
        else:
            base_dataset = dataset
            indices = range(len(dataset))
        
        for idx in indices:
            label_int = int(base_dataset.y[idx])
            if label_int < 0:
                skipped_invalid += 1
                global_idx += 1
                continue
            label_to_indices[label_int].append(global_idx)
            global_idx += 1
    
    if skipped_invalid > 0:
        print(f"[INFO] Skipped {skipped_invalid} invalid samples (label < 0)")
    
    # 对每个标签采样
    selected_indices = set()
    np.random.seed(42)
    for label, indices in label_to_indices.items():
        n_samples = max(1, int(len(indices) * sample_ratio))
        sampled = np.random.choice(indices, size=n_samples, replace=False)
        selected_indices.update(sampled)
        label_name = list(label_map.keys())[list(label_map.values()).index(label)] if label in label_map.values() else f"Unknown({label})"
        print(f"[INFO] Label {label} ({label_name}): {len(indices)} total, sampled {n_samples}")
    
    selected_indices = sorted(selected_indices)
    print(f"[INFO] Total selected samples: {len(selected_indices)}")
    
    # 使用列表收集，定期保存到磁盘
    chunk_size = 1000
    chunk_idx = 0
    all_chunk_files = []
    
    def save_chunk(embeddings_list, labels_list, chunk_id):
        if len(embeddings_list) == 0:
            return [], []
        emb_chunk = np.concatenate(embeddings_list, axis=0)
        label_chunk = np.concatenate(labels_list, axis=0)
        chunk_file = os.path.join(save_path, f"{dataset_name}_chunk_{chunk_id}.npz")
        np.savez(chunk_file, embeddings=emb_chunk, labels=label_chunk)
        all_chunk_files.append(chunk_file)
        print(f"[INFO] Saved chunk {chunk_id}: {emb_chunk.shape[0]} samples")
        return [], []
    
    def extract_from_loader_stream(loader, name, global_offset):
        nonlocal chunk_idx
        embeddings_list = []
        labels_list = []
        total_samples = 0
        current_idx = global_offset
        
        with torch.no_grad():
            for x_batch, attn_mask, labels in tqdm(loader, desc=f"Extracting {name}"):
                batch_size = x_batch.shape[0]
                batch_indices = range(current_idx, current_idx + batch_size)
                
                mask = np.array([i in selected_indices for i in batch_indices])
                
                if mask.any():
                    x_batch = x_batch.to(device)
                    attn_mask = attn_mask.to(device)
                    
                    h = model.encode(x_batch, padding_mask=attn_mask)
                    
                    h_np = h.cpu().numpy()
                    labels_np = labels.numpy()
                    
                    h_selected = h_np[mask]
                    labels_selected = labels_np[mask]
                    
                    embeddings_list.append(h_selected)
                    labels_list.append(labels_selected)
                    total_samples += h_selected.shape[0]
                    
                    current_size = sum(e.shape[0] for e in embeddings_list)
                    if current_size >= chunk_size:
                        embeddings_list, labels_list = save_chunk(embeddings_list, labels_list, chunk_idx)
                        chunk_idx += 1
                
                current_idx += batch_size
        
        if embeddings_list:
            embeddings_list, labels_list = save_chunk(embeddings_list, labels_list, chunk_idx)
            chunk_idx += 1
            
        return total_samples, current_idx
    
    # 流式提取三个数据集的嵌入
    offset = 0
    print("[INFO] Extracting embeddings from train set...")
    train_count, offset = extract_from_loader_stream(train_loader, "train", offset)
    
    print("[INFO] Extracting embeddings from val set...")
    val_count, offset = extract_from_loader_stream(val_loader, "val", offset)
    
    print("[INFO] Extracting embeddings from test set...")
    test_count, _ = extract_from_loader_stream(test_loader, "test", offset)
    
    total_samples = train_count + val_count + test_count
    print(f"[INFO] Processed {total_samples} samples ({train_count} train + {val_count} val + {test_count} test)")
    print(f"[INFO] Total chunks: {len(all_chunk_files)}")
    
    if len(all_chunk_files) == 0:
        print("[WARNING] No samples selected!")
        return
    
    # 合并所有 chunks 到最终文件
    print("[INFO] Merging chunks to final npz file...")
    all_embeddings = []
    all_labels = []
    
    for chunk_file in all_chunk_files:
        data = np.load(chunk_file)
        all_embeddings.append(data['embeddings'])
        all_labels.append(data['labels'])
        data.close()
        os.remove(chunk_file)
    
    final_embeddings = np.concatenate(all_embeddings, axis=0)
    final_labels = np.concatenate(all_labels, axis=0)
    
    # 保存为最终的 npz 文件
    np.savez(
        output_file,
        embeddings=final_embeddings,
        labels=final_labels,
        label_map=np.array(label_map, dtype=object)
    )
    
    print(f"[INFO] Saved embeddings to {output_file}")
    print(f"[INFO] Embeddings shape: {final_embeddings.shape}")
    print(f"[INFO] Labels shape: {final_labels.shape}")
    print(f"[INFO] Number of classes: {len(label_map)}")


def extract_embeddings_streaming(
    model,
    dataloader,
    device,
    return_labels: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    流式提取嵌入（简单版本，不保存）
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 计算设备
        return_labels: 是否返回标签
    
    Returns:
        embeddings: 嵌入数组 [N, T, F, D]
        labels: 标签数组 [N]（如果 return_labels=True）
    """
    model.eval()
    all_embeddings = []
    all_labels = []
    
    with torch.no_grad():
        for x_batch, attn_mask, labels in tqdm(dataloader, desc="Extracting embeddings"):
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)
            
            h = model.encode(x_batch, padding_mask=attn_mask)
            
            all_embeddings.append(h.cpu().numpy())
            if return_labels:
                all_labels.append(labels.numpy())
    
    embeddings = np.concatenate(all_embeddings, axis=0)
    
    if return_labels:
        labels = np.concatenate(all_labels, axis=0)
        return embeddings, labels
    else:
        return embeddings, None


def extract_single_sample_embedding(model, x, attn_mask, device):
    """
    提取单个样本的嵌入
    
    Args:
        model: 模型
        x: 输入张量 [1, T, F] 或 [T, F]
        attn_mask: 注意力 mask [1, T] 或 [T]
        device: 计算设备
    
    Returns:
        embedding: 嵌入张量 [1, T, F, D] 或 [T, F, D]
    """
    model.eval()
    
    # 确保有 batch 维度
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if attn_mask.dim() == 1:
        attn_mask = attn_mask.unsqueeze(0)
    
    x = x.to(device)
    attn_mask = attn_mask.to(device)
    
    with torch.no_grad():
        embedding = model.encode(x, padding_mask=attn_mask)
    
    return embedding
