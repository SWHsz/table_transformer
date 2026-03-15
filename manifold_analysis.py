"""
Manifold Preservation Analysis for FlowSem-MAE
验证 FSU-specific embeddings 是否保持了不同字段的流形分离

实验设计：
1. 提取 FSU-specific embeddings 和 Shared embeddings 的表征
2. 使用 t-SNE/UMAP 可视化不同 FSU 类型的嵌入分布
3. 计算量化指标：
   - Inter-FSU distance: 不同FSU类型嵌入之间的距离（越大越好）
   - Intra-FSU variance: 同一FSU类型内部的方差（合理即可）
   - Manifold Separation Score: 类间距离/类内距离
4. 对比 FSU-specific vs Shared embeddings
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import cdist
from typing import Optional, List, Dict, Tuple
import seaborn as sns
import os
plt.rcParams['pdf.fonttype'] = 42


class EmbeddingExtractor:
    """提取模型的embedding层输出"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.embeddings = None
        self.hook = None
    
    def _register_hook(self):
        """注册hook到embedding层"""
        def hook_fn(module, input, output):
            # output: [B, T, F, d_model]
            self.embeddings = output.detach().cpu()
        
        # 假设模型有 self.embedding 属性
        if hasattr(self.model, 'embedding'):
            self.hook = self.model.embedding.register_forward_hook(hook_fn)
        else:
            raise AttributeError("Model does not have 'embedding' attribute")
    
    def _remove_hook(self):
        if self.hook:
            self.hook.remove()
            self.hook = None
    
    @torch.no_grad()
    def extract_embeddings(
        self, 
        dataloader, 
        num_batches: int = 10
    ) -> torch.Tensor:
        """
        提取embedding
        
        Returns:
            embeddings: [N, T, F, d_model] 所有样本的embeddings
        """
        self.model.eval()
        self._register_hook()
        
        all_embeddings = []
        
        for i, (x, mask, _) in enumerate(dataloader):
            if i >= num_batches:
                break
            
            x = x.to(self.device)
            mask = mask.to(self.device) if mask is not None else None
            
            # Forward pass触发hook
            _ = self.model(x, padding_mask=mask)
            
            if self.embeddings is not None:
                all_embeddings.append(self.embeddings)
        
        self._remove_hook()
        
        if all_embeddings:
            return torch.cat(all_embeddings, dim=0)
        return None


def compute_fsu_centroids(
    embeddings: torch.Tensor,
    reduce_time: bool = True
) -> np.ndarray:
    """
    计算每个FSU类型的嵌入质心
    
    Args:
        embeddings: [N, T, F, d] embeddings
        reduce_time: 是否在时间维度上平均
    
    Returns:
        centroids: [F, d] 每个FSU类型的质心
    """
    # [N, T, F, d]
    if reduce_time:
        # [N, F, d] - 在时间维度平均
        emb = embeddings.mean(dim=1)
    else:
        # [N*T, F, d]
        N, T, F, d = embeddings.shape
        emb = embeddings.view(N * T, F, d)
    
    # [F, d] - 在样本维度平均得到质心
    centroids = emb.mean(dim=0).numpy()
    return centroids


def compute_manifold_metrics(
    embeddings: torch.Tensor,
    feature_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    计算流形分离的量化指标
    
    Args:
        embeddings: [N, T, F, d] embeddings
        
    Returns:
        metrics: 包含各种指标的字典
    """
    N, T, F, d = embeddings.shape
    
    # 将embeddings reshape为 [N*T, F, d]
    emb_flat = embeddings.view(N * T, F, d)
    
    # 为每个位置创建FSU类型标签
    # [N*T*F] 每个embedding点属于哪个FSU类型
    fsu_labels = torch.arange(F).unsqueeze(0).expand(N * T, F).reshape(-1).numpy()
    
    # [N*T*F, d] 所有embedding点
    emb_points = emb_flat.view(-1, d).numpy()
    
    metrics = {}
    
    # 1. Silhouette Score: 衡量聚类质量，[-1, 1]，越高越好
    # 采样以加速计算
    sample_size = min(10000, len(fsu_labels))
    idx = np.random.choice(len(fsu_labels), sample_size, replace=False)
    metrics['silhouette_score'] = silhouette_score(
        emb_points[idx], fsu_labels[idx]
    )
    
    # 2. Calinski-Harabasz Index: 类间方差/类内方差，越高越好
    metrics['calinski_harabasz'] = calinski_harabasz_score(
        emb_points[idx], fsu_labels[idx]
    )
    
    # 3. 计算质心间距离矩阵
    centroids = compute_fsu_centroids(embeddings)  # [F, d]
    centroid_distances = cdist(centroids, centroids, metric='euclidean')
    
    # 平均类间距离（排除对角线）
    mask = ~np.eye(F, dtype=bool)
    metrics['mean_inter_fsu_distance'] = centroid_distances[mask].mean()
    
    # 4. 计算每个FSU类型的类内方差
    intra_variances = []
    for f in range(F):
        fsu_emb = emb_flat[:, f, :].numpy()  # [N*T, d]
        variance = np.var(fsu_emb, axis=0).mean()  # 平均各维度方差
        intra_variances.append(variance)
    
    metrics['mean_intra_fsu_variance'] = np.mean(intra_variances)
    metrics['intra_fsu_variances'] = intra_variances
    
    # 5. Manifold Separation Score: 类间距离 / sqrt(类内方差)
    metrics['manifold_separation_score'] = (
        metrics['mean_inter_fsu_distance'] / 
        (np.sqrt(metrics['mean_intra_fsu_variance']) + 1e-8)
    )
    
    return metrics


def visualize_fsu_embeddings(
    embeddings: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    method: str = 'tsne',
    save_path: Optional[str] = None,
    title: str = 'FSU Embedding Space',
    max_samples: int = 50000
):
    """
    使用t-SNE或PCA可视化不同FSU类型的嵌入分布
    
    Args:
        embeddings: [N, T, F, d] embeddings
        feature_names: FSU名称列表
        method: 'tsne' or 'pca'
        save_path: 保存路径
        title: 图标题
        max_samples: 每个FSU类型的最大样本数
    """
    N, T, F, d = embeddings.shape
    
    # Reshape: [N*T, F, d]
    emb_flat = embeddings.view(N * T, F, d)
    
    # 采样以加速可视化
    n_samples = min(max_samples, N * T)
    sample_idx = np.random.choice(N * T, n_samples, replace=False)
    
    # 准备数据: [n_samples * F, d]
    all_points = []
    all_labels = []
    
    for f in range(F):
        fsu_emb = emb_flat[sample_idx, f, :].numpy()  # [n_samples, d]
        all_points.append(fsu_emb)
        all_labels.extend([f] * n_samples)
    
    all_points = np.vstack(all_points)  # [n_samples * F, d]
    all_labels = np.array(all_labels)
    
    # 降维
    if method == 'tsne':
        reducer = TSNE(n_components=2, perplexity=100, random_state=42)
        reduced = reducer.fit_transform(all_points)
    else:  # pca
        reducer = PCA(n_components=2, random_state=42)
        reduced = reducer.fit_transform(all_points)
        # cumsum = np.cumsum(reducer.explained_variance_ratio_)
        # print(f"前2维: {cumsum[1]:.1%}, 前3维: {cumsum[2]:.1%}")

    
    # 可视化
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 使用不同颜色表示不同FSU类型
    cmap = plt.cm.get_cmap('tab20', F)
    
    for f in range(F):
        mask = all_labels == f
        label = feature_names[f] if feature_names else f'FSU_{f}'
        ax.scatter(
            reduced[mask, 0], 
            reduced[mask, 1],
            c=[cmap(f)],
            label=label,
            alpha=0.6,
            s=20
        )
    
    ax.set_xlabel(f'{method.upper()} Dimension 1', fontsize=12)
    ax.set_ylabel(f'{method.upper()} Dimension 2', fontsize=12)
    # ax.set_title(title, fontsize=14)
    
    # 图例放在右侧
    ax.legend(
        bbox_to_anchor=(1.05, 1), 
        loc='upper left',
        fontsize=8,
        ncol=1 if F <= 15 else 2
    )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig


def visualize_centroid_distances(
    embeddings: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
):
    """
    可视化FSU质心之间的距离矩阵
    """
    centroids = compute_fsu_centroids(embeddings)  # [F, d]
    F = centroids.shape[0]
    
    # 计算距离矩阵
    dist_matrix = cdist(centroids, centroids, metric='euclidean')
    
    # 可视化
    fig, ax = plt.subplots(figsize=(10, 8))
    
    labels = feature_names if feature_names else [f'F{i}' for i in range(F)]
    
    sns.heatmap(
        dist_matrix,
        ax=ax,
        cmap='YlOrRd',
        xticklabels=labels,
        yticklabels=labels,
        annot=F <= 15,
        fmt='.2f',
        cbar_kws={'label': 'Euclidean Distance'}
    )
    
    # ax.set_title('FSU Embedding Centroid Distances\n(Higher = Better Separation)', fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()
    return fig, dist_matrix


def compare_embedding_strategies(
    model_specific: nn.Module,
    model_shared: nn.Module,
    dataloader,
    device: torch.device,
    feature_names: Optional[List[str]] = None,
    feature_selected: Optional[List[int]] = None,
    save_dir: str = './manifold_analysis',
    num_batches: int = 10
):
    """
    对比 FSU-specific embeddings 和 Shared embeddings
    
    Args:
        model_specific: 使用FSU-specific embeddings的模型
        model_shared: 使用Shared embeddings的模型
        dataloader: 数据加载器
        device: 计算设备
        feature_names: FSU名称
        feature_selected: 要分析的特征索引列表，None表示分析所有特征
        save_dir: 保存目录
        num_batches: 使用的batch数
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("=" * 60)
    print("Manifold Preservation Analysis")
    print("=" * 60)
    
    results = {}
    
    # 提取两种模型的embeddings
    for name, model in [('FSU-Specific', model_specific), ('Shared', model_shared)]:
        print(f"\n[INFO] Extracting embeddings from {name} model...")
        
        extractor = EmbeddingExtractor(model, device)
        embeddings = extractor.extract_embeddings(dataloader, num_batches)
        
        if embeddings is None:
            print(f"[WARN] Failed to extract embeddings from {name} model")
            continue
        
        print(f"  Original embeddings shape: {embeddings.shape}")
        
        # 根据 feature_selected 筛选特征
        if feature_selected is not None:
            embeddings = embeddings[:, :, feature_selected, :]
            selected_names = [feature_names[i] for i in feature_selected] if feature_names else None
            print(f"  Selected {len(feature_selected)} features: {feature_selected}")
            print(f"  Filtered embeddings shape: {embeddings.shape}")
        else:
            selected_names = feature_names
        
        # 计算指标
        print(f"[INFO] Computing metrics for {name}...")
        metrics = compute_manifold_metrics(embeddings, selected_names)
        results[name] = metrics
        
        # 打印指标
        print(f"\n  === {name} Embeddings ===")
        print(f"  Silhouette Score:        {metrics['silhouette_score']:.4f}")
        print(f"  Calinski-Harabasz Index: {metrics['calinski_harabasz']:.2f}")
        print(f"  Mean Inter-FSU Distance: {metrics['mean_inter_fsu_distance']:.4f}")
        print(f"  Mean Intra-FSU Variance: {metrics['mean_intra_fsu_variance']:.6f}")
        print(f"  Manifold Separation:     {metrics['manifold_separation_score']:.4f}")
        
        # 可视化
        print(f"\n[INFO] Generating visualizations for {name}...")
        
        # t-SNE可视化
        visualize_fsu_embeddings(
            embeddings,
            feature_names=selected_names,
            method='tsne',
            save_path=os.path.join(save_dir, f'{name.lower().replace("-", "_")}tsne.pdf'),
            title=f'{name} Embeddings (PCA)'
        )
        
        # 质心距离矩阵
        visualize_centroid_distances(
            embeddings,
            feature_names=selected_names,
            save_path=os.path.join(save_dir, f'{name.lower().replace("-", "_")}_distances.pdf')
        )
    
    # 对比总结
    if len(results) == 2:
        print("\n" + "=" * 60)
        print("Comparison Summary")
        print("=" * 60)
        
        specific = results['FSU-Specific']
        shared = results['Shared']
        
        print(f"\n{'Metric':<30} {'FSU-Specific':>15} {'Shared':>15} {'Improvement':>15}")
        print("-" * 75)
        
        for metric in ['silhouette_score', 'calinski_harabasz', 
                       'mean_inter_fsu_distance', 'manifold_separation_score']:
            s_val = specific[metric]
            h_val = shared[metric]
            improvement = (s_val - h_val) / (abs(h_val) + 1e-8) * 100
            print(f"{metric:<30} {s_val:>15.4f} {h_val:>15.4f} {improvement:>14.1f}%")
        
        # 保存结果
        import json
        with open(os.path.join(save_dir, 'comparison_results.json'), 'w') as f:
            # 转换numpy类型
            save_results = {}
            for name, metrics in results.items():
                save_results[name] = {
                    k: float(v) if isinstance(v, (np.floating, float)) else v
                    for k, v in metrics.items()
                    if k != 'intra_fsu_variances'
                }
            json.dump(save_results, f, indent=2)
    
    print(f"\n[INFO] Results saved to {save_dir}")
    return results


def run_manifold_analysis_single_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    feature_names: Optional[List[str]] = None,
    feature_selected: Optional[List[int]] = None,
    save_dir: str = './manifold_analysis',
    num_batches: int = 20
):
    """
    对单个模型进行流形分析（不需要对比模型）
    
    Args:
        model: 要分析的模型
        dataloader: 数据加载器
        device: 计算设备
        feature_names: 所有特征的名称列表
        feature_selected: 要分析的特征索引列表，None表示分析所有特征
        save_dir: 保存目录
        num_batches: 使用的batch数
    
    在main.py中调用此函数
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("=" * 60)
    print("Manifold Preservation Analysis (Single Model)")
    print("=" * 60)
    
    # 提取embeddings
    print("\n[1/4] Extracting embeddings...")
    extractor = EmbeddingExtractor(model, device)
    embeddings = extractor.extract_embeddings(dataloader, num_batches)
    
    if embeddings is None:
        print("[ERROR] Failed to extract embeddings")
        return None
    
    print(f"  Original embeddings shape: {embeddings.shape}")
    N, T, F_orig, d = embeddings.shape
    
    # 根据 feature_selected 筛选特征
    if feature_selected is not None:
        embeddings = embeddings[:, :, feature_selected, :]
        # 筛选对应的特征名称
        selected_names = [feature_names[i] for i in feature_selected] if feature_names else None
        print(f"  Selected {len(feature_selected)} features: {feature_selected}")
        if selected_names:
            print(f"  Selected feature names: {selected_names}")
        print(f"  Filtered embeddings shape: {embeddings.shape}")
    else:
        selected_names = feature_names
        print("  Analyzing all features")
    
    N, T, F, d = embeddings.shape
    
    # 计算指标
    print("\n[2/4] Computing manifold metrics...")
    metrics = compute_manifold_metrics(embeddings, selected_names)
    
    print("\n  === Manifold Metrics ===")
    print(f"  Silhouette Score:        {metrics['silhouette_score']:.4f}  (higher = better separation)")
    print(f"  Calinski-Harabasz Index: {metrics['calinski_harabasz']:.2f}  (higher = better separation)")
    print(f"  Mean Inter-FSU Distance: {metrics['mean_inter_fsu_distance']:.4f}")
    print(f"  Mean Intra-FSU Variance: {metrics['mean_intra_fsu_variance']:.6f}")
    print(f"  Manifold Separation:     {metrics['manifold_separation_score']:.4f}  (higher = better)")
    
    # t-SNE可视化
    print("\n[3/4] Generating t-SNE visualization...")
    visualize_fsu_embeddings(
        embeddings,
        feature_names=selected_names,
        method='tsne',
        save_path=os.path.join(save_dir, 'fsu_embeddings_tsne.pdf'),
        title='FSU-Specific Embeddings (t-SNE)\nEach color = different FSU type'
    )
    
    # 质心距离矩阵
    print("\n[4/4] Generating centroid distance heatmap...")
    fig, dist_matrix = visualize_centroid_distances(
        embeddings,
        feature_names=selected_names,
        save_path=os.path.join(save_dir, 'fsu_centroid_distances.pdf')
    )
    
    # 保存数据（包含embeddings用于后续t-SNE）
    save_data = {
        'centroid_distances': dist_matrix,
        'intra_variances': np.array(metrics['intra_fsu_variances']),
        'embeddings': embeddings.numpy()
    }
    if feature_selected is not None:
        save_data['feature_selected'] = np.array(feature_selected)
    if selected_names is not None:
        save_data['feature_names'] = np.array(selected_names, dtype=object)
    
    np.savez(
        os.path.join(save_dir, 'manifold_data.npz'),
        **save_data
    )
    
    # 打印每个FSU的类内方差
    if selected_names:
        print("\n  === Per-FSU Intra-class Variance ===")
        variances = metrics['intra_fsu_variances']
        sorted_idx = np.argsort(variances)
        for i in sorted_idx[:10]:  # Top 10 最紧凑的
            print(f"    {selected_names[i]:<20}: {variances[i]:.6f}")
    
    print("\n" + "=" * 60)
    print(f"Analysis complete! Results saved to {save_dir}")
    print("=" * 60)
    
    return metrics


# ============================================================
# 在 main.py 中添加以下代码
# ============================================================
"""
elif cfg_t.TASK == 'manifold_analysis':
    from manifold_analysis import run_manifold_analysis_single_model
    
    # 加载训练好的模型
    model_path = "path/to/your/trained_model.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"[INFO] Loaded model from {model_path}")
    
    # 获取特征名称
    feature_names = cfg_d.FEATURE_COLUMNS
    
    # 运行流形分析（分析选定的特征）
    metrics = run_manifold_analysis_single_model(
        model=model,
        dataloader=test_loader,
        device=device,
        feature_names=cfg_d.FEATURE_COLUMNS,
        feature_selected=Config.pretrain.MVM_FEATURE_IDX,  # 只分析这些特征
        save_dir='./manifold_analysis',
        num_batches=20
    )
    
    # 或者分析所有特征
    metrics = run_manifold_analysis_single_model(
        model=model,
        dataloader=test_loader,
        device=device,
        feature_names=cfg_d.FEATURE_COLUMNS,
        feature_selected=None,  # 分析所有特征
        save_dir='./manifold_analysis_all',
        num_batches=20
    )
"""


if __name__ == "__main__":
    print("Manifold Analysis module loaded successfully.")
    print("\nKey metrics explained:")
    print("  - Silhouette Score: [-1, 1], measures cluster quality")
    print("  - Calinski-Harabasz: higher = better inter/intra variance ratio")
    print("  - Manifold Separation: inter-FSU distance / sqrt(intra-FSU variance)")
    print("\nNew parameter:")
    print("  - feature_selected: List[int] or None")
    print("    If provided, only analyze embeddings for the specified feature indices")
    print("    Example: feature_selected=[0, 2, 5] will only analyze features at index 0, 2, 5")