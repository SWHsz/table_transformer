"""
t-SNE 可视化模块

用于对模型生成的嵌入向量进行 t-SNE 降维和可视化，
分析不同类别在嵌入空间中的分布情况。

主要功能：
- 加载嵌入文件
- PCA 预处理加速 t-SNE
- t-SNE 降维计算
- 可视化降维结果
- 计算类别分离度指标

使用方法：
    from src.visualization.tsne import (
        load_embeddings,
        prepare_embeddings_for_tsne,
        compute_tsne,
        visualize_tsne,
        compute_separation_metrics
    )
    
    embeddings, labels, label_map = load_embeddings('embeddings.npz')
    embeddings_processed = prepare_embeddings_for_tsne(embeddings, use_pca_preprocessing=True)
    embeddings_tsne = compute_tsne(embeddings_processed, perplexity=30)
    visualize_tsne(embeddings_tsne, labels, label_map, save_path='tsne.png')
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from typing import Optional, Dict, Tuple
import os


def load_embeddings(npz_path: str) -> Tuple[np.ndarray, np.ndarray, Optional[Dict]]:
    """
    加载嵌入文件
    
    Args:
        npz_path: npz 文件路径
        
    Returns:
        embeddings: [N, T, F, D] 嵌入向量
        labels: [N] 标签
        label_map: 标签映射字典 {name: id}
    """
    data = np.load(npz_path, allow_pickle=True)
    embeddings = data['embeddings']  # [N, T, F, D]
    labels = data['labels']          # [N]
    label_map = data['label_map'].item() if 'label_map' in data else None
    data.close()
    return embeddings, labels, label_map


def prepare_embeddings_for_tsne(
    embeddings: np.ndarray,
    use_pca_preprocessing: bool = True,
    pca_components: int = 50
) -> np.ndarray:
    """
    将嵌入向量reshape并可选地进行PCA降维预处理
    
    Args:
        embeddings: [N, T, F, D] 原始嵌入
        use_pca_preprocessing: 是否先用PCA降维（推荐，加速t-SNE）
        pca_components: PCA降维后的维度
    
    Returns:
        embeddings_2d: [N, feature_dim] 处理后的嵌入
    """
    N, T, F, D = embeddings.shape
    print(f"[INFO] Original embeddings shape: {embeddings.shape}")
    
    # Reshape to [N, T*F*D]
    embeddings_flat = embeddings.reshape(N, -1)
    print(f"[INFO] Flattened embeddings shape: {embeddings_flat.shape}")
    
    # 可选：PCA预处理（加速t-SNE，减少噪声）
    if use_pca_preprocessing and embeddings_flat.shape[1] > pca_components:
        print(f"[INFO] Applying PCA to reduce to {pca_components} dimensions...")
        pca = PCA(n_components=pca_components, random_state=42)
        embeddings_flat = pca.fit_transform(embeddings_flat)
        print(f"[INFO] PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    
    return embeddings_flat


def compute_tsne(
    embeddings: np.ndarray,
    perplexity: int = 30,
    n_iter: int = 1000,
    random_state: int = 42
) -> np.ndarray:
    """
    计算t-SNE降维
    
    Args:
        embeddings: [N, feature_dim] 输入嵌入
        perplexity: t-SNE困惑度（通常5-50）
        n_iter: 迭代次数
        random_state: 随机种子
    
    Returns:
        embeddings_tsne: [N, 2] 2D坐标
    """
    print(f"[INFO] Computing t-SNE with perplexity={perplexity}, n_iter={n_iter}...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        random_state=random_state,
        verbose=1,
        n_jobs=-1  # 使用所有CPU核心
    )
    embeddings_tsne = tsne.fit_transform(embeddings)
    print(f"[INFO] t-SNE completed. KL divergence: {tsne.kl_divergence_:.4f}")
    return embeddings_tsne


def visualize_tsne(
    embeddings_2d: np.ndarray,
    labels: np.ndarray,
    label_map: Optional[Dict] = None,
    save_path: str = 'tsne_visualization.png',
    title: str = 't-SNE Visualization of Embeddings',
    max_classes: int = 20,
    figsize: Tuple[int, int] = (14, 12),
    alpha: float = 0.6,
    s: int = 30
):
    """
    可视化t-SNE结果
    
    Args:
        embeddings_2d: [N, 2] t-SNE降维后的坐标
        labels: [N] 标签
        label_map: 标签映射字典 {name: id}
        save_path: 保存路径
        title: 图表标题
        max_classes: 最多显示多少类别（避免颜色太多）
        figsize: 图像大小
        alpha: 散点透明度
        s: 散点大小
    """
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    print(f"[INFO] Number of unique labels: {n_classes}")
    print(f"[INFO] Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    # 创建颜色映射
    if n_classes <= max_classes:
        # 为每个类别分配不同颜色
        colors = plt.cm.tab20(np.linspace(0, 1, n_classes))
        label_to_color = {label: colors[i] for i, label in enumerate(unique_labels)}
    else:
        # 类别太多，使用连续颜色映射
        print(f"[WARNING] Too many classes ({n_classes}), using continuous colormap")
        label_to_color = {label: plt.cm.tab20(i % 20) for i, label in enumerate(unique_labels)}
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
    # 按类别绘制（从大到小，避免小类别被覆盖）
    label_counts = [(label, np.sum(labels == label)) for label in unique_labels]
    label_counts.sort(key=lambda x: x[1], reverse=True)
    
    for label, count in label_counts:
        mask = labels == label
        x = embeddings_2d[mask, 0]
        y = embeddings_2d[mask, 1]
        
        # 获取标签名称
        if label_map:
            # label_map是 {name: id}，需要反转
            reverse_map = {v: k for k, v in label_map.items()}
            label_name = reverse_map.get(label, f"Class {label}")
        else:
            label_name = f"Class {label}"
        
        ax.scatter(x, y, c=[label_to_color[label]], label=f"{label_name} (n={count})", 
                   alpha=alpha, s=s, edgecolors='none')
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # 添加图例
    if n_classes <= max_classes:
        ax.legend(loc='best', fontsize=9, markerscale=1.5)
    else:
        # 类别太多，只显示前max_classes个
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:max_classes], labels[:max_classes], 
                 loc='best', fontsize=9, markerscale=1.5)
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Saved visualization to {save_path}")
    
    # 同时保存为PDF（矢量图）
    pdf_path = save_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f"[INFO] Saved PDF to {pdf_path}")
    
    plt.show()


def compute_separation_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 5000
) -> Dict[str, float]:
    """
    计算类别分离度指标
    
    Args:
        embeddings: [N, feature_dim] 嵌入向量
        labels: [N] 标签
        sample_size: 采样大小（避免计算太慢）
        
    Returns:
        metrics: 包含各种分离度指标的字典
    """
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    
    print("[INFO] Computing separation metrics...")
    
    # 采样
    if len(embeddings) > sample_size:
        indices = np.random.choice(len(embeddings), sample_size, replace=False)
        embeddings_sample = embeddings[indices]
        labels_sample = labels[indices]
    else:
        embeddings_sample = embeddings
        labels_sample = labels
    
    metrics = {}
    
    # Silhouette Score (-1 to 1, higher is better)
    try:
        metrics['silhouette_score'] = silhouette_score(embeddings_sample, labels_sample)
        print(f"[INFO] Silhouette Score: {metrics['silhouette_score']:.4f}")
    except Exception as e:
        print(f"[WARNING] Could not compute silhouette score: {e}")
    
    # Calinski-Harabasz Index (higher is better)
    try:
        metrics['calinski_harabasz_score'] = calinski_harabasz_score(embeddings_sample, labels_sample)
        print(f"[INFO] Calinski-Harabasz Index: {metrics['calinski_harabasz_score']:.4f}")
    except Exception as e:
        print(f"[WARNING] Could not compute Calinski-Harabasz index: {e}")
    
    # Davies-Bouldin Index (lower is better)
    try:
        metrics['davies_bouldin_score'] = davies_bouldin_score(embeddings_sample, labels_sample)
        print(f"[INFO] Davies-Bouldin Index: {metrics['davies_bouldin_score']:.4f}")
    except Exception as e:
        print(f"[WARNING] Could not compute Davies-Bouldin index: {e}")
    
    return metrics


def run_tsne_analysis(
    npz_path: str,
    output_dir: str = 'tsne_results',
    use_pca_preprocessing: bool = True,
    pca_components: int = 1000,
    perplexity: int = 30,
    n_iter: int = 1000,
    max_classes: int = 20,
    title: str = 't-SNE Visualization of Flow Embeddings'
) -> Dict:
    """
    运行完整的 t-SNE 分析流程
    
    Args:
        npz_path: 嵌入文件路径
        output_dir: 输出目录
        use_pca_preprocessing: 是否使用 PCA 预处理
        pca_components: PCA 降维后的维度
        perplexity: t-SNE 困惑度
        n_iter: t-SNE 迭代次数
        max_classes: 最大显示类别数
        title: 图表标题
        
    Returns:
        results: 包含 t-SNE 结果和指标的字典
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Loading embeddings...")
    print("=" * 60)
    embeddings, labels, label_map = load_embeddings(npz_path)
    
    # 准备嵌入（reshape + 可选PCA）
    print("\n" + "=" * 60)
    print("Preparing embeddings...")
    print("=" * 60)
    embeddings_processed = prepare_embeddings_for_tsne(
        embeddings, 
        use_pca_preprocessing=use_pca_preprocessing,
        pca_components=pca_components
    )
    
    # 计算分离度指标（在原始高维空间）
    print("\n" + "=" * 60)
    print("Computing separation metrics (original space)...")
    print("=" * 60)
    metrics = compute_separation_metrics(embeddings_processed, labels)
    
    # 计算t-SNE
    print("\n" + "=" * 60)
    print("Computing t-SNE...")
    print("=" * 60)
    embeddings_tsne = compute_tsne(
        embeddings_processed,
        perplexity=perplexity,
        n_iter=n_iter
    )
    
    # 可视化
    print("\n" + "=" * 60)
    print("Visualizing...")
    print("=" * 60)
    visualize_tsne(
        embeddings_tsne, 
        labels, 
        label_map=label_map,
        save_path=os.path.join(output_dir, 'tsne_visualization.png'),
        title=title,
        max_classes=max_classes
    )
    
    # 保存t-SNE结果
    save_dict = {
        'embeddings_tsne': embeddings_tsne,
        'labels': labels,
        'metrics': metrics
    }
    if label_map:
        save_dict['label_map'] = np.array(label_map, dtype=object)
    
    np.savez(
        os.path.join(output_dir, 'tsne_results.npz'),
        **save_dict
    )
    print(f"\n[INFO] Saved t-SNE results to {output_dir}/tsne_results.npz")
    
    return {
        'embeddings_tsne': embeddings_tsne,
        'labels': labels,
        'label_map': label_map,
        'metrics': metrics
    }
