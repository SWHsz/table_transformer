"""
分析模块

提供各种数据分析功能，包括：
- 开集识别（open_set）: 基于距离和能量分数的开集检测
- 注意力分析（attention）: Attention 权重分析和可视化
- 流形分析（manifold）: FSU 嵌入流形分离度分析
- 特征重要性（feature_importance）: XGBoost 特征重要性分析

使用方法：
    from src.analysis import (
        OpenSetDetector,
        AttentionVisualizer,
        run_attention_analysis,
        run_manifold_analysis_single_model,
        FeatureImportanceAnalyzer,
    )
"""

from src.analysis.open_set import (
    OpenSetDetector,
    detect_open_set_labels,
)

from src.analysis.attention import (
    AxialAttentionLayerWithWeights,
    AttentionVisualizer,
    run_attention_analysis,
)

from src.analysis.manifold import (
    EmbeddingExtractor,
    compute_fsu_centroids,
    compute_manifold_metrics,
    visualize_fsu_embeddings,
    visualize_centroid_distances,
    compare_embedding_strategies,
    run_manifold_analysis_single_model,
)

from src.analysis.feature_importance import (
    train_xgboost_classifier,
    compute_feature_importance,
    analyze_correlation,
    compare_feature_importance,
    create_summary_table,
    create_latex_table,
    FeatureImportanceAnalyzer,
)

__all__ = [
    # open_set
    "OpenSetDetector",
    "detect_open_set_labels",
    # attention
    "AxialAttentionLayerWithWeights",
    "AttentionVisualizer",
    "run_attention_analysis",
    # manifold
    "EmbeddingExtractor",
    "compute_fsu_centroids",
    "compute_manifold_metrics",
    "visualize_fsu_embeddings",
    "visualize_centroid_distances",
    "compare_embedding_strategies",
    "run_manifold_analysis_single_model",
    # feature_importance
    "train_xgboost_classifier",
    "compute_feature_importance",
    "analyze_correlation",
    "compare_feature_importance",
    "create_summary_table",
    "create_latex_table",
    "FeatureImportanceAnalyzer",
]
