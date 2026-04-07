"""
Table Transformer 模型模块

提供基于 2D 注意力机制的流式数据 Transformer 模型实现。

主要类:
    - FlowTransformer2DPerFeature: 主模型类，用于网络流量分类
    - Flow2DEmbeddingPerFeature: 每个特征独立的 2D 嵌入层
    - Flow2DEmbeddingShared: 共享权重的 2D 嵌入层
    - AxialAttentionLayer: 轴向注意力层
    - FullAttentionLayer: 全注意力层
    - FeatureImportanceAnalyzer: 特征重要性分析器
    - FeedForward: 标准 Transformer 前馈网络
"""

from .flow_transformer import (
    FlowTransformer2DPerFeature,
    Flow2DEmbeddingPerFeature,
    Flow2DEmbeddingShared,
    AxialAttentionLayer,
    FullAttentionLayer,
    FeatureImportanceAnalyzer,
    FeedForward,
    plot_feature_importance,
)

__all__ = [
    "FlowTransformer2DPerFeature",
    "Flow2DEmbeddingPerFeature",
    "Flow2DEmbeddingShared",
    "AxialAttentionLayer",
    "FullAttentionLayer",
    "FeatureImportanceAnalyzer",
    "FeedForward",
    "plot_feature_importance",
]
