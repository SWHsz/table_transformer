"""
可视化模块

提供各种数据可视化功能，包括：
- t-SNE 可视化（tsne）: 嵌入向量的 t-SNE 降维和可视化
- 通用绘图（plots）: 各种实验结果的参数化绘图函数

使用方法：
    from src.visualization import (
        # t-SNE 相关
        load_embeddings,
        compute_tsne,
        visualize_tsne,
        run_tsne_analysis,
        # 绘图相关
        set_plot_style,
        plot_loss_reduction,
        plot_data_ratio,
        plot_model_size_comparison,
        plot_feature_importance_comparison,
    )
"""

from src.visualization.tsne import (
    load_embeddings,
    prepare_embeddings_for_tsne,
    compute_tsne,
    visualize_tsne,
    compute_separation_metrics,
    run_tsne_analysis,
)

from src.visualization.plots import (
    set_plot_style,
    get_protocol_color,
    get_protocol_from_feature,
    plot_loss_reduction,
    plot_data_ratio,
    plot_model_size_comparison,
    plot_feature_importance_comparison,
    plot_bubble_chart,
)

__all__ = [
    # tsne
    "load_embeddings",
    "prepare_embeddings_for_tsne",
    "compute_tsne",
    "visualize_tsne",
    "compute_separation_metrics",
    "run_tsne_analysis",
    # plots
    "set_plot_style",
    "get_protocol_color",
    "get_protocol_from_feature",
    "plot_loss_reduction",
    "plot_data_ratio",
    "plot_model_size_comparison",
    "plot_feature_importance_comparison",
    "plot_bubble_chart",
]
