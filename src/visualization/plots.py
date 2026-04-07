"""
统一绘图模块

提供参数化的绘图函数，用于生成各种实验结果的可视化。

主要功能：
- 损失降低对比图 (plot_loss_reduction)
- 数据比例分析图 (plot_data_ratio)
- 模型大小对比图 (plot_model_size_comparison)
- 特征重要性对比图 (plot_feature_importance_comparison)
- 统一的绘图样式设置

使用方法：
    from src.visualization.plots import (
        set_plot_style,
        plot_loss_reduction,
        plot_data_ratio,
        plot_model_size_comparison,
        plot_feature_importance_comparison
    )
    
    # 设置统一样式
    set_plot_style(font_size=18)
    
    # 绘制损失降低对比
    plot_loss_reduction(loss_all, loss_sem, feature_names, save_path='loss.pdf')
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, kendalltau
from typing import Dict, List, Optional, Tuple, Union
import os


# ==========================
# 样式设置
# ==========================

def set_plot_style(
    font_size: int = 18,
    pdf_fonttype: int = 42,
    use_tex: bool = False
):
    """
    设置统一的绘图样式
    
    Args:
        font_size: 基础字体大小
        pdf_fonttype: PDF 字体类型（42 为 TrueType）
        use_tex: 是否使用 LaTeX 渲染
    """
    plt.rcParams.update({
        'font.size': font_size,
        'axes.titlesize': font_size + 2,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size - 2,
        'ytick.labelsize': font_size - 2,
        'legend.fontsize': font_size - 2,
        'pdf.fonttype': pdf_fonttype,
        'axes.unicode_minus': False,
        'text.usetex': use_tex,
    })


def get_protocol_color(protocol: str) -> str:
    """
    根据协议返回颜色
    
    Args:
        protocol: 协议名称（如 'frame', 'ip', 'tcp', 'udp'）
        
    Returns:
        color: matplotlib 颜色代码
    """
    proto_color_map = {
        "Frame": "C0",
        "IP": "C1",
        "TCP": "C2",
        "UDP": "C3",
        "Other": "C4",
    }
    
    protocol_lower = protocol.lower()
    if protocol_lower.startswith("frame."):
        return proto_color_map["Frame"]
    elif protocol_lower.startswith("ip."):
        return proto_color_map["IP"]
    elif protocol_lower.startswith("tcp."):
        return proto_color_map["TCP"]
    elif protocol_lower.startswith("udp."):
        return proto_color_map["UDP"]
    else:
        return proto_color_map["Other"]


def get_protocol_from_feature(feature: str) -> str:
    """
    从特征名获取协议类型
    
    Args:
        feature: 特征名称
        
    Returns:
        protocol: 协议类型
    """
    if feature.startswith("frame."):
        return "Frame"
    elif feature.startswith("ip."):
        return "IP"
    elif feature.startswith("tcp."):
        return "TCP"
    elif feature.startswith("udp."):
        return "UDP"
    else:
        return "Other"


# ==========================
# 绘图函数
# ==========================

def plot_loss_reduction(
    loss_all: Dict[str, float],
    loss_sem: Dict[str, float],
    feature_names: Optional[List[str]] = None,
    top_n_unstable: int = 3,
    unstable_color: str = 'darkred',
    stable_color: str = 'darkgreen',
    figsize: Tuple[int, int] = (18, 10),
    save_path: Optional[str] = None,
    title: str = 'Ablation Study: Selective Masking',
    use_log_scale: bool = True
):
    """
    绘制损失降低对比图（用于消融实验）
    
    对比 w/o Selective Masking 和 w/ Selective Masking 的损失值。
    
    Args:
        loss_all: w/o Selective Masking 的损失字典 {feature: loss}
        loss_sem: w/ Selective Masking 的损失字典 {feature: loss}
        feature_names: 特征名称列表（用于排序和筛选）
        top_n_unstable: 标记为不稳定的 Top N 特征数
        unstable_color: 不稳定特征的颜色
        stable_color: 稳定特征的颜色
        figsize: 图像大小
        save_path: 保存路径
        title: 图表标题
        use_log_scale: 是否使用对数刻度
        
    Returns:
        fig: matplotlib figure
    """
    # 取交集
    common_features = set(loss_all.keys()) & set(loss_sem.keys())
    common_features = sorted(list(common_features))
    
    if feature_names:
        # 按 feature_names 的顺序筛选
        common_features = [f for f in feature_names if f in common_features]
    
    # 计算 log10 值
    if use_log_scale:
        loss_all_values = {f: np.log10(loss_all[f] + 1e-8) for f in common_features}
        loss_sem_values = {f: np.log10(loss_sem[f] + 1e-8) for f in common_features}
        ylabel = r"$\log_{10}$(MSE Loss)"
    else:
        loss_all_values = {f: loss_all[f] for f in common_features}
        loss_sem_values = {f: loss_sem[f] for f in common_features}
        ylabel = "MSE Loss"
    
    # 按 loss_all 从大到小排序
    sorted_features = sorted(common_features, key=lambda f: loss_all_values[f], reverse=True)
    
    # 准备数据
    all_sorted = [loss_all_values[f] for f in sorted_features]
    sem_sorted = [loss_sem_values[f] for f in sorted_features]
    
    # 颜色：前 top_n_unstable 个为不稳定色，其余为稳定色
    colors = [unstable_color if i < top_n_unstable else stable_color 
              for i in range(len(sorted_features))]
    
    # 绘图
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(sorted_features))
    width = 0.6
    
    # 绘制 w/o Selective Masking（实心填充）
    bars_all = ax.bar(x, all_sorted, width, color=colors, alpha=0.8, 
                      hatch='...', edgecolor='white', label='w/o Selective Masking')
    
    # 绘制 w/ Selective Masking（斜条纹）
    bars_sem = ax.bar(x, sem_sorted, width, color=colors, alpha=0.8, 
                      hatch='///', edgecolor='white', linewidth=0.5,
                      label='w/ Selective Masking')
    
    # x轴标签
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_features, rotation=45, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    # 添加y轴网格线
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    
    # 添加图例
    legend_handles = [
        mpatches.Patch(facecolor=unstable_color, alpha=0.8, label='Unstable FSU'),
        mpatches.Patch(facecolor=stable_color, alpha=0.8, label='Stable FSU'),
        mpatches.Patch(facecolor='gray', alpha=0.8, label='w/o Selective Masking', hatch='...'),
        mpatches.Patch(facecolor='gray', alpha=0.8, hatch='///', edgecolor='white', 
                      label='w/ Selective Masking'),
    ]
    ax.legend(handles=legend_handles, loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    return fig


def plot_data_ratio(
    data_ratios: List[str],
    dataset_results: Dict[str, Dict[str, List[float]]],
    colors: Optional[Dict[str, str]] = None,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None,
    ylim: Optional[Tuple[float, float]] = None,
    show_values: bool = True
):
    """
    绘制数据比例分析图
    
    展示不同训练数据比例下的模型性能（Accuracy 和 Macro-F1）。
    
    Args:
        data_ratios: 数据比例列表（如 ['10%', '50%', '100%']）
        dataset_results: 数据集结果字典
            {
                'Dataset Name': {
                    'accuracy': [0.4, 0.5, 0.6],
                    'f1': [0.3, 0.4, 0.5]
                }
            }
        colors: 颜色字典 {'accuracy': '#4472C4', 'f1': '#ED7D31'}
        figsize: 图像大小
        save_path: 保存路径
        ylim: y轴范围
        show_values: 是否显示数值标签
        
    Returns:
        fig: matplotlib figure
    """
    if colors is None:
        colors = {'accuracy': '#4472C4', 'f1': '#ED7D31'}
    
    n_datasets = len(dataset_results)
    fig, axes = plt.subplots(1, n_datasets, figsize=figsize)
    
    if n_datasets == 1:
        axes = [axes]
    
    x = np.arange(len(data_ratios))
    width = 0.35
    
    for idx, (dataset_name, results) in enumerate(dataset_results.items()):
        ax = axes[idx]
        
        acc_values = results['accuracy']
        f1_values = results['f1']
        
        # 绘制柱状图
        bars1 = ax.bar(x - width/2, acc_values, width, label='Accuracy', 
                       color=colors['accuracy'], edgecolor='black', linewidth=0.5, hatch='//')
        bars2 = ax.bar(x + width/2, f1_values, width, label='Macro-F1', 
                       color=colors['f1'], edgecolor='black', linewidth=0.5, hatch='..')
        
        # 添加折线
        ax.plot(x - width/2, acc_values, 'o-', color=colors['accuracy'], 
                markersize=10, linewidth=2, markeredgecolor='black', markeredgewidth=0.5)
        ax.plot(x + width/2, f1_values, 's-', color=colors['f1'], 
                markersize=10, linewidth=2, markeredgecolor='black', markeredgewidth=0.5)
        
        # 设置标签
        ax.set_xlabel('Training Data Ratio')
        ax.set_ylabel('Score')
        ax.set_title(f'({chr(97+idx)}) {dataset_name}')
        ax.set_xticks(x)
        ax.set_xticklabels(data_ratios)
        
        if ylim:
            ax.set_ylim(ylim)
        
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # 添加数值标签
        if show_values:
            for bar in bars1:
                height = bar.get_height()
                ax.annotate(f'{height:.1%}', 
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords="offset points", 
                           ha='center', va='bottom', fontsize=10)
            for bar in bars2:
                height = bar.get_height()
                ax.annotate(f'{height:.1%}', 
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords="offset points", 
                           ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    return fig


def plot_model_size_comparison(
    models: List[str],
    params: List[float],
    dataset_results: Dict[str, Dict[str, List[float]]],
    colors: Optional[List[str]] = None,
    highlight_model: str = 'FlowSem-MAE (ours)',
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None
):
    """
    绘制模型大小对比图
    
    展示不同模型的参数量与性能对比（Frozen vs Unfrozen）。
    
    Args:
        models: 模型名称列表
        params: 参数量列表（单位：M）
        dataset_results: 数据集结果字典
            {
                'Dataset Name': {
                    'frozen_f1': [0.1, 0.2, ...],
                    'unfrozen_f1': [None, 0.5, ...]  # None 表示无数据
                }
            }
        colors: 模型颜色列表
        highlight_model: 需要高亮显示的模型名称
        figsize: 图像大小
        save_path: 保存路径
        
    Returns:
        fig: matplotlib figure
    """
    if colors is None:
        colors = ['#1f77b4', '#9467bd', '#ff7f0e', '#2ca02c', 
                  '#8c564b', '#e377c2', '#e41a1c']
    
    n_datasets = len(dataset_results)
    fig, axes = plt.subplots(1, n_datasets, figsize=figsize)
    
    if n_datasets == 1:
        axes = [axes]
    
    for idx, (dataset_name, results) in enumerate(dataset_results.items()):
        ax = axes[idx]
        frozen_f1 = results['frozen_f1']
        unfrozen_f1 = results['unfrozen_f1']
        
        for i, model in enumerate(models):
            color = colors[i % len(colors)]
            param = params[i]
            frozen = frozen_f1[i]
            unfrozen = unfrozen_f1[i] if i < len(unfrozen_f1) else None
            
            # 特殊处理高亮模型
            is_highlight = (model == highlight_model)
            marker_frozen = 'o'
            marker_unfrozen = 's'
            size_frozen = 300 if is_highlight else 150
            size_unfrozen = 300 if is_highlight else 150
            edgecolor = 'black'
            linewidth = 2 if is_highlight else 1
            zorder = 10 if is_highlight else 5
            
            # 绘制 Frozen 点（圆形）
            ax.scatter(param, frozen, c=color, marker=marker_frozen, s=size_frozen,
                      zorder=zorder, edgecolors=edgecolor, linewidths=linewidth)
            
            # 如果有 Unfrozen 数据，绘制 Unfrozen 点（方形）并用箭头连接
            if unfrozen is not None:
                ax.scatter(param, unfrozen, c=color, marker=marker_unfrozen, s=size_unfrozen,
                          zorder=zorder, edgecolors=edgecolor, linewidths=linewidth)
                
                # 绘制箭头（从frozen指向unfrozen）
                ax.annotate('', xy=(param, unfrozen), xytext=(param, frozen),
                           arrowprops=dict(arrowstyle='->', color='black', lw=1.2),
                           zorder=zorder-1)
                
                # 添加模型标签
                if is_highlight:
                    ax.annotate(model, xy=(param, unfrozen), xytext=(8, 5),
                               textcoords='offset points', fontsize=11, fontweight='bold',
                               color=color)
                else:
                    ax.annotate(model.replace('Former', '-\nFormer'), 
                               xy=(param, unfrozen), xytext=(8, -5),
                               textcoords='offset points', fontsize=10, color='black')
            else:
                # 只有frozen数据时，标签放在frozen点旁边
                ax.annotate(model, xy=(param, frozen), xytext=(8, 0),
                           textcoords='offset points', fontsize=10, color='black')
        
        ax.set_xscale('log', base=10)
        ax.set_xlabel('Parameters (M)')
        ax.set_ylabel('Macro-F1')
        ax.set_title(f'({chr(97+idx)}) {dataset_name}')
        ax.grid(True, alpha=0.3, linestyle='--')
    
    # 添加图例
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
               markersize=10, markeredgecolor='black', label='Frozen'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', 
               markersize=10, markeredgecolor='black', label='Unfrozen'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.02),
              ncol=2, fontsize=12, frameon=True)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88, wspace=0.25)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    return fig


def plot_feature_importance_comparison(
    results_dict: Dict[str, Dict],
    n_cols: int = 2,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    method1_name: str = 'Flowsem-MAE',
    method2_name: str = 'XGBoost'
):
    """
    绘制特征重要性对比图
    
    对比两种方法的特征重要性，包括散点图、排名散点图和并排柱状图。
    
    Args:
        results_dict: 数据集名称到结果字典的映射
            {
                'Dataset Name': {
                    'features': [...],
                    'trans_values': [...],
                    'xgb_values': [...],
                    'trans_rank': [...],
                    'xgb_rank': [...],
                    'spearman': 0.5,
                    'rank_spearman': 0.6
                }
            }
        n_cols: 列数（每个数据集一列）
        figsize: 图像大小（默认根据数据集数量自动计算）
        save_path: 保存路径
        method1_name: 第一种方法名称
        method2_name: 第二种方法名称
        
    Returns:
        fig: matplotlib figure
    """
    n_datasets = len(results_dict)
    
    if figsize is None:
        figsize = (7 * n_cols, 15)
    
    fig, axes = plt.subplots(3, n_cols, figsize=figsize)
    
    if n_datasets == 1:
        axes = axes.reshape(-1, 1)
    
    for col, (name, results) in enumerate(results_dict.items()):
        features = results['features']
        trans_values = results['trans_values']
        xgb_values = results['xgb_values']
        trans_rank = results['trans_rank']
        xgb_rank = results['xgb_rank']
        spearman = results['spearman']
        rank_spearman = results.get('rank_spearman', 0)
        
        # 简化特征名（去掉前缀）
        short_names = [f.split('.')[-1] for f in features]
        
        # --- 第1行：散点图 - 重要性值对比 ---
        ax1 = axes[0, col]
        ax1.scatter(trans_values, xgb_values, alpha=0.7, s=100, c='steelblue')
        
        # 标注重要特征
        threshold = max(np.max(trans_values), np.max(xgb_values)) * 0.3
        for i, f in enumerate(short_names):
            if trans_values[i] > threshold or xgb_values[i] > threshold:
                ax1.annotate(f, (trans_values[i], xgb_values[i]), 
                           fontsize=10, alpha=0.85)
        
        max_val = max(max(trans_values), max(xgb_values)) * 1.1
        ax1.plot([0, max_val], [0, max_val], 'r--', alpha=0.6, label='y=x')
        ax1.set_xlabel(f'{method1_name} Importance')
        ax1.set_ylabel(f'{method2_name} Importance')
        ax1.set_title(f'{name}: Importance Correlation\n(Spearman ρ={spearman:.3f})')
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax1.set_xlim(left=0)
        ax1.set_ylim(bottom=0)
        
        # --- 第2行：排名散点图 ---
        ax2 = axes[1, col]
        colors = ['red' if abs(trans_rank[i] - xgb_rank[i]) > 5 else 'darkgreen' 
                  for i in range(len(features))]
        ax2.scatter(trans_rank, xgb_rank, alpha=0.7, s=100, c=colors)
        
        for i, f in enumerate(short_names):
            ax2.annotate(f, (trans_rank[i], xgb_rank[i]), fontsize=9, alpha=0.85)
        
        n_features = len(features)
        ax2.plot([1, n_features], [1, n_features], 'r--', alpha=0.6, label='y=x')
        ax2.set_xlabel(f'{method1_name} Rank')
        ax2.set_ylabel(f'{method2_name} Rank')
        ax2.set_title(f'{name}: Rank Correlation\n(Spearman ρ={rank_spearman:.3f})')
        ax2.set_xlim(0.5, n_features + 0.5)
        ax2.set_ylim(0.5, n_features + 0.5)
        ax2.set_xticks(range(1, n_features + 1, max(1, n_features // 10)))
        ax2.set_yticks(range(1, n_features + 1, max(1, n_features // 10)))
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # --- 第3行：并排柱状图 (Top 10) ---
        ax3 = axes[2, col]
        sorted_idx = np.argsort(trans_values)[::-1][:10]
        top_features = [short_names[i] for i in sorted_idx]
        top_trans = trans_values[sorted_idx]
        top_xgb = xgb_values[sorted_idx]
        
        x = np.arange(len(top_features))
        width = 0.35
        ax3.bar(x - width/2, top_trans, width, label=method1_name, 
               alpha=0.9, color='steelblue')
        ax3.bar(x + width/2, top_xgb, width, label=method2_name, 
               alpha=0.9, color='darkorange')
        ax3.set_xticks(x)
        ax3.set_xticklabels(top_features, rotation=45, ha='right')
        ax3.set_ylabel('Importance')
        ax3.set_title(f'{name}: Top 10 Features (by {method1_name})')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    return fig


def plot_bubble_chart(
    data: pd.DataFrame,
    x_col: str = 'parameters',
    y_col: str = 'f1_score',
    size_col: str = 'accuracy',
    color_col: str = 'dataset',
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None
):
    """
    绘制气泡图
    
    用于展示多维度数据的关系。
    
    Args:
        data: DataFrame 包含绘图数据
        x_col: x轴列名
        y_col: y轴列名
        size_col: 气泡大小列名
        color_col: 颜色分组列名
        figsize: 图像大小
        save_path: 保存路径
        
    Returns:
        fig: matplotlib figure
    """
    import pandas as pd
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 按颜色分组绘制
    for color_val in data[color_col].unique():
        subset = data[data[color_col] == color_val]
        ax.scatter(subset[x_col], subset[y_col], 
                  s=subset[size_col] * 1000,  # 缩放气泡大小
                  alpha=0.6, label=color_val)
    
    ax.set_xlabel(x_col.replace('_', ' ').title())
    ax.set_ylabel(y_col.replace('_', ' ').title())
    ax.legend(title=color_col.replace('_', ' ').title())
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    return fig
