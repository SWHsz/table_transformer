"""
特征重要性分析模块

使用 XGBoost 训练分类器并分析特征重要性，
同时支持与 FlowSem-MAE 特征重要性的对比分析。

主要功能：
- 使用 XGBoost 训练分类器
- 计算和聚合特征重要性
- 与 FlowSem-MAE 特征重要性进行对比
- 计算相关性指标（Spearman、Kendall Tau）
- 生成对比可视化

使用方法：
    from src.analysis.feature_importance import (
        train_xgboost_classifier,
        compute_feature_importance,
        compare_feature_importance,
        FeatureImportanceAnalyzer
    )
    
    # 训练 XGBoost 并获取特征重要性
    model, importance_df = train_xgboost_classifier(X, y, feature_names)
    
    # 对比两种方法的特征重要性
    results = compare_feature_importance(flowsem_mae_imp, xgboost_imp, "Dataset Name")
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from scipy.stats import spearmanr, kendalltau
import os


def train_xgboost_classifier(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 500,
    max_depth: int = 8,
    learning_rate: float = 0.05,
    device: str = "cuda:0"
) -> Tuple:
    """
    训练 XGBoost 分类器
    
    Args:
        X: 特征数据 [N, T, F] 或 [N, T*F]
        y: 标签 [N]
        feature_names: 特征名称列表
        test_size: 验证集比例
        random_state: 随机种子
        n_estimators: 树的数量
        max_depth: 最大深度
        learning_rate: 学习率
        device: 训练设备
        
    Returns:
        model: 训练好的 XGBoost 模型
        results: 包含训练结果的字典
    """
    from xgboost import XGBClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    
    # 处理输入数据形状
    if len(X.shape) == 3:
        N, T, F = X.shape
        X_flat = X.reshape(N, T * F)
    else:
        X_flat = X
        # 尝试推断 T 和 F
        if feature_names:
            F = len(feature_names)
            T = X_flat.shape[1] // F
        else:
            T, F = None, None
    
    print(f"Input shape: {X.shape}, Flattened: {X_flat.shape}")
    
    # 划分训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_flat, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")
    
    # 训练 XGBoost
    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(np.unique(y)),
        eval_metric="mlogloss",
        tree_method="hist",
        device=device,
    )
    
    print("Training XGBoost...")
    model.fit(X_train, y_train, verbose=True, eval_set=[(X_val, y_val)])
    
    # 评估
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\nValidation Accuracy = {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))
    
    results = {
        'model': model,
        'accuracy': acc,
        'X_val': X_val,
        'y_val': y_val,
        'y_pred': y_pred,
        'T': T,
        'F': F
    }
    
    return model, results


def compute_feature_importance(
    model,
    feature_names: Optional[List[str]] = None,
    T: Optional[int] = None,
    F: Optional[int] = None,
    importance_type: str = 'gain'
) -> pd.DataFrame:
    """
    计算并聚合特征重要性
    
    将展平后的特征重要性 [T*F] 聚合回原始特征维度 [F]
    
    Args:
        model: 训练好的 XGBoost 模型
        feature_names: 原始特征名称列表
        T: 时间步数
        F: 特征数
        importance_type: 重要性类型 ('gain', 'weight', 'cover')
        
    Returns:
        df: 特征重要性 DataFrame，按重要性排序
    """
    # 获取重要性
    if importance_type == 'gain':
        importance = model.feature_importances_
    else:
        importance_dict = model.get_booster().get_score(importance_type=importance_type)
        # 转换为数组
        importance = np.zeros(model.feature_importances_.shape[0])
        for idx, val in importance_dict.items():
            # XGBoost 返回的索引格式为 'f0', 'f1', ...
            feat_idx = int(idx[1:])
            importance[feat_idx] = val
    
    # 聚合到原始特征维度
    if T is not None and F is not None:
        importance_per_feature = np.zeros(F)
        for t in range(T):
            for f in range(F):
                idx = t * F + f  # 展平后的索引
                if idx < len(importance):
                    importance_per_feature[f] += importance[idx]
        
        # 归一化
        importance_per_feature = importance_per_feature / importance_per_feature.sum()
        
        # 创建 DataFrame
        if feature_names and len(feature_names) == F:
            names = feature_names
        else:
            names = [f'Feature_{i}' for i in range(F)]
        
        df = pd.DataFrame({
            'feature_name': names,
            'importance': importance_per_feature,
        })
    else:
        # 无法聚合，直接返回展平的重要性
        if feature_names and len(feature_names) == len(importance):
            names = feature_names
        else:
            names = [f'Feature_{i}' for i in range(len(importance))]
        
        df = pd.DataFrame({
            'feature_name': names,
            'importance': importance / importance.sum(),
        })
    
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    
    return df


def analyze_correlation(
    flowsem_mae_imp: Dict[str, float],
    xgboost_imp: Dict[str, float],
    dataset_name: str
) -> Dict:
    """
    分析两种方法的特征重要性相关性
    
    计算 Spearman 相关系数、Kendall Tau、排名相关性以及 Top-K 重叠率。
    
    Args:
        flowsem_mae_imp: FlowSem-MAE 特征重要性字典 {feature: importance}
        xgboost_imp: XGBoost 特征重要性字典 {feature: importance}
        dataset_name: 数据集名称（用于日志输出）
        
    Returns:
        results: 包含各种相关性指标的字典
    """
    # 获取共同特征
    features = list(set(flowsem_mae_imp.keys()) & set(xgboost_imp.keys()))
    
    if len(features) == 0:
        raise ValueError("No common features found between the two importance dictionaries")
    
    trans_values = np.array([flowsem_mae_imp[f] for f in features])
    xgb_values = np.array([xgboost_imp[f] for f in features])
    
    # 计算相关系数
    spearman_corr, spearman_p = spearmanr(trans_values, xgb_values)
    kendall_corr, kendall_p = kendalltau(trans_values, xgb_values)
    
    # 计算排名 (值越大排名越靠前，即排名1最重要)
    trans_rank = len(features) - np.argsort(np.argsort(trans_values))
    xgb_rank = len(features) - np.argsort(np.argsort(xgb_values))
    
    # 排名相关性
    rank_spearman, rank_p = spearmanr(trans_rank, xgb_rank)
    
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    print(f"Spearman Correlation (values): {spearman_corr:.4f} (p={spearman_p:.4e})")
    print(f"Kendall Tau (values):          {kendall_corr:.4f} (p={kendall_p:.4e})")
    print(f"Spearman Correlation (ranks):  {rank_spearman:.4f} (p={rank_p:.4e})")
    
    # Top-5 重叠分析
    trans_top5 = set([f for f, _ in sorted(flowsem_mae_imp.items(), key=lambda x: -x[1])[:5]])
    xgb_top5 = set([f for f, _ in sorted(xgboost_imp.items(), key=lambda x: -x[1])[:5]])
    overlap = trans_top5 & xgb_top5
    
    # Top-10 重叠分析
    trans_top10 = set([f for f, _ in sorted(flowsem_mae_imp.items(), key=lambda x: -x[1])[:10]])
    xgb_top10 = set([f for f, _ in sorted(xgboost_imp.items(), key=lambda x: -x[1])[:10]])
    overlap_10 = trans_top10 & xgb_top10
    
    print(f"\nTop-5 Features:")
    print(f"  Flowsem-MAE: {sorted(trans_top5)}")
    print(f"  XGBoost:     {sorted(xgb_top5)}")
    print(f"  Overlap:     {sorted(overlap)} ({len(overlap)}/5 = {len(overlap)/5*100:.0f}%)")
    
    print(f"\nTop-10 Features:")
    print(f"  Overlap:     {sorted(overlap_10)} ({len(overlap_10)}/10 = {len(overlap_10)/10*100:.0f}%)")
    
    # 创建对比 DataFrame
    df = pd.DataFrame({
        'feature': features,
        'Flowsem-MAE_importance': trans_values,
        'Flowsem-MAE_rank': trans_rank,
        'xgboost_importance': xgb_values,
        'xgboost_rank': xgb_rank,
        'rank_diff': np.abs(trans_rank - xgb_rank),
    })
    df = df.sort_values('Flowsem-MAE_rank')
    
    print(f"\nDetailed Comparison:")
    print(df.to_string(index=False))
    
    return {
        'spearman': spearman_corr,
        'kendall': kendall_corr,
        'rank_spearman': rank_spearman,
        'top5_overlap': len(overlap),
        'top10_overlap': len(overlap_10),
        'df': df,
        'trans_values': trans_values,
        'xgb_values': xgb_values,
        'trans_rank': trans_rank,
        'xgb_rank': xgb_rank,
        'features': features,
    }


def create_summary_table(
    results_dict: Dict[str, Dict]
) -> pd.DataFrame:
    """
    创建汇总表格
    
    Args:
        results_dict: 数据集名称到结果字典的映射
        
    Returns:
        summary: 汇总 DataFrame
    """
    metrics = ['Spearman Correlation', 'Kendall Tau', 'Rank Spearman', 
               'Top-5 Overlap', 'Top-10 Overlap']
    
    data = {'Metric': metrics}
    
    for dataset_name, results in results_dict.items():
        data[dataset_name] = [
            f"{results['spearman']:.4f}",
            f"{results['kendall']:.4f}",
            f"{results['rank_spearman']:.4f}",
            f"{results['top5_overlap']}/5 ({results['top5_overlap']/5*100:.0f}%)",
            f"{results['top10_overlap']}/10 ({results['top10_overlap']/10*100:.0f}%)",
        ]
    
    return pd.DataFrame(data)


def create_latex_table(
    results_dict: Dict[str, Dict]
) -> str:
    """
    生成 LaTeX 表格
    
    Args:
        results_dict: 数据集名称到结果字典的映射
        
    Returns:
        latex: LaTeX 表格字符串
    """
    dataset_names = list(results_dict.keys())
    
    latex = r"""\begin{table}[htbp]
\centering
\caption{Feature Importance Correlation between Flowsem-MAE and XGBoost}
\label{tab:feature_importance}
\begin{tabular}{l""" + "c" * len(dataset_names) + r"""}
\toprule
\textbf{Metric}"""
    
    for name in dataset_names:
        latex += f" & \\textbf{{{name}}}"
    latex += r""" \\
\midrule
"""
    
    # Spearman Correlation
    latex += "Spearman Correlation"
    for name in dataset_names:
        latex += f" & {results_dict[name]['spearman']:.3f}"
    latex += r""" \\
"""
    
    # Kendall Tau
    latex += "Kendall Tau"
    for name in dataset_names:
        latex += f" & {results_dict[name]['kendall']:.3f}"
    latex += r""" \\
"""
    
    # Top-5 Overlap
    latex += "Top-5 Overlap"
    for name in dataset_names:
        r = results_dict[name]
        latex += f" & {r['top5_overlap']}/5 ({r['top5_overlap']/5*100:.0f}\\%)"
    latex += r""" \\
"""
    
    # Top-10 Overlap
    latex += "Top-10 Overlap"
    for name in dataset_names:
        r = results_dict[name]
        latex += f" & {r['top10_overlap']}/10 ({r['top10_overlap']/10*100:.0f}\\%)"
    latex += r""" \\
"""
    
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return latex


class FeatureImportanceAnalyzer:
    """
    特征重要性分析器
    
    整合 XGBoost 训练和特征重要性对比分析的功能。
    """
    
    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        mvm_features: Optional[List[str]] = None
    ):
        """
        Args:
            feature_names: 所有特征名称列表
            mvm_features: MVM 特征名称列表（用于筛选）
        """
        self.feature_names = feature_names
        self.mvm_features = mvm_features
        self.model = None
        self.importance_df = None
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs
    ) -> 'FeatureImportanceAnalyzer':
        """
        训练 XGBoost 分类器
        
        Args:
            X: 特征数据 [N, T, F] 或 [N, T*F]
            y: 标签 [N]
            **kwargs: 传递给 train_xgboost_classifier 的其他参数
            
        Returns:
            self
        """
        self.model, results = train_xgboost_classifier(
            X, y, self.feature_names, **kwargs
        )
        
        # 计算特征重要性
        self.importance_df = compute_feature_importance(
            self.model,
            self.mvm_features or self.feature_names,
            T=results.get('T'),
            F=results.get('F') or len(self.mvm_features or self.feature_names or [])
        )
        
        return self
    
    def get_importance_dict(self) -> Dict[str, float]:
        """
        获取特征重要性字典
        
        Returns:
            importance_dict: {feature_name: importance}
        """
        if self.importance_df is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        return dict(zip(
            self.importance_df['feature_name'],
            self.importance_df['importance']
        ))
    
    def save_importance(self, path: str):
        """
        保存特征重要性到 CSV
        
        Args:
            path: 保存路径
        """
        if self.importance_df is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        self.importance_df.to_csv(path, index=False)
        print(f"Feature importance saved to: {path}")
    
    def compare_with_flowsem_mae(
        self,
        flowsem_mae_imp: Dict[str, float],
        dataset_name: str = "Dataset"
    ) -> Dict:
        """
        与 FlowSem-MAE 特征重要性进行对比
        
        Args:
            flowsem_mae_imp: FlowSem-MAE 特征重要性字典
            dataset_name: 数据集名称
            
        Returns:
            results: 对比结果字典
        """
        xgboost_imp = self.get_importance_dict()
        return analyze_correlation(flowsem_mae_imp, xgboost_imp, dataset_name)


def compare_feature_importance(
    flowsem_mae_imp: Dict[str, float],
    xgboost_imp: Dict[str, float],
    dataset_name: str = "Dataset"
) -> Dict:
    """
    对比 FlowSem-MAE 和 XGBoost 的特征重要性
    
    这是 analyze_correlation 的别名函数，提供更直观的函数名。
    
    Args:
        flowsem_mae_imp: FlowSem-MAE 特征重要性字典
        xgboost_imp: XGBoost 特征重要性字典
        dataset_name: 数据集名称
        
    Returns:
        results: 对比结果字典
    """
    return analyze_correlation(flowsem_mae_imp, xgboost_imp, dataset_name)
