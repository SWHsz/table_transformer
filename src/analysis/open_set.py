"""
开集识别（Open-Set Recognition）分析模块

提供基于以下方法的开集检测功能：
1. 基于距离的标准（到类别均值的马氏距离）
2. 基于分数的标准（能量分数）
3. 混合标准（距离 OR 分数触发未知）

主要用途：
- 训练阶段拟合已知类别的分布
- 校准阈值（使用验证集或少量未知样本）
- 预测开集标签（已知类别或未知）
"""

import torch
from typing import Optional, Dict, Tuple


class OpenSetDetector:
    """
    开集检测器，支持多种检测策略：
    
    1. 基于距离的检测：计算样本到各类别均值的马氏距离
    2. 基于能量分数的检测：使用 softmax 输出的能量分数
    3. 混合检测：结合距离和能量分数
    """

    def __init__(
        self,
        num_classes: int,
        device: Optional[torch.device] = None,
        covariance_eps: float = 1e-4,
    ):
        """
        初始化开集检测器。
        
        Args:
            num_classes: 已知类别数量
            device: 计算设备（CPU/GPU）
            covariance_eps: 协方差矩阵正则化参数
        """
        self.num_classes = num_classes
        self.device = device
        self.covariance_eps = covariance_eps

        self.class_means: Optional[torch.Tensor] = None  # [C, D]
        self.inv_cov: Optional[torch.Tensor] = None  # [D, D], shared covariance inverse

        self.distance_threshold: Optional[float] = None
        self.score_threshold: Optional[float] = None

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        """将张量移动到指定设备。"""
        return x.to(self.device) if self.device is not None else x

    def fit_known(self, known_embeddings: torch.Tensor, known_labels: torch.Tensor) -> None:
        """
        从已知样本中拟合类别均值和共享协方差矩阵的逆。
        
        Args:
            known_embeddings: 已知样本的嵌入向量 [N, D]
            known_labels: 已知样本的标签 [N]，取值范围 [0, num_classes-1]
            
        Raises:
            ValueError: 如果某个类别没有样本
        """
        emb = self._to_device(known_embeddings).float()
        y = self._to_device(known_labels).long()
        if emb.ndim != 2:
            raise ValueError(f"known_embeddings must be [N, D], got {emb.shape}")

        n, d = emb.shape
        means = []
        centered_chunks = []

        for c in range(self.num_classes):
            mask = y == c
            if not torch.any(mask):
                raise ValueError(f"Class {c} has no known samples, cannot fit OpenSetDetector.")
            emb_c = emb[mask]
            mu_c = emb_c.mean(dim=0)
            means.append(mu_c)
            centered_chunks.append(emb_c - mu_c)

        self.class_means = torch.stack(means, dim=0)  # [C, D]

        centered_all = torch.cat(centered_chunks, dim=0)  # [N, D]
        cov = (centered_all.T @ centered_all) / max(centered_all.shape[0] - 1, 1)  # [D, D]
        cov = cov + self.covariance_eps * torch.eye(d, device=cov.device, dtype=cov.dtype)
        self.inv_cov = torch.linalg.inv(cov)

    def mahalanobis_min_distance(self, embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算到每个类别均值的马氏距离，返回最小距离和最近的类别。
        
        Args:
            embeddings: 输入嵌入向量 [B, D]
            
        Returns:
            min_distance: 最小马氏距离 [B]
            nearest_class: 最近的类别索引 [B]
            
        Raises:
            RuntimeError: 如果检测器尚未拟合
        """
        if self.class_means is None or self.inv_cov is None:
            raise RuntimeError("Detector is not fitted. Call fit_known first.")

        emb = self._to_device(embeddings).float()  # [B, D]
        if emb.ndim != 2:
            raise ValueError(f"embeddings must be [B, D], got {emb.shape}")

        delta = emb.unsqueeze(1) - self.class_means.unsqueeze(0)  # [B, C, D]
        md2 = torch.einsum("bcd,dd,bcd->bc", delta, self.inv_cov, delta).clamp_min(0.0)  # [B, C]
        md = torch.sqrt(md2 + 1e-12)
        min_dist, nearest_class = torch.min(md, dim=1)
        return min_dist, nearest_class

    @staticmethod
    def energy_score(logits: torch.Tensor, temperature: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算能量分数和预测的类别。
        
        能量分数越大，样本越可能是未知类别。
        
        Args:
            logits: 模型输出的 logits [B, C]
            temperature: 温度参数，控制 softmax 的平滑程度
            
        Returns:
            energy: 能量分数 [B]
            pred_class: 预测的类别索引 [B]
        """
        pred_class = torch.argmax(logits, dim=1)
        energy = -temperature * torch.logsumexp(logits / temperature, dim=1)
        return energy, pred_class

    def calibrate_thresholds(
        self,
        val_logits: torch.Tensor,
        val_embeddings: torch.Tensor,
        val_known_labels: Optional[torch.Tensor] = None,
        unknown_logits: Optional[torch.Tensor] = None,
        unknown_embeddings: Optional[torch.Tensor] = None,
        known_quantile: float = 0.95,
    ) -> Dict[str, float]:
        """
        自动选择阈值。
        
        情况 A（仅验证集已知样本）：
          - 距离阈值 = quantile(dist_known, known_quantile)
          - 分数阈值 = quantile(energy_known, known_quantile)
        
        情况 B（提供少量未知样本）：
          - 通过最大化平衡准确率优化每个阈值
        
        Args:
            val_logits: 验证集的 logits
            val_embeddings: 验证集的嵌入向量
            val_known_labels: 验证集的标签（可选）
            unknown_logits: 未知样本的 logits（可选）
            unknown_embeddings: 未知样本的嵌入向量（可选）
            known_quantile: 已知样本的分位数阈值
            
        Returns:
            包含 distance_threshold 和 score_threshold 的字典
        """
        if not (0.0 < known_quantile < 1.0):
            raise ValueError("known_quantile must be in (0, 1).")

        val_logits = self._to_device(val_logits).float()
        val_embeddings = self._to_device(val_embeddings).float()
        known_dist, _ = self.mahalanobis_min_distance(val_embeddings)
        known_score, _ = self.energy_score(val_logits)

        if unknown_logits is None or unknown_embeddings is None:
            dist_thr = torch.quantile(known_dist, torch.tensor(known_quantile, device=known_dist.device)).item()
            score_thr = torch.quantile(known_score, torch.tensor(known_quantile, device=known_score.device)).item()
            self.distance_threshold = float(dist_thr)
            self.score_threshold = float(score_thr)
            return {"distance_threshold": self.distance_threshold, "score_threshold": self.score_threshold}

        unknown_logits = self._to_device(unknown_logits).float()
        unknown_embeddings = self._to_device(unknown_embeddings).float()
        unknown_dist, _ = self.mahalanobis_min_distance(unknown_embeddings)
        unknown_score, _ = self.energy_score(unknown_logits)

        self.distance_threshold = self._optimize_distance_threshold(known_dist, unknown_dist)
        self.score_threshold = self._optimize_score_threshold(known_score, unknown_score)
        return {"distance_threshold": self.distance_threshold, "score_threshold": self.score_threshold}

    @staticmethod
    def _balanced_accuracy(known_pred_unknown: torch.Tensor, unknown_pred_unknown: torch.Tensor) -> torch.Tensor:
        """计算平衡准确率。"""
        # known_true=0, unknown_true=1
        tpr_unknown = unknown_pred_unknown.float().mean()
        tnr_known = 1.0 - known_pred_unknown.float().mean()
        return 0.5 * (tpr_unknown + tnr_known)

    def _optimize_distance_threshold(self, known_dist: torch.Tensor, unknown_dist: torch.Tensor) -> float:
        """优化距离阈值（未知样本的距离应大于阈值）。"""
        candidates = torch.quantile(
            torch.cat([known_dist, unknown_dist], dim=0),
            torch.linspace(0.01, 0.99, 99, device=known_dist.device),
        )
        best_thr = candidates[0]
        best_bacc = torch.tensor(-1.0, device=known_dist.device)
        for thr in candidates:
            known_pred_unknown = known_dist > thr
            unknown_pred_unknown = unknown_dist > thr
            bacc = self._balanced_accuracy(known_pred_unknown, unknown_pred_unknown)
            if bacc > best_bacc:
                best_bacc = bacc
                best_thr = thr
        return float(best_thr.item())

    def _optimize_score_threshold(self, known_score: torch.Tensor, unknown_score: torch.Tensor) -> float:
        """优化能量分数阈值（未知样本的能量应大于阈值）。"""
        candidates = torch.quantile(
            torch.cat([known_score, unknown_score], dim=0),
            torch.linspace(0.01, 0.99, 99, device=known_score.device),
        )
        best_thr = candidates[0]
        best_bacc = torch.tensor(-1.0, device=known_score.device)
        for thr in candidates:
            known_pred_unknown = known_score > thr
            unknown_pred_unknown = unknown_score > thr
            bacc = self._balanced_accuracy(known_pred_unknown, unknown_pred_unknown)
            if bacc > best_bacc:
                best_bacc = bacc
                best_thr = thr
        return float(best_thr.item())

    def predict_open_set(
        self,
        logits: torch.Tensor,
        embeddings: torch.Tensor,
        distance_threshold: Optional[float] = None,
        score_threshold: Optional[float] = None,
        use_distance: bool = True,
        use_score: bool = True,
    ) -> torch.Tensor:
        """
        预测开集标签。
        
        输出标签：
          - 已知类别: 0..C-1
          - 未知: -1
        
        混合规则：
          如果 (距离触发) OR (分数触发): 判定为未知
        
        Args:
            logits: 模型输出的 logits [B, C]
            embeddings: 输入嵌入向量 [B, D]
            distance_threshold: 距离阈值（覆盖已校准的阈值）
            score_threshold: 分数阈值（覆盖已校准的阈值）
            use_distance: 是否使用距离标准
            use_score: 是否使用分数标准
            
        Returns:
            开集标签 [B]
        """
        if not use_distance and not use_score:
            raise ValueError("At least one of use_distance/use_score must be True.")

        logits = self._to_device(logits).float()
        embeddings = self._to_device(embeddings).float()

        energy_score, cls_pred = self.energy_score(logits)  # [B], [B]
        open_set_labels = cls_pred.clone()

        unknown_mask = torch.zeros_like(cls_pred, dtype=torch.bool)

        if use_distance:
            thr_d = self.distance_threshold if distance_threshold is None else distance_threshold
            if thr_d is None:
                raise ValueError("distance_threshold is None. Calibrate or pass distance_threshold.")
            min_dist, _ = self.mahalanobis_min_distance(embeddings)
            unknown_mask = unknown_mask | (min_dist > thr_d)

        if use_score:
            thr_s = self.score_threshold if score_threshold is None else score_threshold
            if thr_s is None:
                raise ValueError("score_threshold is None. Calibrate or pass score_threshold.")
            unknown_mask = unknown_mask | (energy_score > thr_s)

        open_set_labels[unknown_mask] = -1
        return open_set_labels


def detect_open_set_labels(
    logits: torch.Tensor,
    embeddings: torch.Tensor,
    known_embeddings: torch.Tensor,
    known_labels: torch.Tensor,
    unknown_logits: Optional[torch.Tensor] = None,
    unknown_embeddings: Optional[torch.Tensor] = None,
    known_quantile: float = 0.95,
    num_classes: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, float], OpenSetDetector]:
    """
    一站式开集检测辅助函数。
    
    执行以下步骤：
    1. 使用已知嵌入/标签拟合检测器
    2. 校准阈值（使用或不用未知样本）
    3. 预测输入 logits/embeddings 的开集标签
    
    Args:
        logits: 待检测样本的 logits [B, C]
        embeddings: 待检测样本的嵌入向量 [B, D]
        known_embeddings: 已知类别的嵌入向量 [N, D]
        known_labels: 已知类别的标签 [N]
        unknown_logits: 未知样本的 logits（可选）
        unknown_embeddings: 未知样本的嵌入向量（可选）
        known_quantile: 已知样本的分位数阈值
        num_classes: 类别数量（自动推断）
        device: 计算设备
        
    Returns:
        labels: 开集标签 [B]
        thresholds: 包含 distance_threshold 和 score_threshold 的字典
        detector: 拟合好的 OpenSetDetector 实例
    """
    if num_classes is None:
        num_classes = int(known_labels.max().item()) + 1

    detector = OpenSetDetector(num_classes=num_classes, device=device)
    detector.fit_known(known_embeddings=known_embeddings, known_labels=known_labels)
    thresholds = detector.calibrate_thresholds(
        val_logits=logits,
        val_embeddings=embeddings,
        val_known_labels=None,
        unknown_logits=unknown_logits,
        unknown_embeddings=unknown_embeddings,
        known_quantile=known_quantile,
    )
    labels = detector.predict_open_set(logits=logits, embeddings=embeddings)
    return labels, thresholds, detector
