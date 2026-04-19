"""
Table Transformer 训练模块

提供完整的训练和评估功能：
- train_one_epoch: 单 epoch 训练
- evaluate: 模型评估
- run_mvm_v4_pretrain: MVM v4 预训练
- make_mvm_v4_masks: MVM v4 mask 生成
- make_mvm_batch: MVM batch mask 生成
- collect_per_feature_recon_loss: 特征维度重建损失统计
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
from typing import Tuple, Optional, Dict, Any
import logging
import os

from src.config import Config, FEATURE_COLUMNS


def set_seed(seed: int):
    """设置随机种子以确保结果可复现"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_mvm_v4_masks(
    x: torch.Tensor,
    padding_mask: torch.Tensor,
    token_mask_ratio: float = 0.3,
    feat_mask_ratio: float = 0.3,
    mvm_feat_idx: torch.Tensor | None = None,
):
    """
    MVM v4 mask 生成函数
    
    Args:
        x: [B,T,F] 输入张量
        padding_mask: [B,T] True=valid, False=pad
        token_mask_ratio: 时间维度 mask 比例
        feat_mask_ratio: 特征维度 mask 比例
        mvm_feat_idx: MVM 特征列索引 [K]
    
    Returns:
        x_masked: [B,T,F] mask 后的输入
        token_value_mask: [B,T,F] 时间任务 mask
        feat_value_mask: [B,T,F] 特征任务 mask
    """
    cfg_d = Config.dataset
    B, T, F = x.shape
    device = x.device

    # 1) 时间 token mask：随机选若干时间步，整行 mask
    rand_t = torch.rand(B, T, device=device)
    token_mask_t = (rand_t < token_mask_ratio) & padding_mask
    token_value_mask = token_mask_t.unsqueeze(-1).expand(B, T, F)

    # 2) 特征列 mask：在 MVM_FEATURES 中随机选列
    if mvm_feat_idx is None:
        feat_candidates = torch.arange(F, device=device)
    else:
        feat_candidates = mvm_feat_idx.to(device)

    Fm = feat_candidates.numel()
    if Fm == 0:
        feat_value_mask = torch.zeros_like(token_value_mask, dtype=torch.bool)
    else:
        rand_f = torch.rand(Fm, device=device)
        feat_mask_f = (rand_f < feat_mask_ratio)
        feat_mask_full = torch.zeros(F, dtype=torch.bool, device=device)
        feat_mask_full[feat_candidates] = feat_mask_f
        feat_value_mask = feat_mask_full.view(1, 1, F).expand(B, T, F)
        feat_value_mask = feat_value_mask & padding_mask.unsqueeze(-1)

    # 3) 合并两种 mask
    union_mask = token_value_mask | feat_value_mask
    x_masked = x.clone()
    x_masked[union_mask] = 0.0

    return x_masked, token_value_mask, feat_value_mask


def make_mvm_batch(x, padding_mask, mask_ratio: float = 0.15):
    """
    MVM batch mask 生成（旧版本）
    
    Args:
        x: [B,T,F]
        padding_mask: [B,T] True=valid, False=pad
        mask_ratio: mask 比例
    
    Returns:
        x_masked: [B,T,F]
        value_mask: [B,T,F] True=需要预测的位置
    """
    B, T, F = x.shape
    rand_t = torch.rand(B, T, device=x.device)
    token_mask = (rand_t < mask_ratio) & padding_mask
    value_mask = token_mask.unsqueeze(-1).expand(B, T, F)
    x_masked = x.clone()
    x_masked[value_mask] = 0.0
    return x_masked, value_mask


def train_one_epoch(
    model, 
    train_loader, 
    optimizer, 
    criterion, 
    device, 
    epoch: int
) -> Tuple[float, float]:
    """
    单 epoch 训练
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 计算设备
        epoch: 当前 epoch
    
    Returns:
        epoch_loss: 平均损失
        epoch_acc: 准确率
    """
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    with tqdm(train_loader, desc=f"Epoch {epoch}", unit="batch") as pbar:
        for batch_idx, (x_batch, attn_mask, labels) in enumerate(pbar):
            lr = optimizer.param_groups[0]['lr']
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.long().to(device)

            optimizer.zero_grad()
            logits, _ = model(x_batch, padding_mask=attn_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

            pbar.set_postfix({
                'Train Loss': running_loss / (pbar.n + 1),
                'Train Acc': running_correct / running_total,
                'LR': lr
            })

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc


def evaluate(
    model, 
    test_loader, 
    criterion, 
    device
) -> Tuple[float, float, float, float, float]:
    """
    模型评估
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 计算设备
    
    Returns:
        epoch_loss: 平均损失
        epoch_acc: 准确率
        macro_f1: 宏平均 F1 分数
        macro_precision: 宏平均精确率
        macro_recall: 宏平均召回率
    """
    from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
    
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_batch, attn_mask, labels in test_loader:
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)

            logits, _ = model(x_batch, padding_mask=attn_mask)
            loss = criterion(logits, labels)

            running_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    
    # 计算各种指标
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    
    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    
    return epoch_loss, epoch_acc, macro_f1, macro_precision, macro_recall


def run_mvm_v4_pretrain(model, train_loader, device):
    """
    MVM v4 预训练循环
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        device: 计算设备
    """
    cfg_t = Config.training
    cfg_p = Config.pretrain
    cfg_misc = Config.miscellaneous
    
    mvm_epochs = getattr(cfg_p, "MVM_EPOCHS", 50)
    token_mask_ratio = getattr(cfg_p, "TOKEN_MASK_RATIO", 0.3)
    feat_mask_ratio = getattr(cfg_p, "FEAT_MASK_RATIO", 0.3)
    lambda_time = getattr(cfg_p, "LAMBDA_TIME", 1.0)
    lambda_feat = getattr(cfg_p, "LAMBDA_FEAT", 1.0)

    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg_t.LEARNING_RATE,
        weight_decay=1e-4,
    )
    loss_fn = nn.MSELoss()

    mvm_feat_idx = torch.tensor(Config.pretrain.MVM_FEATURE_IDX, device=device)
    watch_feat_idx_global = getattr(cfg_p, "WATCH_FEATURE_IDX", [])
    watch_feat_idx_global = torch.tensor(watch_feat_idx_global, device=device)
    
    if len(watch_feat_idx_global) > 0:
        watch_local_mask = (mvm_feat_idx.unsqueeze(0) == watch_feat_idx_global.unsqueeze(1))
        watch_local_pos = watch_local_mask.long().argmax(dim=1)
        valid = watch_local_mask.any(dim=1)
        watch_local_pos = watch_local_pos[valid]
        watch_feat_idx_global = watch_feat_idx_global[valid]
    else:
        watch_local_pos = torch.tensor([], dtype=torch.long, device=device)

    for epoch in range(2, mvm_epochs + 2):
        model.train()
        total_loss = 0.0
        total_time_loss = 0.0
        total_feat_loss = 0.0
        total_time_count = 0
        total_feat_count = 0

        with tqdm(train_loader, desc=f"Epoch {epoch}/{mvm_epochs}", unit="batch") as pbar:
            for x_batch, attn_mask, _ in pbar:
                x_batch = x_batch.to(device)
                attn_mask = attn_mask.to(device)

                x_masked, token_value_mask, feat_value_mask = make_mvm_v4_masks(
                    x_batch,
                    attn_mask,
                    token_mask_ratio=token_mask_ratio,
                    feat_mask_ratio=feat_mask_ratio,
                    mvm_feat_idx=mvm_feat_idx,
                )

                pred = model(x_masked, padding_mask=attn_mask)
                pred_mvm = pred[:, :, mvm_feat_idx]
                target_mvm = x_batch[:, :, mvm_feat_idx]
                token_mask_mvm = token_value_mask[:, :, mvm_feat_idx]
                feat_mask_mvm = feat_value_mask[:, :, mvm_feat_idx]

                loss_time = torch.tensor(0.0, device=device)
                loss_feat = torch.tensor(0.0, device=device)
                used_time = False
                used_feat = False

                if token_mask_mvm.any():
                    loss_time = loss_fn(
                        pred_mvm[token_mask_mvm],
                        target_mvm[token_mask_mvm],
                    )
                    total_time_loss += loss_time.item() * token_mask_mvm.sum().item()
                    total_time_count += token_mask_mvm.sum().item()
                    used_time = True

                if feat_mask_mvm.any():
                    loss_feat = loss_fn(
                        pred_mvm[feat_mask_mvm],
                        target_mvm[feat_mask_mvm],
                    )
                    total_feat_loss += loss_feat.item() * feat_mask_mvm.sum().item()
                    total_feat_count += feat_mask_mvm.sum().item()
                    used_feat = True

                if not (used_time or used_feat):
                    continue

                loss = lambda_time * loss_time + lambda_feat * loss_feat
                total_loss += loss.item()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                
                if watch_local_pos.numel() > 0:
                    with torch.no_grad():
                        total_mask_mvm = token_mask_mvm | feat_mask_mvm
                        sq_err = (pred_mvm - target_mvm) ** 2
                        per_watch_loss = []
                        for j, k_local in enumerate(watch_local_pos):
                            mask_k = total_mask_mvm[:, :, k_local]
                            if mask_k.any():
                                err_k = sq_err[:, :, k_local]
                                loss_k = (err_k[mask_k]).mean()
                                per_watch_loss.append(loss_k.item())
                            else:
                                per_watch_loss.append(float('nan'))
                        watch_log = {
                            f"feat[{int(watch_feat_idx_global[j].item())}]": f"{per_watch_loss[j]:.4f}"
                            for j in range(len(per_watch_loss))
                        }
                else:
                    watch_log = {}
                    
                logging.info(
                    f"[MVMv4] Epoch {epoch} | "
                    f"Batch Loss: {loss.item():.4f} | "
                    f"Time Loss: {loss_time.item():.6f} | "
                    f"Feat Loss: {loss_feat.item():.6f} | "
                    f"{watch_log}"
                )
                
                pbar.set_postfix({
                    'Train Loss': total_loss / (pbar.n + 1),
                    'Time Loss': total_time_loss / (total_time_count + 1e-6),
                    'Feat Loss': total_feat_loss / (total_feat_count + 1e-6)
                })

        if total_time_count > 0:
            avg_time_loss = total_time_loss / total_time_count
        else:
            avg_time_loss = 0.0

        if total_feat_count > 0:
            avg_feat_loss = total_feat_loss / total_feat_count
        else:
            avg_feat_loss = 0.0

        print(
            f"[MVMv4] Epoch {epoch}/{mvm_epochs} | "
            f"Total loss: {total_loss:.4f} | "
            f"Time loss(avg per masked): {avg_time_loss:.6f} | "
            f"Feat loss(avg per masked): {avg_feat_loss:.6f}"
        )

        # 根据模型 embedding 类型和特征数量生成有区分度的文件名
        emb_tag = "shared" if hasattr(model.embedding, 'shared_linear') else "perfeature"
        feat_tag = "allfeats" if len(Config.pretrain.MVM_FEATURE_IDX) == len(FEATURE_COLUMNS) else "mvmfeats"
        save_path = os.path.join(
            cfg_misc.MODEL_SAVE_PATH,
            f"mvm_v4_mawi_{emb_tag}_{feat_tag}_epoch{epoch}.pth"
        )
        torch.save(model.state_dict(), save_path)
        print(f"[INFO] Saved MVM v4 pretrained model to {save_path}")


def collect_per_feature_recon_loss(model, dataloader, device, num_features):
    """
    统计每个特征维度在 MVM v4 下的平均重建 MSE
    
    Args:
        model: 模型
        dataloader: 数据加载器
        device: 计算设备
        num_features: 特征数量
    
    Returns:
        mean_feature_loss: 每个特征的平均重建损失 [num_features]
    """
    cfg_p = Config.pretrain
    mvm_feat_idx = torch.tensor(cfg_p.MVM_FEATURE_IDX, device=device)

    model.eval()
    feature_loss_sum = torch.zeros(num_features, device=device)
    feature_count = torch.zeros(num_features, device=device)

    with torch.no_grad():
        for x_batch, attn_mask, _ in dataloader:
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)

            x_masked, token_value_mask, feat_value_mask = make_mvm_v4_masks(
                x_batch,
                attn_mask,
                token_mask_ratio=cfg_p.MVM_MASK_RATIO,
                feat_mask_ratio=cfg_p.MVM_MASK_RATIO,
                mvm_feat_idx=mvm_feat_idx,
            )

            pred = model(x_masked, padding_mask=attn_mask)
            diff = (pred - x_batch) ** 2
            mask = token_value_mask | feat_value_mask

            loss_per_f = (diff * mask).sum(dim=(0, 1))
            count_per_f = mask.sum(dim=(0, 1)) + 1e-8

            feature_loss_sum += loss_per_f
            feature_count += count_per_f

    mean_feature_loss = (feature_loss_sum / feature_count).detach().cpu().numpy()
    return mean_feature_loss


def run_classification_training(
    model,
    train_loader,
    val_loader,
    device,
    optimizer,
    criterion,
    scheduler,
    cfg_t,
    cfg_misc,
    logger=None
):
    """
    分类任务训练主循环
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        device: 计算设备
        optimizer: 优化器
        criterion: 损失函数
        scheduler: 学习率调度器
        cfg_t: 训练配置
        cfg_misc: 杂项配置
        logger: 日志记录器
    """
    best_val_acc = 0.0
    
    def get_para_vec(model):
        para_vec = []
        for param in model.parameters():
            para_vec.append(param.data.view(-1))
        return torch.cat(para_vec)
    
    prev_para = get_para_vec(model)

    for epoch in range(1, cfg_t.EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        scheduler.step()
        current_para = get_para_vec(model)
        para_diff = (current_para - prev_para).abs().mean().item()
        val_loss, val_acc, macro_f1, macro_precision, macro_recall = evaluate(model, val_loader, criterion, device)
        
        mlp_out_weight = model.mlp_out.weight.data
        mlp_out_weight_norm = mlp_out_weight.norm().item()
        mlp_bias_norm = model.mlp_out.bias.data.norm().item()
        
        print(
            f"[Epoch {epoch}/{cfg_t.EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"Macro P: {macro_precision:.4f} | Macro R: {macro_recall:.4f} | Macro F1: {macro_f1:.4f}"
            f" | Para Diff: {para_diff:.6f} | MLP Out Weight Norm: {mlp_out_weight_norm:.6f}"
            f" | MLP Out Bias Norm: {mlp_bias_norm:.6f}"
        )
        
        if logger:
            logger.info(
                f"[Epoch {epoch}/{cfg_t.EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"Macro P: {macro_precision:.4f} | Macro R: {macro_recall:.4f} | Macro F1: {macro_f1:.4f}"
            )
        
        prev_para = current_para

        # 保存最好模型
        if cfg_misc.SAVE_MODEL and val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(
                cfg_misc.MODEL_SAVE_PATH, f"best_model_epoch_{epoch}.pth"
            )
            torch.save(model.state_dict(), save_path)
            print(f"[INFO] Saved best model to {save_path}")

        # 每个 epoch 保存快照
        if cfg_misc.SAVE_MODEL and (epoch % cfg_t.SAVE_INTERVAL == 0):
            save_path = os.path.join(
                cfg_misc.MODEL_SAVE_PATH, f"model_epoch_{epoch}.pth"
            )
            torch.save(model.state_dict(), save_path)
            print(f"[INFO] Saved checkpoint to {save_path}")


def run_mvm_pretrain(
    model,
    train_loader,
    device,
    cfg_t,
    cfg_p,
    cfg_misc
):
    """
    MVM 预训练主循环（旧版本）
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        device: 计算设备
        cfg_t: 训练配置
        cfg_p: 预训练配置
        cfg_misc: 杂项配置
    """
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg_t.LEARNING_RATE,
        weight_decay=1e-4,
    )
    loss_fn = nn.MSELoss()

    mvm_feat_idx = torch.tensor(cfg_p.MVM_FEATURE_IDX, device=device)
    print(f"[INFO] MVM feature shape:", mvm_feat_idx.shape)
    
    for epoch in range(1, cfg_p.MVM_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_masked = 0

        for x_batch, attn_mask, _ in train_loader:
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)

            x_masked, value_mask = make_mvm_batch(
                x_batch,
                attn_mask,
                mask_ratio=cfg_p.MVM_MASK_RATIO,
            )

            pred = model(x_masked, padding_mask=attn_mask)
            pred_sel = pred[:, :, mvm_feat_idx]
            target_sel = x_batch[:, :, mvm_feat_idx]
            mask_sel = value_mask[:, :, mvm_feat_idx]

            if mask_sel.any():
                loss = loss_fn(pred_sel[mask_sel], target_sel[mask_sel])
                num_masked = mask_sel.sum().item()
            else:
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * num_masked
            total_masked += num_masked

        avg_loss = total_loss / max(total_masked, 1)
        print(f"[MVM] Epoch {epoch}/{cfg_p.MVM_EPOCHS} | Avg masked loss: {avg_loss:.6f}")

        save_path = os.path.join(cfg_misc.MODEL_SAVE_PATH, f"mvm_pretrained_model{epoch}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"[INFO] Saved MVM pretrained model to {save_path}")
