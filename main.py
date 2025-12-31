import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import os
from torch.utils.data import DataLoader, random_split
import logging
from datetime import datetime
from torch.optim.lr_scheduler import StepLR
from config import Config
from models.flow_transformer import FlowTransformer2DPerFeature 
from utils.dataset import ISCXVPN_FlowMatrixDataset, flow_collate_fn
from utils.feature_extract import process_all_pcap_files
from utils.dataset import NpyFlowDataset, Unlabeled_NpyFlowDataset
from tqdm import tqdm

import torch


def collect_per_feature_recon_loss(model, dataloader, device, num_features):
    """
    统计每个特征维度在 MVM v4 下的平均重建 MSE。
    假设 dataloader 返回: (x_batch, attn_mask, label)
      - x_batch: [B, T, F]  已经做过归一化
      - attn_mask: [B, T]   True=valid, False=pad
    预训练的 mask 由 make_mvm_v4_masks 动态生成。
    """
    cfg_p = Config.pretrain
    # 做 MVM 的特征（全局 feature index），和你预训练时保持一致
    mvm_feat_idx = torch.tensor(cfg_p.MVM_FEATURE_IDX, device=device)  # [K]

    model.eval()
    feature_loss_sum = torch.zeros(num_features, device=device)
    feature_count = torch.zeros(num_features, device=device)

    with torch.no_grad():
        for x_batch, attn_mask, _ in dataloader:
            # x_batch: [B, T, F]
            # attn_mask: [B, T]
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)

            # 和预训练完全一致地生成 mask
            x_masked, token_value_mask, feat_value_mask = make_mvm_v4_masks(
                x_batch,
                attn_mask,
                token_mask_ratio=cfg_p.MVM_MASK_RATIO,
                feat_mask_ratio=cfg_p.MVM_MASK_RATIO,
                mvm_feat_idx=mvm_feat_idx,
            )

            # 前向：task=='mvm' 时，model 返回 [B, T, F]
            pred = model(x_masked, padding_mask=attn_mask)  # [B, T, F]

            # 平方误差
            diff = (pred - x_batch) ** 2     # [B, T, F]
            # 总的“需要重建”的 mask：时间+特征 两路都算
            mask = token_value_mask | feat_value_mask   # [B, T, F]，bool/0-1 都行

            # 对每个 feature f 累加 loss & count
            # 非 MVM_FEATURE_IDX 的那些特征，mask 全是 0，自然 loss/count 都是 0
            loss_per_f = (diff * mask).sum(dim=(0, 1))        # [F]
            count_per_f = mask.sum(dim=(0, 1)) + 1e-8         # [F]

            feature_loss_sum += loss_per_f
            feature_count += count_per_f

    mean_feature_loss = (feature_loss_sum / feature_count).detach().cpu().numpy()
    return mean_feature_loss
def make_mvm_v4_masks(
    x: torch.Tensor,
    padding_mask: torch.Tensor,
    token_mask_ratio: float = 0.3,
    feat_mask_ratio: float = 0.3,
    mvm_feat_idx: torch.Tensor | None = None,
):
    """
    x: [B,T,F]
    padding_mask: [B,T]  True=valid, False=pad
    返回:
        x_masked: [B,T,F]
        token_value_mask: [B,T,F]   # 时间任务：哪些位置要预测
        feat_value_mask:  [B,T,F]   # 特征任务：哪些位置要预测
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    cfg_misc = Config.miscellaneous
    B, T, F = x.shape
    device = x.device

    # -------- 1) 时间 token mask：随机选若干时间步，整行 mask ----------
    rand_t = torch.rand(B, T, device=device)                 # [B,T]
    token_mask_t = (rand_t < token_mask_ratio) & padding_mask  # 只在有效时间步上mask

    token_value_mask = token_mask_t.unsqueeze(-1).expand(B, T, F)  # [B,T,F]

    # -------- 2) 特征列 mask：在 MVM_FEATURES 中随机选列 ----------
    if mvm_feat_idx is None:
        # 默认全部特征都可以被 mask（不推荐），你这里传 mvm_feat_idx
        feat_candidates = torch.arange(F, device=device)
    else:
        feat_candidates = mvm_feat_idx.to(device)   # [K]

    Fm = feat_candidates.numel()
    if Fm == 0:
        # 没有可参与 MVM 的列
        feat_value_mask = torch.zeros_like(token_value_mask, dtype=torch.bool)
    else:
        # 对 MVM_FEATURES 内每个列做一次 Bernoulli 采样
        rand_f = torch.rand(Fm, device=device)             # [K]
        feat_mask_f = (rand_f < feat_mask_ratio)           # [K]
        # 构造完整 F 维 mask
        feat_mask_full = torch.zeros(F, dtype=torch.bool, device=device)
        feat_mask_full[feat_candidates] = feat_mask_f      # 只有 MVM_FEATURES 中的列会被 mask

        # 展开到 [B,T,F]，只在非 pad 位置生效
        feat_value_mask = feat_mask_full.view(1, 1, F).expand(B, T, F)
        feat_value_mask = feat_value_mask & padding_mask.unsqueeze(-1)  # 去掉 padding

    # -------- 3) 合并两种 mask 用于构造输入 --------
    union_mask = token_value_mask | feat_value_mask

    x_masked = x.clone()
    x_masked[union_mask] = 0.0   # 这里可以换成 learnable [MASK] embedding 等

    return x_masked, token_value_mask, feat_value_mask

def run_mvm_v4_pretrain(model, train_loader, device):
    cfg_d = Config.dataset
    cfg_misc = Config.miscellaneous
    cfg_t = Config.training
    cfg_p = Config.pretrain    # 你自己在 config 里定义这些字段
    # 一些超参（如果 config 里没有，就用这些默认值）
    mvm_epochs = getattr(cfg_p, "MVM_EPOCHS", 50)
    token_mask_ratio = getattr(cfg_p, "TOKEN_MASK_RATIO", 0.3)
    feat_mask_ratio = getattr(cfg_p, "FEAT_MASK_RATIO", 0.3)
    lambda_time = getattr(cfg_p, "LAMBDA_TIME", 1.0)
    lambda_feat = getattr(cfg_p, "LAMBDA_FEAT", 1.0)

    # 只优化 requires_grad 的参数（方便你冻结 encoder 等）
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg_t.LEARNING_RATE,
        weight_decay=1e-4,
    )
    loss_fn = nn.MSELoss()

    # MVM 特征列索引
    mvm_feat_idx = torch.tensor(Config.pretrain.MVM_FEATURE_IDX, device=device)  # [K]
    watch_feat_idx_global = getattr(cfg_p, "WATCH_FEATURE_IDX", [])
    watch_feat_idx_global = torch.tensor(watch_feat_idx_global, device=device)  # [W]
    if len(watch_feat_idx_global) > 0:
        # 每个 watch_feat 在 mvm_feat_idx 中的位置
        watch_local_mask = (mvm_feat_idx.unsqueeze(0) == watch_feat_idx_global.unsqueeze(1))  # [W,K]
        watch_local_pos = watch_local_mask.long().argmax(dim=1)  # [W]，如果保证一定在里面
        # 只保留真的存在于 MVM_FEATURE_IDX 里的那些
        valid = watch_local_mask.any(dim=1)
        watch_local_pos = watch_local_pos[valid]          # [W']
        watch_feat_idx_global = watch_feat_idx_global[valid]  # 对应的全局 index
    else:
        watch_local_pos = torch.tensor([], dtype=torch.long, device=device)
    for epoch in range(1, mvm_epochs + 1):
        model.train()
        total_loss = 0.0
        total_time_loss = 0.0
        total_feat_loss = 0.0
        total_time_count = 0
        total_feat_count = 0

        with tqdm(train_loader, desc=f"Epoch {epoch}/{mvm_epochs}", unit="batch") as pbar:
            for x_batch, attn_mask, _ in pbar:
                x_batch = x_batch.to(device)         # [B,T,F]
                attn_mask = attn_mask.to(device)     # [B,T] True=valid

                # 生成 v4 的双重 mask
                x_masked, token_value_mask, feat_value_mask = make_mvm_v4_masks(
                    x_batch,
                    attn_mask,
                    token_mask_ratio=token_mask_ratio,
                    feat_mask_ratio=feat_mask_ratio,
                    mvm_feat_idx=mvm_feat_idx,
                )

                # 前向：task='mvm' 时 model 返回 [B,T,F]
                pred = model(x_masked, padding_mask=attn_mask)  # [B,T,F]

                # 选出 MVM 特征列
                pred_mvm   = pred[:, :, mvm_feat_idx]      # [B,T,K]
                target_mvm = x_batch[:, :, mvm_feat_idx]   # [B,T,K]

                token_mask_mvm = token_value_mask[:, :, mvm_feat_idx]  # [B,T,K]
                feat_mask_mvm  = feat_value_mask[:, :, mvm_feat_idx]   # [B,T,K]

                loss_time = torch.tensor(0.0, device=device)
                loss_feat = torch.tensor(0.0, device=device)
                used_time = False
                used_feat = False

                # 时间自监督 loss
                if token_mask_mvm.any():
                    loss_time = loss_fn(
                        pred_mvm[token_mask_mvm],
                        target_mvm[token_mask_mvm],
                    )
                    total_time_loss += loss_time.item() * token_mask_mvm.sum().item()
                    total_time_count += token_mask_mvm.sum().item()
                    used_time = True

                # 特征自监督 loss
                if feat_mask_mvm.any():
                    loss_feat = loss_fn(
                        pred_mvm[feat_mask_mvm],
                        target_mvm[feat_mask_mvm],
                    )
                    total_feat_loss += loss_feat.item() * feat_mask_mvm.sum().item()
                    total_feat_count += feat_mask_mvm.sum().item()
                    used_feat = True

                if not (used_time or used_feat):
                    # 理论上不会发生，防御性处理
                    continue

                loss = lambda_time * loss_time + lambda_feat * loss_feat
                total_loss += loss.item()

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                if watch_local_pos.numel() > 0:
                    with torch.no_grad():
                        # 总的 mask = 时间 + 特征 两类都算需要预测
                        total_mask_mvm = token_mask_mvm | feat_mask_mvm   # [B,T,K]
                        sq_err = (pred_mvm - target_mvm) ** 2             # [B,T,K]

                        per_watch_loss = []
                        for j, k_local in enumerate(watch_local_pos):
                            mask_k = total_mask_mvm[:, :, k_local]        # [B,T]
                            if mask_k.any():
                                err_k = sq_err[:, :, k_local]
                                loss_k = (err_k[mask_k]).mean()
                                per_watch_loss.append(loss_k.item())
                            else:
                                per_watch_loss.append(float('nan'))

                        # 打到 tqdm 的后缀里，不要每次 print 一大堆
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
                # 更新进度条的描述信息
                pbar.set_postfix(
                    {'Train Loss': total_loss / (pbar.n + 1), 
                    'Time Loss': total_time_loss / (total_time_count + 1e-6),
                    'Feat Loss': total_feat_loss / (total_feat_count + 1e-6)}
                )

        # 统计一下 epoch 内平均 loss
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

    # 预训练完保存模型参数
        save_path = os.path.join(cfg_misc.MODEL_SAVE_PATH, f"mvm_v4_abat_pretrained_model_{epoch}.pth")
        torch.save(model.state_dict(), save_path)
    print(f"[INFO] Saved MVM v4 pretrained model to {save_path}")

def make_mvm_batch(x, padding_mask, mask_ratio: float = 0.15):
    """
    x: [B,T,F]
    padding_mask: [B,T]  True=valid, False=pad

    返回:
      x_masked:  [B,T,F]
      value_mask:[B,T,F]  True=需要预测的位置 (整行 mask)
    """
    B, T, F = x.shape

    # 在时间维上随机抽要 mask 的 token
    rand_t = torch.rand(B, T, device=x.device)          # [B,T]
    token_mask = (rand_t < mask_ratio) & padding_mask   # [B,T] True=这个时间步要被 mask

    # 扩展到 feature 维度：某个时间步被选中 → 这一行所有特征都视为“需要预测”
    value_mask = token_mask.unsqueeze(-1).expand(B, T, F)  # [B,T,F]

    # 构造 masked 输入
    x_masked = x.clone()
    x_masked[value_mask] = 0.0   # 你也可以换成 special value / 噪声

    return x_masked, value_mask

    
def set_seed(seed: int):
    """设置随机种子以确保结果可复现"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

train_class_weight = None
def build_dataloaders_npy():
    """
    构建基于 NPY 文件的训练 / 验证 / 测试 DataLoader
    按 8:1:1 划分：
        80% -> train
        10% -> val
        10% -> test
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    global train_class_weight

    dataset = NpyFlowDataset(
        x_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_X.npy"),
        y_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_y.npy"),
    )
    num_classes = len(cfg_d.APP_LABEL_MAP)

    # 打印完整数据集的类别分布
    label_count = {}
    for _, label in dataset:
        label = label.item()
        # if int(label) > 15:
        #     print(f"[WARNING] Found label {label} greater than 15")
        if label not in label_count:
            label_count[label] = 0
        label_count[label] += 1
    print(f"[INFO] Full dataset class distribution: {label_count}")

    # ===== 8:1:1 划分 train / val / test =====
    n_total = len(dataset)
    train_size = int(n_total * 0.8)
    val_size = int(n_total * 0.1)
    test_size = n_total - train_size - val_size  # 防止四舍五入误差

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(cfg_t.SEED)
    )

    # ===== DataLoader 构建 =====
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )

    # ===== 根据 train 计算类别权重 =====
    train_class_weight = None
    train_class_count = {}
    for _, label in train_dataset:
        label = label.item()
        if label not in train_class_count:
            train_class_count[label] = 0
        train_class_count[label] += 1

    print(f"[INFO] Train class distribution: {train_class_count}")

    train_class_weight = torch.tensor(
        [1.0 / train_class_count[i] for i in range(num_classes)],
        dtype=torch.float32
    )
    # 归一化到“平均为 1”
    train_class_weight = train_class_weight / train_class_weight.sum() * num_classes
    print(f"[INFO] Train class weights: {train_class_weight.tolist()}")

    print(
        f"[INFO] Split sizes -> "
        f"Train: {len(train_dataset)}, "
        f"Val: {len(val_dataset)}, "
        f"Test: {len(test_dataset)}"
    )

    return train_loader, val_loader, test_loader, num_classes


def build_dataloaders():
    """
    构建训练 / 验证 DataLoader
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    global train_class_weight
    dataset = ISCXVPN_FlowMatrixDataset(
        root_dir=cfg_d.MATRIX_DIR,
        x=cfg_d.X,
        y=cfg_d.Y,
        z=cfg_d.Z,
        feature_cols=cfg_d.FEATURE_COLUMNS,
        app_type_by_dir=cfg_d.APP_TYPE_BY_DIR,
        app_label_map=cfg_d.APP_LABEL_MAP,
        cache_in_memory=False,
    )

    num_classes = len(cfg_d.APP_LABEL_MAP)
    label_count = {}
    for _, label in dataset:
        label = label.item()
        if label not in label_count:
            label_count[label] = 0
        label_count[label] += 1
    print(f"[INFO] Full dataset class distribution: {label_count}")

    # 简单按 8:2 划分 train / val
    val_ratio = 0.2
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    def label_count_based_split(dataset, train_size, val_size):
        from collections import defaultdict
        label_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            label_to_indices[label.item()].append(idx)
        
        train_indices = []
        val_indices = []
        
        for label, indices in label_to_indices.items():
            n_total = len(indices)
            n_val = int(n_total * val_ratio)
            n_train = n_total - n_val
            
            train_indices.extend(indices[:n_train])
            val_indices.extend(indices[n_train:n_train + n_val])
        
        return train_indices, val_indices
    train_indices, val_indices = label_count_based_split(dataset, train_size, val_size)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    # train_dataset, val_dataset = random_split(
    #     dataset,
    #     [train_size, val_size],
    #     generator=torch.Generator().manual_seed(cfg_t.SEED)
    # )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg_t.NUM_WORKERS,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )
    train_class_weight = None
    train_class_count = {}
    for _, label in train_dataset:
        label = label.item()
        if label not in train_class_count:
            train_class_count[label] = 0
        train_class_count[label] += 1
    print(f"[INFO] Train class distribution: {train_class_count}")
    train_class_weight = torch.tensor(
        [1.0 / train_class_count[i] for i in range(num_classes)],
        dtype=torch.float32
    )
    train_class_weight = train_class_weight / train_class_weight.sum() * num_classes
    
    print(f"[INFO] Train class weights: {train_class_weight.tolist()}")
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg_t.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=flow_collate_fn,
        pin_memory=True,
    )
    print(f"[INFO] Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    return train_loader, val_loader, num_classes

def build_model(num_classes: int, device: torch.device):
    """
    构建 FlowTransformer2DPerFeature 模型和优化器
    """
    cfg_d = Config.dataset
    cfg_m = Config.model
    cfg_t = Config.training
    model = FlowTransformer2DPerFeature(
        num_features=len(cfg_d.FEATURE_COLUMNS),
        d_model=cfg_m.D_MODEL,
        nhead=cfg_m.N_HEAD,
        num_layers=cfg_m.N_LAYERS,
        num_classes=num_classes,
        task=cfg_t.TASK,
    )
    model.to(device)
    return model

def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    with tqdm(train_loader, desc=f"Epoch {epoch}", unit="batch") as pbar:
        for batch_idx, (x_batch, attn_mask, labels) in enumerate(pbar):
            lr = optimizer.param_groups[0]['lr']
            x_batch = x_batch.to(device)          # [B, T, F]
            attn_mask = attn_mask.to(device)      # [B, T]
            labels = labels.long().to(device)     # [B]

            optimizer.zero_grad()

            # Forward pass using FlowTransformer2DPerFeature
            logits, _ = model(x_batch, padding_mask=attn_mask)  # [B, num_classes]
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x_batch.size(0)

            # Calculate training accuracy
            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

            # 更新进度条的描述信息
            pbar.set_postfix(
                {'Train Loss': running_loss / (pbar.n + 1),
                 'Train Acc': running_correct / running_total,
                 'LR': lr}
            )

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc

def evaluate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    marco_f1 = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_batch, attn_mask, labels in test_loader:
            x_batch = x_batch.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)

            logits, _ = model(x_batch, padding_mask=attn_mask)
            # print(logits)
            loss = criterion(logits, labels)

            running_loss += loss.item() * x_batch.size(0)

            preds = torch.argmax(logits, dim=1)
            # print(f"Preds: {preds}, Labels: {labels}")
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    from sklearn.metrics import f1_score
    marco_f1 = f1_score(all_labels, all_preds, average='macro')
    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc, marco_f1


def main():
    cfg_d = Config.dataset
    cfg_t = Config.training
    cfg_misc = Config.miscellaneous
    cfg_m = Config.model
    os.makedirs(cfg_misc.MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(cfg_t.LOG_DIR, exist_ok=True)

    set_seed(cfg_t.SEED)

    device = torch.device(
        "cuda" if cfg_t.USE_CUDA and torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")

    # 1. DataLoader
    if cfg_t.TASK == 'cls':
        train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    else:
        dataset = Unlabeled_NpyFlowDataset(
            x_path=os.path.join(cfg_d.ROOT_DIR, "npy/X_mvm.npy"),
        )
        num_classes = None  # MVM 不需要类别数
        train_loader = DataLoader(
            dataset,
            batch_size=cfg_t.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg_t.NUM_WORKERS,
            collate_fn=flow_collate_fn,
            pin_memory=True,
        )
        
    print(f"[INFO] Num classes: {num_classes}")

    # 2. Model
    model = build_model(num_classes, device)

    # 3. Loss & Optimizer
    if cfg_t.TASK == 'cls':
        # 加载checkpoint
        checkpoint = torch.load('/root/table_transformer/saved_models/mvm_v4_abat_pretrained_model_1.pth', map_location=device)
        
        # 过滤掉mlp_开头的参数
        filtered_state_dict = {
            k: v for k, v in checkpoint.items() 
            if not k.startswith("mlp_")
        }
        
        # 打印被过滤掉的参数
        skipped_keys = [k for k in checkpoint.keys() if k.startswith("mlp_")]
        if skipped_keys:
            print("[INFO] Skipped MLP parameters:", skipped_keys)
        
        # 加载过滤后的参数
        missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)
        print("[INFO] Loaded pretrained weights with:")
        print("  Missing keys   :", missing)
        print("  Unexpected keys:", unexpected)
        
        criterion = nn.CrossEntropyLoss()
        # criterion = nn.CrossEntropyLoss(weight=train_class_weight.to(device))
        
        # 冻结encoder,只训练MLP
        for name, param in model.named_parameters():
            if name.startswith("mlp_"):
                param.requires_grad = True
            else:
                param.requires_grad = False
        head_param = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(head_param, lr=cfg_t.LEARNING_RATE, weight_decay=1e-4)
        scheduler = StepLR(optimizer, step_size=50, gamma=0.8)


    time = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = os.path.join(cfg_t.LOG_DIR, f"training_log_{time}.txt")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    print(f"[INFO] Logging to {log_file}")
    logging.info(f"Miscellaneous configuration: {cfg_misc.__dict__}")
    logging.info(f"Training configuration: {cfg_t.__dict__}")
    logging.info(f"Model configuration: {cfg_m.__dict__}")
    logging.info(f"Dataset configuration: {cfg_d.__dict__}")

    # 4. Train loop
    best_val_acc = 0.0
    def get_para_vec(model):
        para_vec = []
        for param in model.parameters():
            para_vec.append(param.data.view(-1))
        return torch.cat(para_vec)
    if cfg_t.TASK == 'cls':
        prev_para = get_para_vec(model)

        for epoch in range(1, cfg_t.EPOCHS + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device, epoch
            )
            current_para = get_para_vec(model)
            para_diff = (current_para - prev_para).abs().mean().item()
            val_loss, val_acc, marco_f1 = evaluate(model, test_loader, criterion, device)
            mlp_out_weight = model.mlp_out.weight.data
            mlp_out_weight_norm = mlp_out_weight.norm().item()
            mlp_bias_norm = model.mlp_out.bias.data.norm().item()
            print(
                f"[Epoch {epoch}/{cfg_t.EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Macro F1: {marco_f1:.4f}"
                f" | Para Diff: {para_diff:.6f} | MLP Out Weight Norm: {mlp_out_weight_norm:.6f}"
                f" | MLP Out Bias Norm: {mlp_bias_norm:.6f}"
            )
            logging.info(
                f"[Epoch {epoch}/{cfg_t.EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Macro F1: {marco_f1:.4f}"
                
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

            # 每个 epoch 也可以存一个快照
            if cfg_misc.SAVE_MODEL and (epoch % cfg_t.SAVE_INTERVAL == 0):
                save_path = os.path.join(
                    cfg_misc.MODEL_SAVE_PATH, f"model_epoch_{epoch}.pth"
                )
                torch.save(model.state_dict(), save_path)
                print(f"[INFO] Saved checkpoint to {save_path}")
    elif cfg_t.TASK == 'mvm':
        cfg_t = Config.training
        cfg_p = Config.pretrain  # 确保你有 cfg_p.MVM_EPOCHS, cfg_p.MVM_MASK_RATIO

        # 只优化 requires_grad 的参数（如果你以后想冻结部分 encoder）
        optimizer = optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg_t.LEARNING_RATE,
            weight_decay=1e-4,
        )
        loss_fn = nn.MSELoss()

        # 把 MVM 特征列索引转成 tensor
        mvm_feat_idx = torch.tensor(cfg_p.MVM_FEATURE_IDX, device=device)  # [K]
        print(f"[INFO] MVM feature shape:" , mvm_feat_idx.shape)
        for epoch in range(1, cfg_p.MVM_EPOCHS + 1):
            model.train()
            total_loss = 0.0
            total_masked = 0

            for x_batch, attn_mask, _ in train_loader:
                x_batch = x_batch.to(device)     # [B,T,F]  已经是归一化后的 X_mvm
                attn_mask = attn_mask.to(device) # [B,T]    True=valid, False=pad

                # 构造 mask
                x_masked, value_mask = make_mvm_batch(
                    x_batch,
                    attn_mask,
                    mask_ratio=cfg_p.MVM_MASK_RATIO,
                )  # value_mask: [B,T,F]

                # 前向：task='mvm' 时 model 返回 [B,T,F]
                pred = model(x_masked, padding_mask=attn_mask)  # [B,T,F]
                print()
                # 只在我们关心的几个特征列上做 MSE
                pred_sel   = pred[:, :, mvm_feat_idx]       # [B,T,K]
                target_sel = x_batch[:, :, mvm_feat_idx]    # [B,T,K]
                mask_sel   = value_mask[:, :, mvm_feat_idx] # [B,T,K]

                if mask_sel.any():
                    loss = loss_fn(pred_sel[mask_sel], target_sel[mask_sel])
                    num_masked = mask_sel.sum().item()
                else:
                    # 理论上几乎不会发生，防御性写法
                    continue

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                total_loss += loss.item() * num_masked
                total_masked += num_masked

            avg_loss = total_loss / max(total_masked, 1)
            print(f"[MVM] Epoch {epoch}/{cfg_p.MVM_EPOCHS} | Avg masked loss: {avg_loss:.6f}")

        # 预训练结束，保存 encoder
            save_path = os.path.join(cfg_misc.MODEL_SAVE_PATH, f"mvm_pretrained_model{epoch}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"[INFO] Saved MVM pretrained model to {save_path}")
    elif cfg_t.TASK == 'mvm_v4':
        run_mvm_v4_pretrain(model, train_loader, device)
    elif cfg_t.TASK == 'loss_eval':
        model.load_state_dict(torch.load("/root/table_transformer/saved_models/mvm_v4_abat_pretrained_model_1.pth", map_location=device))
        mean_feature_loss = collect_per_feature_recon_loss(
            model,
            train_loader,
            device,
            num_features=len(cfg_d.FEATURE_COLUMNS),
        )
        print("[INFO] Per-feature reconstruction loss:")
        for i, col in enumerate(cfg_d.FEATURE_COLUMNS):
            logging.info(f"Feature {col} (idx {i}): MSE Loss = {mean_feature_loss[i]:.6f}")
if __name__ == "__main__":
    main()