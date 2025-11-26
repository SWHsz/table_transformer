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
from utils.dataset import NpyFlowDataset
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
    构建基于 NPY 文件的训练 / 验证 DataLoader
    """
    cfg_d = Config.dataset
    cfg_t = Config.training
    global train_class_weight
    dataset = NpyFlowDataset(
        x_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_X.npy"),
        y_path=os.path.join(cfg_d.ROOT_DIR, "npy/flows_y.npy"),
    )

    num_classes = len(cfg_d.ISCX_VPN_APP_LABEL_MAP)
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
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg_t.SEED)
    )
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
        app_type_by_dir=cfg_d.ISCX_VPN_APP_TYPE_BY_DIR,
        app_label_map=cfg_d.ISCX_VPN_APP_LABEL_MAP,
        cache_in_memory=False,
    )

    num_classes = len(cfg_d.ISCX_VPN_APP_LABEL_MAP)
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

    model = FlowTransformer2DPerFeature(
        num_features=len(cfg_d.FEATURE_COLUMNS),
        d_model=cfg_m.D_MODEL,
        nhead=cfg_m.N_HEAD,
        num_layers=cfg_m.N_LAYERS,
        num_classes=num_classes,
    )
    model.to(device)
    return model

def train_one_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    for batch_idx, (x_batch, attn_mask, labels) in enumerate(train_loader):
        lr=optimizer.param_groups[0]['lr']
        x_batch = x_batch.to(device)          # [B, T, F]
        attn_mask = attn_mask.to(device)      # [B, T]
        labels = labels.long().to(device)            # [B]
        
        optimizer.zero_grad()

        # Forward pass using FlowTransformer2DPerFeature
        logits, _ = model(x_batch, padding_mask=attn_mask)  # [B, num_classes]
        # print(labels)
        loss = criterion(logits, labels)
        # print(f"Batch Loss: {loss.item():.4f}")
        loss.backward()
        # if batch_idx == 0:
        #     with torch.no_grad():
        #         # g_embed = model.embedding.feature_linears[0].weight.grad
        #         # g_transformer = model.layers[0].attn_time.out_proj.weight.grad
        #         # g_hidden = model.mlp_hidden.weight.grad
                
        #         # g_out = model.mlp_out.weight.grad
        #         # print("[DEBUG] Embedding grad norm:", g_embed.norm().item() if g_embed is not None else None)
        #         # print("[DEBUG] Transformer grad norm:", g_transformer.norm().item() if g_transformer is not None else None)
        #         # print("[DEBUG] mlp_hidden grad norm:", g_hidden.norm().item() if g_hidden is not None else None)
        #         # print("[DEBUG] mlp_out grad norm:", g_out.norm().item() if g_out is not None else None)
        #         print(f"[DEBUG] logits: {logits}, labels: {labels}")
        optimizer.step()

        running_loss += loss.item() * x_batch.size(0)

        # Calculate training accuracy
        preds = torch.argmax(logits, dim=1)
        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)

    epoch_loss = running_loss / running_total
    epoch_acc = running_correct / running_total
    return epoch_loss, epoch_acc

def evaluate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    marco_f1 = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_batch, attn_mask, labels in val_loader:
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

    os.makedirs(cfg_misc.MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(cfg_t.LOG_DIR, exist_ok=True)

    set_seed(cfg_t.SEED)

    device = torch.device(
        "cuda" if cfg_t.USE_CUDA and torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Using device: {device}")

    # 1. DataLoader
    train_loader, val_loader, num_classes = build_dataloaders_npy()
    print(f"[INFO] Num classes: {num_classes}")

    # 2. Model
    model = build_model(num_classes, device)

    # 3. Loss & Optimizer
    criterion = nn.CrossEntropyLoss(weight=train_class_weight.to(device))
    optimizer = optim.Adam(model.parameters(), lr=cfg_t.LEARNING_RATE, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.8)


    time = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_file = os.path.join(cfg_t.LOG_DIR, f"training_log_{time}.txt")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    print(f"[INFO] Logging to {log_file}")
    cfg_misc = Config.miscellaneous
    cfg_m = Config.model
    cfg_d = Config.dataset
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
    prev_para = get_para_vec(model)
    for epoch in range(1, cfg_t.EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        current_para = get_para_vec(model)
        para_diff = (current_para - prev_para).abs().mean().item()
        val_loss, val_acc, marco_f1 = evaluate(model, val_loader, criterion, device)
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


if __name__ == "__main__":
    main()