"""
Table Transformer 训练模块

提供完整的训练、评估和预训练功能：

训练函数:
    - train_one_epoch: 单 epoch 训练
    - evaluate: 模型评估
    - run_classification_training: 分类训练主循环
    - run_mvm_pretrain: MVM 预训练
    - run_mvm_v4_pretrain: MVM v4 预训练

工具函数:
    - set_seed: 设置随机种子
    - make_mvm_v4_masks: MVM v4 mask 生成
    - make_mvm_batch: MVM batch mask 生成
    - collect_per_feature_recon_loss: 特征维度重建损失统计

构建函数 (从 builder 模块导入):
    - build_model: 构建模型
    - build_dataloaders_npy: 构建 NPY DataLoader
    - build_dataloaders: 构建 CSV DataLoader
    - build_optimizer: 构建优化器
    - build_scheduler: 构建学习率调度器
    - build_criterion: 构建损失函数
    - load_pretrained_weights: 加载预训练权重
    - freeze_encoder: 冻结编码器

使用示例:
    from src.training import train_one_epoch, evaluate, build_model
    from src.training import run_classification_training
    
    model = build_model(num_classes=10, device=device)
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch=1)
    val_loss, val_acc, macro_f1 = evaluate(model, val_loader, criterion, device)
"""

# 从 trainer 模块导出
from .trainer import (
    set_seed,
    train_one_epoch,
    evaluate,
    run_mvm_v4_pretrain,
    run_mvm_pretrain,
    run_classification_training,
    make_mvm_v4_masks,
    make_mvm_batch,
    collect_per_feature_recon_loss,
)

# 从 builder 模块导出
from .builder import (
    build_model,
    build_dataloaders_npy,
    build_dataloaders,
    build_unlabeled_dataloader,
    build_optimizer,
    build_optimizer_for_finetune,
    build_scheduler,
    build_criterion,
    load_pretrained_weights,
    freeze_encoder,
    get_train_class_weight,
)

__all__ = [
    # trainer 模块
    "set_seed",
    "train_one_epoch",
    "evaluate",
    "run_mvm_v4_pretrain",
    "run_mvm_pretrain",
    "run_classification_training",
    "make_mvm_v4_masks",
    "make_mvm_batch",
    "collect_per_feature_recon_loss",
    # builder 模块
    "build_model",
    "build_dataloaders_npy",
    "build_dataloaders",
    "build_unlabeled_dataloader",
    "build_optimizer",
    "build_optimizer_for_finetune",
    "build_scheduler",
    "build_criterion",
    "load_pretrained_weights",
    "freeze_encoder",
    "get_train_class_weight",
]
