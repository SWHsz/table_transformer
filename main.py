"""
Table Transformer 主入口脚本

使用方法:
    python main.py --task train          # 分类训练
    python main.py --task pretrain       # MVM 预训练
    python main.py --task pretrain_v4    # MVM v4 预训练
    python main.py --task evaluate       # 模型评估
    python main.py --task extract_emb    # 提取嵌入
    python main.py --task analysis       # 特征重要性分析
    python main.py --task attention_vis  # Attention 可视化
    python main.py --task manifold       # 流形分析
    python main.py --task loss_eval      # 损失评估
"""

import argparse
import os
import logging
from datetime import datetime

import torch
import torch.nn as nn
import numpy as np

from src.config import Config, initialize_config
from src.models import FlowTransformer2DPerFeature, FeatureImportanceAnalyzer
from src.training import (
    set_seed,
    train_one_epoch,
    evaluate,
    run_mvm_v4_pretrain,
    run_mvm_pretrain,
    run_classification_training,
    collect_per_feature_recon_loss,
)
from src.training.builder import (
    build_model,
    build_dataloaders_npy,
    build_unlabeled_dataloader,
    build_optimizer,
    build_optimizer_for_finetune,
    build_scheduler,
    build_criterion,
    load_pretrained_weights,
    freeze_encoder,
)
from src.inference import extract_and_save_embeddings


def setup_logging(cfg_t):
    """设置日志记录"""
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(cfg_t.LOG_DIR, f"training_log_{time_str}.txt")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    print(f"[INFO] Logging to {log_file}")
    return logging.getLogger(__name__)


def task_train(args, device, cfg_d, cfg_t, cfg_m, cfg_misc):
    """分类训练任务"""
    # 构建数据加载器
    train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    print(f"[INFO] Num classes: {num_classes}")
    
    # 构建模型（分类任务使用 task='cls'）
    model = build_model(num_classes, device, task='cls')
    
    # 加载预训练权重
    if args.pretrained_path:
        load_pretrained_weights(model, args.pretrained_path, device, filter_mlp=True)
    
    # 冻结 encoder，只训练 MLP
    freeze_encoder(model)
    
    # 构建优化器和调度器
    optimizer = build_optimizer_for_finetune(model)
    scheduler = build_scheduler(optimizer, step_size=50, gamma=0.8)
    criterion = build_criterion(device, use_weight=False)
    
    # 设置日志
    logger = setup_logging(cfg_t)
    logger.info(f"Miscellaneous configuration: {cfg_misc.__dict__}")
    logger.info(f"Training configuration: {cfg_t.__dict__}")
    logger.info(f"Model configuration: {cfg_m.__dict__}")
    logger.info(f"Dataset configuration: {cfg_d.__dict__}")
    
    # 运行训练
    run_classification_training(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        device=device,
        optimizer=optimizer,
        criterion=criterion,
        scheduler=scheduler,
        cfg_t=cfg_t,
        cfg_misc=cfg_misc,
        logger=logger
    )


def task_pretrain(args, device, cfg_d, cfg_t, cfg_p, cfg_misc):
    """MVM 预训练任务"""
    # 构建无标签数据加载器
    train_loader, num_classes = build_unlabeled_dataloader()
    
    # 构建模型（无分类头）
    model = build_model(num_classes=None, device=device)
    
    # 运行预训练
    run_mvm_pretrain(
        model=model,
        train_loader=train_loader,
        device=device,
        cfg_t=cfg_t,
        cfg_p=cfg_p,
        cfg_misc=cfg_misc
    )


def task_pretrain_v4(args, device, cfg_d, cfg_t, cfg_p, cfg_misc):
    """MVM v4 预训练任务"""
    # 构建无标签数据加载器
    train_loader, num_classes = build_unlabeled_dataloader()
    
    # 构建模型（无分类头）
    model = build_model(num_classes=None, device=device)
    
    # 运行 v4 预训练
    run_mvm_v4_pretrain(model, train_loader, device)


def task_evaluate(args, device, cfg_d, cfg_t):
    """模型评估任务"""
    # 构建数据加载器
    train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    
    # 构建模型
    model = build_model(num_classes, device)
    
    # 加载模型权重
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"[INFO] Loaded model from {args.model_path}")
    
    # 评估
    criterion = build_criterion(device, use_weight=False)
    val_loss, val_acc, macro_f1 = evaluate(model, test_loader, criterion, device)
    print(f"[INFO] Test Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Macro F1: {macro_f1:.4f}")


def task_extract_embeddings(args, device, cfg_d, cfg_t):
    """提取嵌入任务"""
    # 构建数据加载器
    train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    
    # 构建模型
    model = build_model(num_classes=None, device=device)
    
    # 加载预训练权重
    if args.model_path:
        checkpoint = torch.load(args.model_path, map_location=device)
        filtered_state_dict = {
            k: v for k, v in checkpoint.items() 
            if not k.startswith("mlp_")
        }
        model.load_state_dict(filtered_state_dict, strict=False)
        print(f"[INFO] Loaded model from {args.model_path}")
    
    # 提取嵌入
    extract_and_save_embeddings(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        save_path=cfg_t.EMBEDDING_SAVE_PATH,
        dataset_name=cfg_d.dataset_name,
        sample_ratio=args.sample_ratio
    )


def task_analysis(args, device, cfg_d, cfg_t):
    """特征重要性分析任务"""
    # 构建数据加载器
    train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    
    # 构建模型和分析器
    model = build_model(num_classes, device)
    
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"[INFO] Loaded model from {args.model_path}")
    
    model.eval()
    analyzer = FeatureImportanceAnalyzer(model, device=device)
    
    # 运行分析
    results_gradient = []
    results_grad_x_input = []
    results_integrated_grad = []
    results_permutation = []
    results_ablation = []
    
    num_batches = args.num_batches
    
    for i, (x, padding_mask, labels) in enumerate(test_loader):
        if i >= num_batches:
            break
        x = x.to(device)
        padding_mask = padding_mask.to(device)
        
        print(f"Processing batch {i+1}...")
        
        # 方法1: Gradient
        imp = analyzer.gradient_importance(x, padding_mask, method='gradient')
        results_gradient.append(imp.mean(dim=0).cpu())
        
        # 方法2: Gradient × Input
        imp = analyzer.gradient_importance(x, padding_mask, method='gradient_x_input')
        results_grad_x_input.append(imp.mean(dim=0).cpu())
        
        # 方法3: Integrated Gradients
        imp = analyzer.integrated_gradients(x, padding_mask, steps=30)
        results_integrated_grad.append(imp.mean(dim=0).cpu())
        
        # 方法4: Permutation
        imp = analyzer.permutation_importance(x, padding_mask, n_repeats=5)
        results_permutation.append(imp.cpu())
        
        # 方法5: Ablation
        imp = analyzer.feature_ablation(x, padding_mask)
        results_ablation.append(imp.cpu())
    
    # 汇总平均
    avg_gradient = torch.stack(results_gradient).mean(dim=0).numpy()
    avg_grad_x_input = torch.stack(results_grad_x_input).mean(dim=0).numpy()
    avg_integrated_grad = torch.stack(results_integrated_grad).mean(dim=0).numpy()
    avg_permutation = torch.stack(results_permutation).mean(dim=0).numpy()
    avg_ablation = torch.stack(results_ablation).mean(dim=0).numpy()
    
    overall_avg = (avg_gradient + avg_grad_x_input + avg_integrated_grad + 
                   avg_permutation + avg_ablation) / 5
    
    # 创建 DataFrame 并保存 CSV
    import pandas as pd
    num_features = len(overall_avg)
    feature_names = cfg_d.FEATURE_COLUMNS[:num_features]
    
    df = pd.DataFrame({
        'feature_name': feature_names,
        'gradient': avg_gradient,
        'gradient_x_input': avg_grad_x_input,
        'integrated_gradients': avg_integrated_grad,
        'permutation': avg_permutation,
        'ablation': avg_ablation,
        'overall_avg': overall_avg,
    })
    
    df = df.sort_values('overall_avg', ascending=False).reset_index(drop=True)
    df.insert(0, 'rank', range(1, len(df) + 1))
    
    df.to_csv('feature_importance.csv', index=False)
    print("\nResults saved to: feature_importance.csv")
    print("\n" + "=" * 70)
    print(f"Feature Importance Ranking (averaged over {num_batches} batches)")
    print("=" * 70)
    print(df.to_string(index=False))


def task_loss_eval(args, device, cfg_d, cfg_t, cfg_p):
    """损失评估任务"""
    # 构建数据加载器
    train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    
    # 构建模型
    model = build_model(num_classes=None, device=device)
    
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"[INFO] Loaded model from {args.model_path}")
    
    # 收集每个特征的重建损失
    mean_feature_loss = collect_per_feature_recon_loss(
        model,
        train_loader,
        device,
        num_features=len(cfg_d.FEATURE_COLUMNS),
    )
    
    print("[INFO] Per-feature reconstruction loss:")
    for i, col in enumerate(cfg_d.FEATURE_COLUMNS):
        logging.info(f"Feature {col} (idx {i}): MSE Loss = {mean_feature_loss[i]:.6f}")


def task_attention_vis(args, device, cfg_d, cfg_t):
    """Attention 可视化任务（占位符，Task 5 处理）"""
    print("[INFO] Attention visualization task - to be implemented in Task 5")
    print("[INFO] This task calls attention_analysis.py")
    # TODO: Task 5 将集成 attention_analysis 模块
    # from attention_analysis import run_attention_analysis
    # train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    # model = build_model(num_classes, device)
    # ...


def task_manifold(args, device, cfg_d, cfg_t):
    """流形分析任务（占位符，Task 5 处理）"""
    print("[INFO] Manifold analysis task - to be implemented in Task 5")
    print("[INFO] This task calls manifold_analysis.py")
    # TODO: Task 5 将集成 manifold_analysis 模块
    # from manifold_analysis import run_manifold_analysis_single_model
    # train_loader, val_loader, test_loader, num_classes = build_dataloaders_npy()
    # model = build_model(num_classes=None, device=device)
    # ...


def main():
    parser = argparse.ArgumentParser(description="Table Transformer")
    parser.add_argument(
        "--task", 
        type=str, 
        default="train",
        choices=["train", "pretrain", "pretrain_v4", "evaluate", "extract_emb", 
                 "analysis", "attention_vis", "manifold", "loss_eval"],
        help="Task to run"
    )
    parser.add_argument("--config", type=str, default=None, help="Config file path")
    parser.add_argument("--model_path", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--pretrained_path", type=str, default=None, help="Pretrained model path")
    parser.add_argument("--sample_ratio", type=float, default=0.05, help="Sample ratio for embedding extraction")
    parser.add_argument("--num_batches", type=int, default=10, help="Number of batches for analysis")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args = parser.parse_args()
    
    # 初始化配置
    initialize_config(args.config)
    
    cfg_d = Config.dataset
    cfg_t = Config.training
    cfg_m = Config.model
    cfg_misc = Config.miscellaneous
    cfg_p = Config.pretrain
    
    # 设置随机种子
    if args.seed is not None:
        set_seed(args.seed)
    else:
        set_seed(cfg_t.SEED)
    
    # 创建目录
    os.makedirs(cfg_misc.MODEL_SAVE_PATH, exist_ok=True)
    os.makedirs(cfg_t.LOG_DIR, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if cfg_t.USE_CUDA and torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    
    # 根据任务类型执行相应功能
    if args.task == "train":
        task_train(args, device, cfg_d, cfg_t, cfg_m, cfg_misc)
    elif args.task == "pretrain":
        task_pretrain(args, device, cfg_d, cfg_t, cfg_p, cfg_misc)
    elif args.task == "pretrain_v4":
        task_pretrain_v4(args, device, cfg_d, cfg_t, cfg_p, cfg_misc)
    elif args.task == "evaluate":
        task_evaluate(args, device, cfg_d, cfg_t)
    elif args.task == "extract_emb":
        task_extract_embeddings(args, device, cfg_d, cfg_t)
    elif args.task == "analysis":
        task_analysis(args, device, cfg_d, cfg_t)
    elif args.task == "attention_vis":
        task_attention_vis(args, device, cfg_d, cfg_t)
    elif args.task == "manifold":
        task_manifold(args, device, cfg_d, cfg_t)
    elif args.task == "loss_eval":
        task_loss_eval(args, device, cfg_d, cfg_t, cfg_p)
    else:
        print(f"[ERROR] Unknown task: {args.task}")


if __name__ == "__main__":
    main()
