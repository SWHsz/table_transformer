"""
Attention Visualization Analysis for FlowSem-MAE
用于可视化 Time-axis 和 FSU-axis 的 attention weights
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, Tuple, List, Dict
import os


class AxialAttentionLayerWithWeights(nn.Module):
    """
    修改版的 AxialAttentionLayer，可以返回 attention weights
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.attn_time = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.attn_feat = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

        self.ffn_time = self._make_ffn(d_model, dim_ff, dropout)
        self.ffn_feat = self._make_ffn(d_model, dim_ff, dropout)

        self.norm1_time = nn.LayerNorm(d_model)
        self.norm2_time = nn.LayerNorm(d_model)
        self.norm1_feat = nn.LayerNorm(d_model)
        self.norm2_feat = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def _make_ffn(self, d_model, dim_ff, dropout):
        return nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )

    def forward(
        self, 
        x: torch.Tensor, 
        padding_mask: torch.Tensor | None = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Args:
            x: [B, T, F, D]
            padding_mask: [B, T] True=valid, False=pad
            return_attention: 是否返回attention weights
        
        Returns:
            x_out: [B, T, F, D]
            attn_weights: dict with 'time_attn' and 'fsu_attn' if return_attention=True
        """
        B, T, F, D = x.shape
        attn_weights = {}

        # ===== Time-axis attention =====
        x_time = x.permute(0, 2, 1, 3).contiguous().view(B * F, T, D)
        
        if padding_mask is not None:
            pad = (~padding_mask).unsqueeze(1).expand(B, F, T).reshape(B * F, T)
        else:
            pad = None

        x_time_norm = self.norm1_time(x_time)
        attn_out, time_attn_weights = self.attn_time(
            x_time_norm, x_time_norm, x_time_norm, 
            key_padding_mask=pad,
            average_attn_weights=False  # 返回每个head的权重
        )
        
        if return_attention:
            # time_attn_weights: [B*F, nhead, T, T] -> [B, F, nhead, T, T]
            nhead = time_attn_weights.shape[1]
            attn_weights['time_attn'] = time_attn_weights.view(B, F, nhead, T, T)

        x_time = x_time + self.dropout(attn_out)
        x_time = x_time + self.dropout(self.ffn_time(self.norm2_time(x_time)))
        x_time = x_time.view(B, F, T, D).permute(0, 2, 1, 3).contiguous()

        # ===== FSU-axis attention =====
        x_feat = x_time.view(B * T, F, D)
        x_feat_norm = self.norm1_feat(x_feat)
        attn_out_feat, fsu_attn_weights = self.attn_feat(
            x_feat_norm, x_feat_norm, x_feat_norm,
            average_attn_weights=False
        )
        
        if return_attention:
            # fsu_attn_weights: [B*T, nhead, F, F] -> [B, T, nhead, F, F]
            nhead = fsu_attn_weights.shape[1]
            attn_weights['fsu_attn'] = fsu_attn_weights.view(B, T, nhead, F, F)

        x_feat = x_feat + self.dropout(attn_out_feat)
        x_feat = x_feat + self.dropout(self.ffn_feat(self.norm2_feat(x_feat)))
        x_out = x_feat.view(B, T, F, D)

        if return_attention:
            return x_out, attn_weights
        return x_out, None


class AttentionVisualizer:
    """
    Attention可视化分析器
    """
    def __init__(
        self, 
        model: nn.Module, 
        device: torch.device,
        feature_names: Optional[List[str]] = None
    ):
        """
        Args:
            model: FlowTransformer2DPerFeature 模型
            device: 计算设备
            feature_names: FSU特征名称列表
        """
        self.model = model
        self.device = device
        self.feature_names = feature_names
        
        # 存储attention weights的hook
        self.attention_weights = {}
        self._register_hooks()
    
    def _register_hooks(self):
        """注册forward hooks来捕获attention weights"""
        self.hooks = []
        
        for layer_idx, layer in enumerate(self.model.layers):
            # 为每层的attention注册hook
            hook_time = layer.attn_time.register_forward_hook(
                self._make_hook(f'layer_{layer_idx}_time')
            )
            hook_fsu = layer.attn_feat.register_forward_hook(
                self._make_hook(f'layer_{layer_idx}_fsu')
            )
            self.hooks.extend([hook_time, hook_fsu])
    
    def _make_hook(self, name: str):
        """创建hook函数"""
        def hook(module, input, output):
            # output是tuple: (attn_output, attn_weights)
            if isinstance(output, tuple) and len(output) >= 2:
                self.attention_weights[name] = output[1].detach().cpu()
        return hook
    
    def remove_hooks(self):
        """移除所有hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    @torch.no_grad()
    def extract_attention(
        self, 
        x: torch.Tensor, 
        padding_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        提取模型的attention weights
        
        Args:
            x: [B, T, F] 输入数据
            padding_mask: [B, T] padding mask
            
        Returns:
            attention_weights: 包含各层attention的字典
        """
        self.model.eval()
        self.attention_weights = {}
        
        x = x.to(self.device)
        if padding_mask is not None:
            padding_mask = padding_mask.to(self.device)
        
        # Forward pass会触发hooks
        _ = self.model(x, padding_mask=padding_mask)
        
        return self.attention_weights.copy()
    
    def visualize_time_attention(
        self,
        attn_weights: torch.Tensor,
        layer_idx: int = 0,
        head_idx: Optional[int] = None,
        sample_idx: int = 0,
        fsu_idx: int = 0,
        save_path: Optional[str] = None,
        title_prefix: str = ""
    ):
        """
        可视化Time-axis attention
        
        Args:
            attn_weights: attention weights tensor
            layer_idx: 层索引
            head_idx: head索引，None表示平均所有heads
            sample_idx: batch中的样本索引
            fsu_idx: FSU索引（对哪个FSU的时间attention）
            save_path: 保存路径
            title_prefix: 标题前缀
        """
        # attn_weights shape: [B*F, nhead, T, T] 或处理后的
        # 需要根据实际shape处理
        
        if len(attn_weights.shape) == 4:
            # [B*F, nhead, T, T]
            B_F, nhead, T, _ = attn_weights.shape
            # 假设我们知道F
            F = self.model.num_features if hasattr(self.model, 'num_features') else 20
            B = B_F // F
            attn = attn_weights.view(B, F, nhead, T, T)
            attn = attn[sample_idx, fsu_idx]  # [nhead, T, T]
        else:
            attn = attn_weights
        
        if head_idx is not None:
            attn = attn[head_idx]  # [T, T]
            title = f"{title_prefix}Layer {layer_idx} Head {head_idx} - Time Attention"
        else:
            attn = attn.mean(dim=0)  # [T, T] 平均所有heads
            title = f"{title_prefix}Layer {layer_idx} (avg heads) - Time Attention"
        
        attn = attn.numpy()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            attn, 
            ax=ax, 
            cmap='Blues',
            xticklabels=[f'P{i}' for i in range(attn.shape[1])],
            yticklabels=[f'P{i}' for i in range(attn.shape[0])],
            annot=True if attn.shape[0] <= 10 else False,
            fmt='.2f',
            cbar_kws={'label': 'Attention Weight'}
        )
        ax.set_xlabel('Key (Packet Position)')
        ax.set_ylabel('Query (Packet Position)')
        ax.set_title(title)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        plt.close()
        
        return fig
    
    def visualize_fsu_attention(
        self,
        attn_weights: torch.Tensor,
        layer_idx: int = 0,
        head_idx: Optional[int] = None,
        sample_idx: int = 0,
        time_idx: int = 0,
        save_path: Optional[str] = None,
        title_prefix: str = ""
    ):
        """
        可视化FSU-axis attention
        
        Args:
            attn_weights: attention weights tensor
            layer_idx: 层索引
            head_idx: head索引，None表示平均所有heads
            sample_idx: batch中的样本索引
            time_idx: 时间步索引
            save_path: 保存路径
            title_prefix: 标题前缀
        """
        # attn_weights shape: [B*T, nhead, F, F]
        if len(attn_weights.shape) == 4:
            B_T, nhead, F, _ = attn_weights.shape
            T = 10  # 假设T=10
            B = B_T // T
            attn = attn_weights.view(B, T, nhead, F, F)
            attn = attn[sample_idx, time_idx]  # [nhead, F, F]
        else:
            attn = attn_weights
        
        if head_idx is not None:
            attn = attn[head_idx]  # [F, F]
            title = f"{title_prefix}Layer {layer_idx} Head {head_idx} - FSU Attention"
        else:
            attn = attn.mean(dim=0)  # [F, F]
            title = f"{title_prefix}Layer {layer_idx} (avg heads) - FSU Attention"
        
        attn = attn.numpy()
        
        # 使用特征名称作为标签
        if self.feature_names and len(self.feature_names) == attn.shape[0]:
            labels = self.feature_names
        else:
            labels = [f'F{i}' for i in range(attn.shape[0])]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            attn, 
            ax=ax, 
            cmap='Reds',
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={'label': 'Attention Weight'}
        )
        ax.set_xlabel('Key (FSU)')
        ax.set_ylabel('Query (FSU)')
        ax.set_title(title)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        plt.close()
        
        return fig
    
    def visualize_attention_patterns(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        save_dir: str = './attention_vis',
        sample_idx: int = 0
    ):
        """
        综合可视化：生成所有层的attention patterns
        
        Args:
            x: [B, T, F] 输入数据
            padding_mask: [B, T] padding mask
            save_dir: 保存目录
            sample_idx: 要可视化的样本索引
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 提取attention
        attn_dict = self.extract_attention(x, padding_mask)
        
        num_layers = len([k for k in attn_dict.keys() if 'time' in k])
        
        # 为每一层生成可视化
        for layer_idx in range(num_layers):
            time_key = f'layer_{layer_idx}_time'
            fsu_key = f'layer_{layer_idx}_fsu'
            
            if time_key in attn_dict:
                self.visualize_time_attention(
                    attn_dict[time_key],
                    layer_idx=layer_idx,
                    sample_idx=sample_idx,
                    save_path=os.path.join(save_dir, f'time_attn_layer{layer_idx}.png')
                )
            
            if fsu_key in attn_dict:
                self.visualize_fsu_attention(
                    attn_dict[fsu_key],
                    layer_idx=layer_idx,
                    sample_idx=sample_idx,
                    save_path=os.path.join(save_dir, f'fsu_attn_layer{layer_idx}.png')
                )
        
        print(f"All visualizations saved to {save_dir}")
        return attn_dict
    
    def analyze_attention_statistics(
        self,
        dataloader,
        num_batches: int = 10
    ) -> Dict[str, np.ndarray]:
        """
        统计分析：在多个batch上计算平均attention patterns
        
        Args:
            dataloader: 数据加载器
            num_batches: 使用的batch数量
            
        Returns:
            统计结果字典
        """
        all_time_attn = []
        all_fsu_attn = []
        
        for i, (x, padding_mask, _) in enumerate(dataloader):
            if i >= num_batches:
                break
            
            attn_dict = self.extract_attention(x, padding_mask)
            
            # 收集最后一层的attention（通常最有意义）
            last_layer_idx = len([k for k in attn_dict.keys() if 'time' in k]) - 1
            
            time_key = f'layer_{last_layer_idx}_time'
            fsu_key = f'layer_{last_layer_idx}_fsu'
            
            if time_key in attn_dict:
                all_time_attn.append(attn_dict[time_key])
            if fsu_key in attn_dict:
                all_fsu_attn.append(attn_dict[fsu_key])
        
        # 计算平均
        results = {}
        
        if all_time_attn:
            # 平均所有samples和heads
            avg_time = torch.cat(all_time_attn, dim=0).mean(dim=(0, 1)).numpy()
            results['avg_time_attn'] = avg_time
        
        if all_fsu_attn:
            avg_fsu = torch.cat(all_fsu_attn, dim=0).mean(dim=(0, 1)).numpy()
            results['avg_fsu_attn'] = avg_fsu
        
        return results
    
    def plot_aggregated_attention(
        self,
        stats: Dict[str, np.ndarray],
        save_path: Optional[str] = None
    ):
        """
        绘制聚合的attention统计图
        
        Args:
            stats: analyze_attention_statistics的返回结果
            save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Time attention
        if 'avg_time_attn' in stats:
            print(attn)
            ax = axes[0]
            attn = stats['avg_time_attn']
            sns.heatmap(
                attn, ax=ax, cmap='Blues',
                xticklabels=[f'P{i}' for i in range(attn.shape[1])],
                yticklabels=[f'P{i}' for i in range(attn.shape[0])],
                annot=True, fmt='.2f'
            )
            ax.set_title('Average Time-axis Attention\n(Inter-packet Dependencies)')
            ax.set_xlabel('Key (Packet)')
            ax.set_ylabel('Query (Packet)')
        
        # FSU attention
        if 'avg_fsu_attn' in stats:
            ax = axes[1]
            attn = stats['avg_fsu_attn']
            labels = self.feature_names if self.feature_names else [f'F{i}' for i in range(attn.shape[0])]
            sns.heatmap(
                attn, ax=ax, cmap='Reds',
                xticklabels=labels,
                yticklabels=labels
            )
            ax.set_title('Average FSU-axis Attention\n(Intra-packet Field Relationships)')
            ax.set_xlabel('Key (FSU)')
            ax.set_ylabel('Query (FSU)')
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        plt.show()
        plt.close()


def run_attention_analysis(
    model,
    test_loader,
    device,
    feature_names: Optional[List[str]] = None,
    save_dir: str = './attention_analysis',
    num_batches: int = 10
):
    """
    运行完整的attention分析
    
    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 计算设备
        feature_names: FSU名称列表
        save_dir: 保存目录
        num_batches: 分析的batch数量
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 创建可视化器
    visualizer = AttentionVisualizer(model, device, feature_names)
    
    print("=" * 60)
    print("Attention Visualization Analysis")
    print("=" * 60)
    
    # 1. 单样本可视化
    print("\n[1/3] Generating single-sample attention maps...")
    x_sample, mask_sample, _ = next(iter(test_loader))
    visualizer.visualize_attention_patterns(
        x_sample, mask_sample,
        save_dir=os.path.join(save_dir, 'single_sample'),
        sample_idx=0
    )
    
    # 2. 统计分析
    print(f"\n[2/3] Computing attention statistics over {num_batches} batches...")
    stats = visualizer.analyze_attention_statistics(test_loader, num_batches)
    
    # 3. 聚合可视化
    print("\n[3/3] Generating aggregated attention plots...")
    visualizer.plot_aggregated_attention(
        stats,
        save_path=os.path.join(save_dir, 'aggregated_attention.png')
    )
    
    # 保存统计数据
    np.savez(
        os.path.join(save_dir, 'attention_stats.npz'),
        **stats
    )
    
    # 清理hooks
    visualizer.remove_hooks()
    
    print("\n" + "=" * 60)
    print(f"Analysis complete! Results saved to {save_dir}")
    print("=" * 60)
    
    return stats


# ============ 在 main.py 中添加的代码 ============

def add_attention_analysis_task():
    """
    在 main.py 的 task 分支中添加以下代码:
    
    elif cfg_t.TASK == 'attention_vis':
        from attention_visualizer import run_attention_analysis
        
        # 加载预训练模型
        model.load_state_dict(torch.load(
            "path/to/your/model.pth", 
            map_location=device
        ))
        
        # 定义FSU名称（根据你的FEATURE_COLUMNS）
        feature_names = cfg_d.FEATURE_COLUMNS  # 或手动定义
        
        # 运行分析
        stats = run_attention_analysis(
            model=model,
            test_loader=test_loader,
            device=device,
            feature_names=feature_names,
            save_dir='./attention_analysis',
            num_batches=20
        )
        
        # 打印关键发现
        print("\n=== Key Findings ===")
        if 'avg_time_attn' in stats:
            time_attn = stats['avg_time_attn']
            # 找出最强的时间依赖
            np.fill_diagonal(time_attn, 0)  # 排除自注意力
            max_idx = np.unravel_index(np.argmax(time_attn), time_attn.shape)
            print(f"Strongest time dependency: Packet {max_idx[0]} -> Packet {max_idx[1]}")
        
        if 'avg_fsu_attn' in stats:
            fsu_attn = stats['avg_fsu_attn']
            np.fill_diagonal(fsu_attn, 0)
            max_idx = np.unravel_index(np.argmax(fsu_attn), fsu_attn.shape)
            print(f"Strongest FSU dependency: {feature_names[max_idx[0]]} -> {feature_names[max_idx[1]]}")
    """
    pass


if __name__ == "__main__":
    # 测试代码
    print("Attention Visualizer module loaded successfully.")
    print("To use, import run_attention_analysis and call it with your model and dataloader.")