"""
Dual Analysis for manifold_data_share.npz and manifold_data_spec.npz
分析两个流形数据文件，生成四个PDF图

使用方法:
    python manifold_analysis_dual.py --share_path ./manifold_data_share.npz --spec_path ./manifold_data_spec.npz --save_dir ./output
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional
import argparse
import os
plt.rcParams.update({'font.size': 20})
plt.rcParams['pdf.fonttype'] = 42

def load_manifold_data(npz_path: str) -> dict:
    """加载manifold_data.npz"""
    data = np.load(npz_path, allow_pickle=True)
    result = {
        'centroid_distances': data['centroid_distances'],
        'intra_variances': data['intra_variances']
    }
    if 'embeddings' in data:
        result['embeddings'] = data['embeddings']
    return result


def plot_distance_heatmap(
    distances: np.ndarray,
    names: List[str],
    title: str,
    save_path: str
):
    """绘制距离热力图并保存为PDF"""
    F_selected = len(names)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    print(distances.max(), distances.min())
    sns.heatmap(
        distances,
        ax=ax,
        cmap='YlOrRd',
        xticklabels=names,
        yticklabels=names,
        annot=F_selected <= 12,
        fmt='.2f',
        cbar_kws={'label': 'Euclidean Distance'}
    )
    # ax.set_title(title, fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_variance_barh(
    variances: np.ndarray,
    names: List[str],
    title: str,
    save_path: str
):
    """绘制类内方差柱状图并保存为PDF"""
    F_selected = len(names)
    
    # 排序
    sorted_idx = np.argsort(variances)
    sorted_names = [names[i] for i in sorted_idx]
    sorted_vars = variances[sorted_idx]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, F_selected))
    bars = ax.barh(range(F_selected), sorted_vars, color=colors)
    
    ax.set_yticks(range(F_selected))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Intra-FSU Variance')
    # ax.set_title(title, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0,sorted_vars[-1]*1.1)
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, sorted_vars)):
        ax.text(val*1.01, i, f'{val:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")


def analyze_and_save_pdfs(
    npz_path: str,
    selected_indices: List[int],
    feature_names: List[str],
    save_dir: str,
    prefix: str  # "share" or "spec"
):
    """分析单个npz文件并保存两个PDF"""
    
    # 加载数据
    data = load_manifold_data(npz_path)
    print(data['centroid_distances'].shape)
    full_distances = data['centroid_distances']
    full_variances = data['intra_variances']
    
    F_total = full_distances.shape[0]
    
    # 验证索引
    selected_indices = [i for i in selected_indices if 0 <= i < F_total]
    F_selected = len(selected_indices)
    
    if F_selected == 0:
        print(f"[ERROR] No valid FSU indices for {prefix}")
        return
    
    # 提取子矩阵
    sub_distances = full_distances[np.ix_(selected_indices, selected_indices)]
    sub_variances = full_variances[selected_indices]
    
    # 获取名称
    sub_names = [feature_names[i] for i in selected_indices]
    
    # 打印统计信息
    print("=" * 60)
    print(f"Analysis for {prefix} ({F_selected}/{F_total} FSUs)")
    print("=" * 60)
    
    mask = ~np.eye(F_selected, dtype=bool)
    mean_inter_distance = sub_distances[mask].mean()
    mean_intra_variance = sub_variances.mean()
    separation_score = mean_inter_distance / (np.sqrt(mean_intra_variance) + 1e-8)
    
    print(f"Mean Inter-FSU Distance: {mean_inter_distance:.4f}")
    print(f"Mean Intra-FSU Variance: {mean_intra_variance:.6f}")
    print(f"Manifold Separation Score: {separation_score:.4f}")
    
    # 保存PDF
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 距离热力图
    heatmap_path = os.path.join(save_dir, f'{prefix}_centroid_distances.pdf')
    plot_distance_heatmap(
        distances=sub_distances,
        names=sub_names,
        title=f'FSU Centroid Distances ({prefix})\n({F_selected} selected FSUs)',
        save_path=heatmap_path
    )
    
    # 2. 方差柱状图
    barh_path = os.path.join(save_dir, f'{prefix}_intra_variance.pdf')
    plot_variance_barh(
        variances=sub_variances,
        names=sub_names,
        title=f'Intra-FSU Variance ({prefix})\n(lower = more compact embedding)',
        save_path=barh_path
    )
    
    return {
        'distances': sub_distances,
        'variances': sub_variances,
        'names': sub_names,
        'mean_inter_distance': mean_inter_distance,
        'mean_intra_variance': mean_intra_variance,
        'separation_score': separation_score
    }


def main():
    parser = argparse.ArgumentParser(description='Dual analysis of manifold data')
    parser.add_argument('--share_path', type=str, default='./manifold_data_share.npz',
                        help='Path to manifold_data_share.npz')
    parser.add_argument('--spec_path', type=str, default='./manifold_data_spec.npz',
                        help='Path to manifold_data_spec.npz')
    parser.add_argument('--save_dir', type=str, default='./',
                        help='Directory to save PDF figures')
    args = parser.parse_args()
    
    # 定义特征列
    FEATURE_COLUMNS = [
        "frame.encap_type", "frame.time_epoch", "frame.time_delta", "frame.time_relative", "frame.number", "frame.len", "frame.marked", 
        "ip.version", "ip.hdr_len", "ip.dsfield", "ip.dsfield.dscp", "ip.dsfield.ecn", "ip.len", "ip.id",
        "ip.flags", "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto",
        "ip.checksum", "ip.checksum.status", "tcp.stream",
        "tcp.len", "tcp.seq", "tcp.nxtseq", "tcp.ack", "tcp.hdr_len", "tcp.flags",
        "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack",
        "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
        "tcp.window_size", "tcp.window_size_scalefactor", "tcp.checksum", "tcp.checksum.status", "tcp.urgent_pointer",
        "tcp.time_relative", "tcp.time_delta", "tcp.analysis.bytes_in_flight", "tcp.analysis.push_bytes_sent", "tcp.segment",
        "tcp.segment.count", "tcp.reassembled.length", "udp.length",
        "udp.checksum", "udp.checksum.status", "udp.stream", "l4_payload_len",
        "direction",
    ]
    
    # XGBoost特征重要性
    tls120_xgboost = {
        'ip.flags.df': 0.2577482223620138,
        'ip.ttl': 0.11197256917231815,
        'tcp.flags.reset': 0.08484389960735599,
        "tcp.window_size": 0.0798289565448761,
        # "tcp.window_size_scalefactor": 0.0700000000000000,
        "tcp.time_delta": 0.06979723399877548,
        "tcp.reassembled.length": 0.06782330368471146,
        "l4_payload_len": 0.06694363537454605,
        'frame.len': 0.05661443062642368,
        'tcp.flags.fin': 0.05158019311371674,
        'tcp.flags.ack': 0.05129170949462961,
        'tcp.flags.push': 0.038068181964274,
        'frame.time_delta': 0.03596516270783614,
        'ip.frag_offset': 0.028961194690278528,
        'direction': 0.02637493163503316,
        'tcp.flags.urg': 0.016095382673046447,
        'tcp.flags.res': 0.013952662097065603,
        'tcp.flags.cwr': 0.0033247453451416076,
        'tcp.flags.syn': 0.0027821542207320435,
        'ip.proto': 0.000668295015623727,
        'ip.flags.rb': 0.0,
        'ip.flags.mf': 0.0,
    }
    
    # 获取特定字段的索引
    indices = [FEATURE_COLUMNS.index(key) for key in tls120_xgboost.keys()]
    
    print("\n" + "=" * 60)
    print("Dual Manifold Analysis")
    print("=" * 60)
    print(f"\nShare NPZ: {args.share_path}")
    print(f"Spec NPZ: {args.spec_path}")
    print(f"Output Dir: {args.save_dir}")
    print(f"Selected {len(indices)} FSUs based on XGBoost importance")
    
    # 分析 share
    print("\n")
    share_results = analyze_and_save_pdfs(
        npz_path=args.share_path,
        selected_indices=indices,
        feature_names=FEATURE_COLUMNS,
        save_dir=args.save_dir,
        prefix='share'
    )
    
    # 分析 spec
    print("\n")
    spec_results = analyze_and_save_pdfs(
        npz_path=args.spec_path,
        selected_indices=indices,
        feature_names=FEATURE_COLUMNS,
        save_dir=args.save_dir,
        prefix='spec'
    )
    
    print("\n" + "=" * 60)
    print("All PDFs generated successfully!")
    print("=" * 60)
    print(f"\nGenerated files:")
    print(f"  1. {args.save_dir}/share_centroid_distances.pdf")
    print(f"  2. {args.save_dir}/share_intra_variance.pdf")
    print(f"  3. {args.save_dir}/spec_centroid_distances.pdf")
    print(f"  4. {args.save_dir}/spec_intra_variance.pdf")


if __name__ == "__main__":
    main()