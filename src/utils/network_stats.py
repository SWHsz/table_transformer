"""
网络流量统计工具模块

提供网络流量文件统计功能，包括：
- 源/目的网段分布统计
- 网段对（src-dst pair）统计
- 基于流文件名的 IP 和端口信息解析
"""

import os
import re
import ipaddress
from collections import Counter
from typing import Dict, Tuple, List, Optional

from src.config import DatasetConfig


# 文件名格式：<src_ip_int>_<src_port>_to_<dst_ip_int>_<dst_port>.csv
FILENAME_RE = re.compile(r"^(\d+)_(\d+)_to_(\d+)_(\d+)$")


def int_to_ip(ip_int: int) -> ipaddress.IPv4Address:
    """将整数 IP 转为 IPv4Address 对象"""
    return ipaddress.IPv4Address(ip_int)


def ip_to_network(ip: ipaddress.IPv4Address, netmask: int) -> ipaddress.IPv4Network:
    """给定 IP 和掩码，返回对应的网段，例如 /24"""
    return ipaddress.ip_network(f"{ip}/{netmask}", strict=False)


def parse_flow_filename(filename: str) -> Optional[Tuple[int, int, int, int]]:
    """
    解析流文件名，提取源/目的 IP 和端口信息。
    
    Args:
        filename: 流文件名（不含扩展名）
        
    Returns:
        如果匹配成功，返回 (src_ip_int, src_port, dst_ip_int, dst_port)
        否则返回 None
    """
    m = FILENAME_RE.match(filename)
    if not m:
        return None
    src_ip_int_str, src_port_str, dst_ip_int_str, dst_port_str = m.groups()
    return (
        int(src_ip_int_str),
        int(src_port_str),
        int(dst_ip_int_str),
        int(dst_port_str)
    )


def analyze_network_distribution(
    root_dir: str,
    netmask: int = 24
) -> Dict[str, Counter]:
    """
    分析网络流量的网段分布情况。
    
    Args:
        root_dir: 要分析的根目录（包含流 CSV 文件）
        netmask: 网段掩码，比如 24 表示 /24 网段
        
    Returns:
        包含以下统计结果的字典：
        - src_net: 源网段统计
        - dst_net: 目的网段统计
        - total_net: 总网段统计（源+目的）
        - pair_net: 网段对统计
        - skipped_files: 跳过的文件列表
    """
    src_net_counter = Counter()
    dst_net_counter = Counter()
    pair_net_counter = Counter()
    total_net_counter = Counter()
    skipped_files = []

    for root, _, files in os.walk(root_dir):
        for fname in files:
            if not fname.endswith(".csv"):
                continue

            name_no_ext = fname[:-4]  # 去掉 .csv
            parsed = parse_flow_filename(name_no_ext)
            if not parsed:
                skipped_files.append(os.path.join(root, fname))
                continue

            src_ip_int, src_port, dst_ip_int, dst_port = parsed

            # 转成 IPv4 地址
            src_ip = int_to_ip(src_ip_int)
            dst_ip = int_to_ip(dst_ip_int)

            # 取网段
            src_net = ip_to_network(src_ip, netmask)   # eg: 59.41.39.0/24
            dst_net = ip_to_network(dst_ip, netmask)

            # 计数
            src_net_counter[str(src_net)] += 1
            dst_net_counter[str(dst_net)] += 1
            total_net_counter[str(src_net)] += 1
            total_net_counter[str(dst_net)] += 1
            pair_net_counter[(str(src_net), str(dst_net))] += 1

    return {
        'src_net': src_net_counter,
        'dst_net': dst_net_counter,
        'total_net': total_net_counter,
        'pair_net': pair_net_counter,
        'skipped_files': skipped_files,
    }


def print_network_stats(
    stats: Dict[str, Counter],
    netmask: int = 24,
    max_display: int = 20
) -> None:
    """
    打印网络统计结果。
    
    Args:
        stats: analyze_network_distribution 返回的统计字典
        netmask: 网段掩码（用于显示）
        max_display: 最多显示多少个跳过的文件
    """
    src_net_counter = stats['src_net']
    dst_net_counter = stats['dst_net']
    total_net_counter = stats['total_net']
    pair_net_counter = stats['pair_net']
    skipped_files = stats['skipped_files']

    print(f"统计完成，网段掩码为 /{netmask}")
    print()

    print("【按源网段统计（src network）】")
    for net, cnt in src_net_counter.most_common():
        print(f"{net}: {cnt} files")

    print("\n【按目的网段统计（dst network）】")
    for net, cnt in dst_net_counter.most_common():
        print(f"{net}: {cnt} files")

    print("\n【按总网段统计（src + dst network）】")
    for net, cnt in total_net_counter.most_common():
        print(f"{net}: {cnt} files")

    print("\n【按 (源网段, 目的网段) 统计】")
    for (src_net, dst_net), cnt in pair_net_counter.most_common():
        print(f"{src_net} -> {dst_net}: {cnt} files")

    if skipped_files:
        print("\n【未匹配到约定文件名格式的文件（已跳过）】")
        for path in skipped_files[:max_display]:
            print("  ", path)
        if len(skipped_files) > max_display:
            print(f"  ... 共 {len(skipped_files)} 个")


def analyze_dataset_network(
    dataset_name: Optional[str] = None,
    netmask: int = 24,
    target_app: Optional[str] = None
) -> Dict[str, Counter]:
    """
    分析指定数据集的网络流量分布。
    
    使用 DatasetConfig 中的配置自动确定数据路径。
    
    Args:
        dataset_name: 数据集名称，如果为 None 则使用配置中的默认数据集
        netmask: 网段掩码，默认为 24
        target_app: 目标应用名称，如果指定则只分析该应用的流量
        
    Returns:
        网络分布统计字典
    """
    if dataset_name is None:
        dataset_name = DatasetConfig.dataset_name
    
    root_dir = DatasetConfig.MATRIX_DIR
    if target_app:
        root_dir = os.path.join(root_dir, target_app)
    
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"Directory not found: {root_dir}")
    
    print(f"Analyzing network distribution for dataset: {dataset_name}")
    if target_app:
        print(f"Target application: {target_app}")
    print(f"Root directory: {root_dir}")
    print(f"Netmask: /{netmask}")
    
    stats = analyze_network_distribution(root_dir, netmask)
    print_network_stats(stats, netmask)
    
    return stats


if __name__ == "__main__":
    # 示例：分析当前配置数据集的网段分布
    analyze_dataset_network()
