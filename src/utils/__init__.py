"""
工具模块

提供各种实用工具函数和类，包括：
- 特征提取（feature_extract）: 从 pcap 文件提取流特征
- 网络统计（network_stats）: 网络流量分布分析
- 标签生成（label_generator）: 从目录结构生成标签映射
- 文件监控（watchdog_utils）: 文件系统事件监控
"""

# 特征提取模块
from src.utils.feature_extract import (
    ip_to_int,
    extract_bidirectional_flow_features,
    process_all_pcap_files,
    extract_features_from_dataset,
)

# 网络统计模块
from src.utils.network_stats import (
    int_to_ip,
    ip_to_network,
    parse_flow_filename,
    analyze_network_distribution,
    print_network_stats,
    analyze_dataset_network,
)

# 标签生成模块
from src.utils.label_generator import (
    generate_label_map_from_directory,
    print_label_map,
    get_label_map,
    validate_label_map,
    get_class_names,
    get_num_classes,
)

# 文件监控模块
from src.utils.watchdog_utils import (
    FileWatcherHandler,
    watch_folder,
    create_watchdog,
)

__all__ = [
    # feature_extract
    "ip_to_int",
    "extract_bidirectional_flow_features",
    "process_all_pcap_files",
    "extract_features_from_dataset",
    # network_stats
    "int_to_ip",
    "ip_to_network",
    "parse_flow_filename",
    "analyze_network_distribution",
    "print_network_stats",
    "analyze_dataset_network",
    # label_generator
    "generate_label_map_from_directory",
    "print_label_map",
    "get_label_map",
    "validate_label_map",
    "get_class_names",
    "get_num_classes",
    # watchdog_utils
    "FileWatcherHandler",
    "watch_folder",
    "create_watchdog",
]
