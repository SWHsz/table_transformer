#!/usr/bin/env python
import os
import re
import ipaddress
from collections import Counter

# ===== 配置区域 =====
# 要统计的根目录（改成你的目录）
ROOT_DIR = "/root/table_transformer/dataset/iscxvpn2016/matrix/vpn_youtube_A"

# 网段掩码，比如 24 表示 /24 网段
NETMASK = 24

# 文件名格式：
#  <src_ip_int>_<src_port>_to_<dst_ip_int>_<dst_port>.csv
FILENAME_RE = re.compile(r"^(\d+)_(\d+)_to_(\d+)_(\d+)$")
# ===================


def int_to_ip(ip_int: int) -> ipaddress.IPv4Address:
    """将整数 IP 转为 IPv4Address 对象"""
    return ipaddress.IPv4Address(ip_int)


def ip_to_network(ip: ipaddress.IPv4Address, netmask: int) -> ipaddress.IPv4Network:
    """给定 IP 和掩码，返回对应的网段，例如 /24"""
    return ipaddress.ip_network(f"{ip}/{netmask}", strict=False)


def main():
    src_net_counter = Counter()
    dst_net_counter = Counter()
    pair_net_counter = Counter()
    total_net_counter = Counter()

    skipped_files = []

    for root, _, files in os.walk(ROOT_DIR):
        for fname in files:
            if not fname.endswith(".csv"):
                continue

            name_no_ext = fname[:-4]  # 去掉 .csv
            m = FILENAME_RE.match(name_no_ext)
            if not m:
                skipped_files.append(os.path.join(root, fname))
                continue

            src_ip_int_str, src_port_str, dst_ip_int_str, dst_port_str = m.groups()
            src_ip_int = int(src_ip_int_str)
            dst_ip_int = int(dst_ip_int_str)

            # 转成 IPv4 地址
            src_ip = int_to_ip(src_ip_int)
            dst_ip = int_to_ip(dst_ip_int)

            # 取网段
            src_net = ip_to_network(src_ip, NETMASK)   # eg: 59.41.39.0/24
            dst_net = ip_to_network(dst_ip, NETMASK)

            # 计数
            src_net_counter[str(src_net)] += 1
            dst_net_counter[str(dst_net)] += 1
            total_net_counter[str(src_net)] += 1
            total_net_counter[str(dst_net)] += 1
            pair_net_counter[(str(src_net), str(dst_net))] += 1

    # ===== 输出结果 =====
    print(f"统计完成，网段掩码为 /{NETMASK}")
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
        for path in skipped_files[:20]:
            print("  ", path)
        if len(skipped_files) > 20:
            print(f"  ... 共 {len(skipped_files)} 个")


if __name__ == "__main__":
    main()
