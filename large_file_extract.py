"""
使用 Scapy 流式读取大型 pcap 文件，提取双向流特征。
内存占用恒定，适合处理超大文件（如 9GB+）。
"""

import os
import csv
import argparse
from collections import OrderedDict
from scapy.all import PcapReader, IP, TCP, UDP, Raw
from scapy.layers.tls.record import TLS
from scapy.layers.tls.handshake import TLSClientHello, TLSServerHello
import time


def ip_to_int(ip_str):
    """将 IP 地址转换为整数"""
    if not ip_str:
        return '0'
    try:
        parts = ip_str.split('.')
        return str(int(parts[0]) << 24 | int(parts[1]) << 16 | int(parts[2]) << 8 | int(parts[3]))
    except:
        return '0'


class LRUFileManager:
    """
    LRU 策略管理文件句柄，防止文件描述符耗尽。
    每个包直接写入文件，不在内存中累积。
    """
    
    def __init__(self, output_dir, fields, max_open_files=500):
        self.output_dir = output_dir
        self.fields = fields
        self.max_open_files = max_open_files
        
        # LRU 缓存：flow_key -> (file_handle, csv_writer)
        self.open_files = OrderedDict()
        # 记录哪些流已经写过 header
        self.initialized_flows = set()
        # 流方向映射：用于判断双向流
        self.flow_direction_map = {}  # flow_key_rev -> flow_key_fwd
        
        # 统计
        self.total_flows = 0
        self.total_packets_written = 0
    
    def _get_flow_key_and_direction(self, src_ip, src_port, dst_ip, dst_port):
        """确定流的规范 key 和包的方向"""
        fwd_key = (src_ip, src_port, dst_ip, dst_port)
        rev_key = (dst_ip, dst_port, src_ip, src_port)
        
        # 检查是否是已知流的反向
        if rev_key in self.initialized_flows:
            return rev_key, '0'  # 反向包
        elif fwd_key in self.initialized_flows:
            return fwd_key, '1'  # 正向包
        else:
            # 新流，以当前方向为正向
            return fwd_key, '1'
    
    def _open_file(self, flow_key):
        """打开或重新打开流文件"""
        # 检查是否需要关闭旧文件
        while len(self.open_files) >= self.max_open_files:
            # 关闭最久未使用的文件
            oldest_key, (f, _) = self.open_files.popitem(last=False)
            f.close()
        
        src_ip, src_port, dst_ip, dst_port = flow_key
        filename = f"{src_ip}_{src_port}_to_{dst_ip}_{dst_port}.csv"
        filepath = os.path.join(self.output_dir, filename)
        
        is_new = flow_key not in self.initialized_flows
        mode = 'w' if is_new else 'a'
        
        f = open(filepath, mode, newline='', encoding='utf-8', buffering=1)  # 行缓冲
        writer = csv.DictWriter(f, fieldnames=self.fields)
        
        if is_new:
            writer.writeheader()
            self.initialized_flows.add(flow_key)
            self.total_flows += 1
        
        self.open_files[flow_key] = (f, writer)
        return writer
    
    def write_packet(self, src_ip, src_port, dst_ip, dst_port, packet_data):
        """写入一个数据包到对应的流文件"""
        flow_key, direction = self._get_flow_key_and_direction(
            src_ip, src_port, dst_ip, dst_port
        )
        
        # 获取或打开文件
        if flow_key in self.open_files:
            # 移动到末尾（LRU 更新）
            self.open_files.move_to_end(flow_key)
            _, writer = self.open_files[flow_key]
        else:
            writer = self._open_file(flow_key)
        
        # 添加方向字段
        packet_data['direction'] = direction
        
        # 写入
        writer.writerow(packet_data)
        self.total_packets_written += 1
    
    def close_all(self):
        """关闭所有打开的文件"""
        for f, _ in self.open_files.values():
            f.close()
        self.open_files.clear()
    
    def get_stats(self):
        return {
            'total_flows': self.total_flows,
            'total_packets': self.total_packets_written,
            'open_files': len(self.open_files)
        }


def extract_packet_features(pkt, pkt_number, first_timestamp):
    """
    从 Scapy 包中提取特征，返回字典。
    """
    features = {}
    
    # Frame 层特征
    pkt_time = float(pkt.time)
    features['frame.time_epoch'] = str(pkt_time)
    features['frame.time_relative'] = str(pkt_time - first_timestamp)
    features['frame.number'] = str(pkt_number)
    features['frame.len'] = str(len(pkt))
    
    # IP 层特征
    if IP in pkt:
        ip = pkt[IP]
        features['ip.version'] = str(ip.version)
        features['ip.hdr_len'] = str(ip.ihl * 4)
        features['ip.dsfield'] = str(ip.tos)
        features['ip.dsfield.dscp'] = str(ip.tos >> 2)
        features['ip.dsfield.ecn'] = str(ip.tos & 0x03)
        features['ip.len'] = str(ip.len)
        features['ip.id'] = str(ip.id)
        features['ip.flags'] = str(int(ip.flags))
        features['ip.flags.df'] = '1' if ip.flags.DF else '0'
        features['ip.flags.mf'] = '1' if ip.flags.MF else '0'
        features['ip.frag_offset'] = str(ip.frag)
        features['ip.ttl'] = str(ip.ttl)
        features['ip.proto'] = str(ip.proto)
        features['ip.checksum'] = str(ip.chksum)
        features['ip.src'] = ip_to_int(ip.src)
        features['ip.dst'] = ip_to_int(ip.dst)
        features['ip.src_raw'] = ip.src
        features['ip.dst_raw'] = ip.dst
    
    # TCP 层特征
    if TCP in pkt:
        tcp = pkt[TCP]
        features['tcp.srcport'] = str(tcp.sport)
        features['tcp.dstport'] = str(tcp.dport)
        features['tcp.seq'] = str(tcp.seq)
        features['tcp.ack'] = str(tcp.ack)
        features['tcp.hdr_len'] = str(tcp.dataofs * 4)
        features['tcp.flags'] = str(int(tcp.flags))
        features['tcp.flags.syn'] = '1' if tcp.flags.S else '0'
        features['tcp.flags.ack'] = '1' if tcp.flags.A else '0'
        features['tcp.flags.fin'] = '1' if tcp.flags.F else '0'
        features['tcp.flags.reset'] = '1' if tcp.flags.R else '0'
        features['tcp.flags.push'] = '1' if tcp.flags.P else '0'
        features['tcp.flags.urg'] = '1' if tcp.flags.U else '0'
        features['tcp.window_size'] = str(tcp.window)
        features['tcp.checksum'] = str(tcp.chksum)
        features['tcp.urgent_pointer'] = str(tcp.urgptr)
        
        # TCP payload 长度
        tcp_payload_len = len(tcp.payload) if tcp.payload else 0
        features['l4_payload_len'] = str(tcp_payload_len)
        features['protocol'] = 'TCP'
    
    # UDP 层特征
    elif UDP in pkt:
        udp = pkt[UDP]
        features['udp.srcport'] = str(udp.sport)
        features['udp.dstport'] = str(udp.dport)
        features['udp.length'] = str(udp.len)
        features['udp.checksum'] = str(udp.chksum)
        
        # UDP payload 长度
        udp_payload_len = len(udp.payload) if udp.payload else 0
        features['l4_payload_len'] = str(udp_payload_len)
        features['protocol'] = 'UDP'
    
    # TLS 特征（可选）
    features['is_tls'] = '1' if TLS in pkt else '0'
    
    return features


def is_tls_packet(pkt):
    """检查是否是 TLS 包"""
    if TLS in pkt:
        return True
    
    # 检查常见 TLS 端口 + TCP payload 以 TLS 记录头开始
    if TCP in pkt:
        tcp = pkt[TCP]
        if tcp.sport == 443 or tcp.dport == 443:
            if Raw in pkt:
                payload = bytes(pkt[Raw])
                # TLS 记录头：Content Type (1 byte) + Version (2 bytes) + Length (2 bytes)
                if len(payload) >= 5:
                    content_type = payload[0]
                    # TLS content types: 20-23, 255
                    if content_type in [20, 21, 22, 23, 255]:
                        return True
    return False


def is_https_packet(pkt):
    """检查是否是 HTTPS 包（端口 443 的 TLS）"""
    if TCP in pkt:
        tcp = pkt[TCP]
        if tcp.sport == 443 or tcp.dport == 443:
            return is_tls_packet(pkt)
    return False


def should_include_packet(pkt, protocol_filter):
    """根据过滤器决定是否包含该包"""
    # 首先必须有 IP 层
    if IP not in pkt:
        return False
    
    # 必须是 TCP 或 UDP
    if TCP not in pkt and UDP not in pkt:
        return False
    
    if protocol_filter == 'all':
        return True
    elif protocol_filter == 'tls':
        return is_tls_packet(pkt)
    elif protocol_filter == 'https':
        return is_https_packet(pkt)
    elif protocol_filter == 'tcp':
        return TCP in pkt
    elif protocol_filter == 'udp':
        return UDP in pkt
    else:
        # 自定义过滤：简单的端口过滤
        # 格式: "port:443" 或 "port:443,8443"
        if protocol_filter.startswith('port:'):
            ports = [int(p) for p in protocol_filter[5:].split(',')]
            if TCP in pkt:
                return pkt[TCP].sport in ports or pkt[TCP].dport in ports
            elif UDP in pkt:
                return pkt[UDP].sport in ports or pkt[UDP].dport in ports
            return False
        return True


# 定义输出字段
OUTPUT_FIELDS = [
    'frame.time_epoch', 'frame.time_relative', 'frame.number', 'frame.len',
    'ip.version', 'ip.hdr_len', 'ip.dsfield', 'ip.dsfield.dscp', 'ip.dsfield.ecn',
    'ip.len', 'ip.id', 'ip.flags', 'ip.flags.df', 'ip.flags.mf',
    'ip.frag_offset', 'ip.ttl', 'ip.proto', 'ip.checksum',
    'ip.src', 'ip.dst',
    'tcp.srcport', 'tcp.dstport', 'tcp.seq', 'tcp.ack', 'tcp.hdr_len',
    'tcp.flags', 'tcp.flags.syn', 'tcp.flags.ack', 'tcp.flags.fin',
    'tcp.flags.reset', 'tcp.flags.push', 'tcp.flags.urg',
    'tcp.window_size', 'tcp.checksum', 'tcp.urgent_pointer',
    'udp.srcport', 'udp.dstport', 'udp.length', 'udp.checksum',
    'l4_payload_len', 'protocol', 'is_tls', 'direction'
]


def extract_flows_scapy(pcap_file, output_dir, protocol_filter='all',
                        max_open_files=500, report_interval=100000):
    """
    使用 Scapy 流式读取 pcap 文件，提取双向流特征。
    
    :param pcap_file: pcap 文件路径
    :param output_dir: 输出目录
    :param protocol_filter: 协议过滤器 (all, tls, https, tcp, udp, port:443)
    :param max_open_files: 最大同时打开的文件数
    :param report_interval: 进度报告间隔（每多少包报告一次）
    """
    if not os.path.exists(pcap_file):
        print(f"Error: File not found: {pcap_file}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    file_size = os.path.getsize(pcap_file)
    print(f"{'='*60}")
    print(f"Input file: {pcap_file}")
    print(f"File size: {file_size / (1024**3):.2f} GB")
    print(f"Output dir: {output_dir}")
    print(f"Protocol filter: {protocol_filter}")
    print(f"Max open files: {max_open_files}")
    print(f"{'='*60}")
    
    # 初始化文件管理器
    file_manager = LRUFileManager(output_dir, OUTPUT_FIELDS, max_open_files)
    
    total_packets = 0
    included_packets = 0
    skipped_packets = 0
    first_timestamp = None
    start_time = time.time()
    last_report_time = start_time
    
    try:
        # 使用 PcapReader 流式读取
        with PcapReader(pcap_file) as pcap_reader:
            for pkt in pcap_reader:
                total_packets += 1
                
                # 记录第一个包的时间戳
                if first_timestamp is None:
                    first_timestamp = float(pkt.time)
                
                # 应用过滤器
                if not should_include_packet(pkt, protocol_filter):
                    skipped_packets += 1
                    if total_packets % report_interval == 0:
                        _print_progress(total_packets, included_packets, skipped_packets,
                                       file_manager, start_time, last_report_time)
                        last_report_time = time.time()
                    continue
                
                # 提取特征
                try:
                    features = extract_packet_features(pkt, total_packets, first_timestamp)
                except Exception as e:
                    skipped_packets += 1
                    continue
                
                # 获取源/目的信息
                if 'ip.src' not in features or 'ip.dst' not in features:
                    skipped_packets += 1
                    continue
                
                if TCP in pkt and 'tcp.srcport' in features:
                    src_ip = features['ip.src']
                    dst_ip = features['ip.dst']
                    src_port = features['tcp.srcport']
                    dst_port = features['tcp.dstport']
                elif UDP in pkt and 'udp.srcport' in features:
                    src_ip = features['ip.src']
                    dst_ip = features['ip.dst']
                    src_port = features['udp.srcport']
                    dst_port = features['udp.dstport']
                else:
                    skipped_packets += 1
                    continue
                
                # 准备写入的数据（填充缺失字段）
                row_data = {field: features.get(field, '[PAD]') for field in OUTPUT_FIELDS}
                
                # 写入文件
                file_manager.write_packet(src_ip, src_port, dst_ip, dst_port, row_data)
                included_packets += 1
                
                # 进度报告
                if total_packets % report_interval == 0:
                    _print_progress(total_packets, included_packets, skipped_packets,
                                   file_manager, start_time, last_report_time)
                    last_report_time = time.time()
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user!")
    finally:
        file_manager.close_all()
    
    # 最终统计
    elapsed = time.time() - start_time
    stats = file_manager.get_stats()
    
    print(f"\n{'='*60}")
    print(f"Extraction complete!")
    print(f"Total packets read: {total_packets:,}")
    print(f"Packets included: {included_packets:,}")
    print(f"Packets skipped: {skipped_packets:,}")
    print(f"Total flows: {stats['total_flows']:,}")
    print(f"Time elapsed: {elapsed:.1f}s")
    print(f"Speed: {total_packets / elapsed:.0f} pkt/s")
    print(f"Output dir: {output_dir}")
    print(f"{'='*60}")


def _print_progress(total, included, skipped, file_manager, start_time, last_report_time):
    """打印进度信息"""
    elapsed = time.time() - start_time
    interval_time = time.time() - last_report_time
    stats = file_manager.get_stats()
    
    speed = total / elapsed if elapsed > 0 else 0
    print(f"[{elapsed:6.1f}s] Packets: {total:>10,} | "
          f"Included: {included:>10,} | "
          f"Flows: {stats['total_flows']:>8,} | "
          f"Open files: {stats['open_files']:>4} | "
          f"Speed: {speed:>8,.0f} pkt/s")


def process_directory(input_dir, output_root, protocol_filter='all',
                      max_open_files=500, report_interval=100000):
    """处理目录下所有 pcap 文件"""
    import glob
    
    patterns = ['**/*.pcap', '**/*.pcapng']
    pcap_files = []
    for pattern in patterns:
        pcap_files.extend(glob.glob(os.path.join(input_dir, pattern), recursive=True))
    
    print(f"Found {len(pcap_files)} pcap files")
    
    for pcap_file in pcap_files:
        relative_path = os.path.relpath(pcap_file, input_dir)
        output_dir_name = os.path.splitext(relative_path)[0]
        label = output_dir_name.split(os.sep)[0]
        output_dir = os.path.join(output_root, label)
        
        print(f"\n{'#'*60}")
        print(f"Processing: {pcap_file}")
        print(f"{'#'*60}")
        
        extract_flows_scapy(
            pcap_file, output_dir, protocol_filter,
            max_open_files, report_interval
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Extract bidirectional flow features using Scapy (true streaming)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 提取所有 TCP/UDP 流量
  python %(prog)s -i large.pcap -o ./output
  
  # 只提取 TLS 流量
  python %(prog)s -i large.pcap -o ./output -f tls
  
  # 只提取 HTTPS 流量（端口 443 的 TLS）
  python %(prog)s -i large.pcap -o ./output -f https
  
  # 只提取特定端口
  python %(prog)s -i large.pcap -o ./output -f port:443,8443
  
  # 处理整个目录
  python %(prog)s -i ./pcap_dir -o ./output -f tls
        """
    )
    
    parser.add_argument('-i', '--input', required=True,
                        help='Input pcap file or directory')
    parser.add_argument('-o', '--output', required=True,
                        help='Output directory')
    parser.add_argument('-f', '--filter', default='all',
                        help='Protocol filter: all, tls, https, tcp, udp, port:443 (default: all)')
    parser.add_argument('-m', '--max-files', type=int, default=500,
                        help='Max open file handles (default: 500)')
    parser.add_argument('-r', '--report-interval', type=int, default=100000,
                        help='Progress report interval (default: 100000)')
    
    args = parser.parse_args()
    
    if os.path.isfile(args.input):
        extract_flows_scapy(
            args.input, args.output, args.filter,
            args.max_files, args.report_interval
        )
    else:
        process_directory(
            args.input, args.output, args.filter,
            args.max_files, args.report_interval
        )