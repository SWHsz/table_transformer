import subprocess
import pandas as pd
import os
from collections import defaultdict
import ipaddress
import glob
import concurrent.futures
import threading
from time import sleep
def ip_to_int(ip_str):
    """将IP地址字符串转换为整数表示"""
    #no nan
    if pd.isna(ip_str):
        print("IP address is NaN")
        return '0'
    try:
        ip_str = ip_str.strip().split(',')[0].strip()  # 处理可能的逗号分隔和空格
        ip = ipaddress.ip_address(ip_str)
        return str(int(ip))
    except Exception:
        raise ValueError(f"Invalid IP address: {ip_str}")

def extract_bidirectional_flow_features(pcap_file, output_dir="flows"):
    # print(f"Processing file: {pcap_file}")
    # if pcap_file != "/root/table_transformer/dataset/iscxvpn2016/pcap/vpn_voipbuster1b.pcap":
    #     return
    """
    使用 tshark 从 pcap/pcapng 文件中提取双向流特征，按流保存为 CSV 文件。

    :param pcap_file: 输入的 pcap/pcapng 文件路径
    :param output_dir: 输出目录，用于存储每个流的 CSV 文件
    """
    # 检查文件是否存在
    if not os.path.exists(pcap_file):
        print(f"Error: The file {pcap_file} does not exist!")
        return

    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # tshark 命令提取流特征
    fields = ["frame.encap_type", "frame.time_epoch", "frame.time_delta",
                  "frame.time_relative", "frame.number", "frame.len", "frame.marked", 
                  "ip.version", "ip.hdr_len", "ip.dsfield", "ip.dsfield.dscp", "ip.dsfield.ecn", "ip.len", "ip.id",
                  "ip.flags", "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto",
                  "ip.checksum", "ip.checksum.status", "ip.src", "ip.dst", "tcp.srcport", "tcp.dstport", "tcp.stream",
                  "tcp.len", "tcp.seq", "tcp.nxtseq", "tcp.ack", "tcp.hdr_len", "tcp.flags",
                  "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack",
                  "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
                  "tcp.window_size", "tcp.window_size_scalefactor", "tcp.checksum", "tcp.checksum.status", "tcp.urgent_pointer",
                  "tcp.time_relative", "tcp.time_delta", "tcp.analysis.bytes_in_flight", "tcp.analysis.push_bytes_sent", "tcp.segment",
                  "tcp.segment.count", "tcp.reassembled.length", "udp.srcport", "udp.dstport", "udp.length",
                  "udp.checksum", "udp.checksum.status", "udp.stream", "data.len"]
    extract_str = " -e " + " -e ".join(fields) + " "
    excluded_protocols = {
        'network_management_protocols': ['icmp', 'icmpv6', 'dhcp', 'dhcpv6', 'igmp', 'snmp', 'arp', 'cops'],
        'nat_protocols': ['nat-pmp', 'rsip'],
        'route_management_protocols': ['db-lsp', 'db-lsp-disc', 'pathport', 'stp', 'bfd_echo', 'bgp', 'ecmp'],
        'service_management_protocols': ['ssdp', 'lldp', 'srvloc', 'ipxsap', 'opa', 'cbsp'],
        'link-local_protocols': ['llmnr', 'nbns', 'mdns', 'lsd'],
        'link_management_protocols': ['llc'],
        'distributed_protocols': ['thrift', 'dcerpc', 'rmi'],
        'real_time_protocols': ['rtcp', 'stun'],
        'remote_access_protocols': ['vnc', 'x11', 'msnms'],
        'network_time_protocols': ['ntp'],
        'security_protocols': ['ocsp', 'pkix-cert', 'egd', 'chargen', 'tpm', 'knet'],
        'industrial_protocols': ['r-goose', 'dcp-pft', 'dcp-af', 'nxp_802154_sniffer', 'enip', 'c1222', 'ax4000'],
        'file_protocols': ['lanman', 'bjnp', 'spoolss', 'ndps', 'laplink', 'bzr', 'cvspserver'],
        'quake_protocols': ['quake', 'quake2', 'quake3', 'quakeworld'],
        'iot_management_protocols': ['bat.vis', 'tplink-smarthome', 'coap','mqtt'],
        'mobile_protocols': ['gsm_ipa'],
        'database_protocols': ['tds']
    }
    rule = ""
    for types in excluded_protocols:
        for proto in excluded_protocols[types]:
            rule += "not " + proto + " and "
    filter_expr = rule[:-5]  # 去掉最后的 ' and '
    tmp_path = f"./tshark_temp_output_{os.getpid()}_{threading.get_ident()}.txt"

    tshark_cmd = "tshark -r " + pcap_file + extract_str + "-T fields -Y \"" + filter_expr + " and (tcp or udp)\" > " + tmp_path


    subprocess.run(tshark_cmd, shell=True, check=True)
    while not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
        print(f"Waiting for {tmp_path} to be written...")
        sleep(1)
    # 读取 tshark 输出的临时文件
    df = pd.read_csv(tmp_path, sep="\t", header=None, names=fields, dtype=str)
    df_length = len(df)
    os.remove(tmp_path)
    # 按双向流分组
    flow_dict = defaultdict(list)
    for index, row in df.iterrows():
        if pd.isna(row['tcp.srcport']) and pd.isna(row['udp.srcport']):
            print("Skipping non TCP/UDP packet")
            continue  # 忽略非 TCP/UDP 包
        if pd.isna(row['ip.src']) or pd.isna(row['ip.dst']):
            print("Skipping packet with NaN IP address")
            continue  # 忽略 IP 地址为 NaN 的包
        src_ip = row['ip.src']
        dst_ip = row['ip.dst']
        # ip->int
        row['ip.src'] = ip_to_int(src_ip)
        row['ip.dst'] = ip_to_int(dst_ip)
        src_port = row['tcp.srcport'] if not pd.isna(row['tcp.srcport']) else row['udp.srcport']
        dst_port = row['tcp.dstport'] if not pd.isna(row['tcp.dstport']) else row['udp.dstport']
        flow_key_fwd = (row['ip.src'], src_port, row['ip.dst'], dst_port)
        flow_key_rev = (row['ip.dst'], dst_port, row['ip.src'], src_port)
        row['l4_payload_len'] = row['tcp.len'] if not pd.isna(row['tcp.len']) else row['udp.length']
        if pd.isna(row['l4_payload_len']):
            row['l4_payload_len'] = '0'
        # 去除tcp.len和udp.length列
        row = row.drop(labels=['tcp.len', 'udp.length'])
        if flow_key_rev in flow_dict:
            row["direction"] = "0"
            flow_dict[flow_key_rev].append(row)
        else:
            row["direction"] = "1"
            flow_dict[flow_key_fwd].append(row)
        for k, v in row.items():
            if pd.isna(v):
                row[k] = '[PAD]'
    
    # 保存每个流为单独的 CSV 文件
    for flow_key, packets in flow_dict.items():
        flow_df = pd.DataFrame(packets)
        src_ip, src_port, dst_ip, dst_port = flow_key
        flow_filename = f"{src_ip}_{src_port}_to_{dst_ip}_{dst_port}.csv"
        flow_path = os.path.join(output_dir, flow_filename)
        flow_df.to_csv(flow_path, index=False)
    print(f"Extracted {len(flow_dict)} bidirectional flows to directory: {output_dir} from file: {pcap_file} (total packets: {df_length})")

def process_all_pcap_files(input_dir, output_root_dir):
    """
    遍历指定目录及其子目录下的所有 pcap 文件，并为每个文件创建输出目录。
    如果输出目录中已经存在文件，则跳过该 pcap。
    """
    # 使用 glob 模式递归查找所有 pcap 文件
    pcap_files = glob.glob(os.path.join(input_dir, '**', '*.pcap'), recursive=True)
    
    # 使用 ThreadPoolExecutor 并行处理
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = []
        for pcap_file in pcap_files:
            # 获取相对路径
            relative_path = os.path.relpath(pcap_file, input_dir)
            # 获取 pcap 文件名及其父目录
            output_dir_name = os.path.splitext(relative_path)[0]
            print(f"Processing {pcap_file}, output dir name: {output_dir_name}")
            label = output_dir_name.split(os.sep)[0]  # 假设第一级目录是标签
            output_dir = os.path.join(output_root_dir, os.path.dirname(label))
            
            output_dir = output_dir  + label
            # print(f"Output dir: {output_dir}")  
            # exit(0)
            # 如果输出目录存在并且有 CSV 文件 → 跳过
            # if os.path.exists(output_dir):
            #     existing_csv = glob.glob(os.path.join(output_dir, "*.csv"))
            #     if len(existing_csv) > 0:
            #         print(f"[SKIP] {pcap_file} → 输出目录已存在且有 {len(existing_csv)} 个 CSV 文件，跳过。")
            #         continue

            # 目录不存在就创建
            os.makedirs(output_dir, exist_ok=True)

            futures.append(executor.submit(extract_bidirectional_flow_features,
                                           pcap_file, output_dir))

        # 等待所有任务完成
        for future in concurrent.futures.as_completed(futures):
            future.result()


if __name__ == "__main__":
    dataset_name = "ustctfc2016"
    input_dir = "/root/table_transformer/dataset/tls120/pcap"  # pcap 文件所在的目录
    output_root_dir = "/root/table_transformer/dataset/tls120/matrix"  # 输出根目录

    process_all_pcap_files(input_dir, output_root_dir)
