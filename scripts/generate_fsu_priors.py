"""
FSU Prior 生成脚本

为 Flow Semantic Unit (FSU) 字段生成语言模型先验嵌入。
使用 SentenceTransformer 对字段描述进行编码，生成语义嵌入向量。
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 自动检测项目根目录并添加到路径
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import Config


FSU_DESCRIPTIONS = {
    "frame.encap_type": "Link-layer encapsulation type recorded by the packet capture stack, indicating the framing technology used to carry the packet.",
    "frame.time_epoch": "Absolute packet timestamp in Unix epoch seconds, useful for aligning traffic events with wall-clock time and external logs.",
    "frame.time_delta": "Inter-arrival time between consecutive packets in seconds, reflecting flow timing patterns, burstiness, and pacing behavior.",
    "frame.time_relative": "Packet timestamp relative to the beginning of the trace or flow, describing local temporal progression within the connection.",
    "frame.number": "Sequential packet index in the capture file, preserving packet ordering and helping identify trace-local position effects.",
    "frame.len": "Captured packet length in bytes, representing overall packet size and informing traffic volume and payload size distributions.",
    "frame.marked": "Marker flag from the capture environment indicating whether the frame was specially tagged or highlighted during analysis.",
    "ip.version": "Internet Protocol version number, typically IPv4 or IPv6, distinguishing the network-layer header format used by the packet.",
    "ip.hdr_len": "IP header length in bytes or words, reflecting the presence of options and affecting how transport-layer offsets are interpreted.",
    "ip.dsfield": "Differentiated Services field combining DSCP and ECN bits, encoding packet handling preferences and congestion-related signals.",
    "ip.dsfield.dscp": "Differentiated Services Code Point value used for quality-of-service classification and traffic prioritization in the network.",
    "ip.dsfield.ecn": "Explicit Congestion Notification bits indicating whether endpoints and routers support and signal network congestion without dropping packets.",
    "ip.len": "Total IP packet length, including header and payload, capturing network-layer size characteristics of the transmitted traffic.",
    "ip.id": "IP identification field used for fragmentation and reassembly, sometimes exposing host stack behavior and implementation fingerprints.",
    "ip.flags": "Combined IP fragmentation flags summarizing reserved, don't-fragment, and more-fragments bits for packet handling semantics.",
    "ip.flags.rb": "Reserved IP flag bit, usually unset in normal traffic, potentially useful for anomaly detection or stack fingerprinting.",
    "ip.flags.df": "Don't Fragment flag indicating whether routers may fragment the packet, often informative about path MTU and sender behavior.",
    "ip.flags.mf": "More Fragments flag showing whether additional IP fragments follow, relevant for fragmentation analysis and reassembly patterns.",
    "ip.frag_offset": "Fragment offset position within the original datagram, describing where this fragment belongs in reconstructed payload order.",
    "ip.ttl": "Time To Live field decremented at each router hop, providing a proxy for path length and operating system fingerprint information.",
    "ip.proto": "Transport protocol identifier carried by IP, such as TCP or UDP, defining the next protocol header and communication semantics.",
    "ip.checksum": "IPv4 header checksum used for header integrity verification, sometimes reflecting checksum offload or capture artifacts.",
    "ip.checksum.status": "Parser-derived status of the IP checksum validation, helping separate valid traffic, malformed packets, and offload effects.",
    "tcp.stream": "Conversation or stream index assigned by the analyzer to packets belonging to the same TCP session.",
    "tcp.len": "TCP payload length in bytes, showing how much application data is carried after removing TCP headers.",
    "tcp.seq": "TCP sequence number marking the byte position of this segment in the sender byte stream, central to flow ordering analysis.",
    "tcp.nxtseq": "Next expected sequence number after this segment, useful for inferring segment size and retransmission behavior.",
    "tcp.ack": "TCP acknowledgment number indicating the next byte expected from the peer, capturing feedback and bidirectional flow dynamics.",
    "tcp.hdr_len": "TCP header length, reflecting the presence of TCP options such as timestamps, window scaling, or selective acknowledgment.",
    "tcp.flags": "Combined TCP control flags summarizing connection setup, teardown, acknowledgment, and exceptional transport events.",
    "tcp.flags.res": "Reserved TCP flag bits, typically zero in benign traffic, potentially informative for anomalies or unusual implementations.",
    "tcp.flags.cwr": "Congestion Window Reduced flag used with ECN to acknowledge congestion handling at the transport layer.",
    "tcp.flags.urg": "Urgent flag indicating that urgent pointer semantics are active, rarely used in common web traffic but still protocol-defined.",
    "tcp.flags.ack": "Acknowledgment flag showing that the acknowledgment field is valid, present in most established TCP traffic.",
    "tcp.flags.push": "Push flag requesting prompt delivery of buffered data to the receiving application, often related to interactive transfers.",
    "tcp.flags.reset": "Reset flag immediately aborting a TCP connection, informative for failures, rejection behavior, or scanning activity.",
    "tcp.flags.syn": "SYN flag used to initiate a TCP connection during the three-way handshake and characterize session establishment.",
    "tcp.flags.fin": "FIN flag signaling graceful termination of a TCP connection and helping identify teardown behavior.",
    "tcp.window_size": "TCP advertised receive window in bytes, representing available buffer space and the receiver side of flow control.",
    "tcp.window_size_scalefactor": "TCP window scale option factor that expands the advertised receive window and reflects negotiated transport capabilities.",
    "tcp.checksum": "TCP checksum covering header and payload integrity, sometimes affected by checksum offload in packet captures.",
    "tcp.checksum.status": "Parser-derived TCP checksum validation status, useful for distinguishing valid traffic from malformed or offloaded packets.",
    "tcp.urgent_pointer": "Urgent pointer offset used when the URG flag is set, indicating the end of urgent data in the stream.",
    "tcp.time_relative": "TCP packet timestamp relative to the start of the TCP stream, describing transport-level temporal evolution.",
    "tcp.time_delta": "Inter-arrival time between TCP packets within the stream, capturing pacing, burstiness, and retransmission timing effects.",
    "tcp.analysis.bytes_in_flight": "Analyzer estimate of unacknowledged bytes in flight, reflecting sender load, congestion state, and pipeline occupancy.",
    "tcp.analysis.push_bytes_sent": "Analyzer-derived count of bytes sent with PSH semantics, indicative of interactive or application-driven flush behavior.",
    "tcp.segment": "Segment sequence index or identifier assigned by the analyzer, representing transport-level message segmentation structure.",
    "tcp.segment.count": "Number of related TCP segments in a grouped unit or reassembly context, describing fragmentation and segmentation patterns.",
    "tcp.reassembled.length": "Length of reconstructed higher-level payload from TCP reassembly, useful for understanding application message sizes.",
    "udp.length": "UDP datagram length including header and payload, representing the size of connectionless transport messages.",
    "udp.checksum": "UDP checksum for transport integrity verification, sometimes disabled in IPv4 or affected by checksum offload.",
    "udp.checksum.status": "Parser-derived UDP checksum validation result, helping identify malformed packets and capture-side offload artifacts.",
    "udp.stream": "Conversation or stream index assigned by the analyzer for packets that belong to the same UDP flow context.",
    "l4_payload_len": "Application payload length after removing transport headers, capturing actual upper-layer content size.",
    "direction": "Packet direction indicator relative to the monitored flow, distinguishing inbound and outbound traffic behavior.",
}


def get_ordered_fsu_names():
    fsu_names = list(Config.dataset.FEATURE_COLUMNS)
    missing = [name for name in fsu_names if name not in FSU_DESCRIPTIONS]
    extra = [name for name in FSU_DESCRIPTIONS if name not in fsu_names]
    if missing or extra:
        raise ValueError(
            f"Description coverage mismatch. Missing={missing}, Extra={extra}"
        )
    return fsu_names


def encode_fsu_descriptions(model_name: str):
    fsu_names = get_ordered_fsu_names()
    texts = [FSU_DESCRIPTIONS[name] for name in fsu_names]
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_tensor=True)
    return fsu_names, embeddings


def save_prior_file(fsu_names, embeddings, output_path: str, model_name: str):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            "fsu_names": fsu_names,
            "embeddings": embeddings.cpu(),
            "source_dim": int(embeddings.shape[1]),
            "model_name": model_name,
        },
        output_path,
    )


def save_similarity_heatmap(fsu_names, embeddings, heatmap_path: str):
    heatmap_dir = os.path.dirname(heatmap_path)
    if heatmap_dir:
        os.makedirs(heatmap_dir, exist_ok=True)
    sim = cosine_similarity(embeddings.cpu().numpy())
    plt.figure(figsize=(18, 15))
    sns.heatmap(
        sim,
        cmap="viridis",
        xticklabels=fsu_names,
        yticklabels=fsu_names,
        square=True,
    )
    plt.title("FSU Prior Cosine Similarity")
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=200, bbox_inches="tight")
    plt.close()


def get_default_paths():
    """获取默认的输出路径"""
    project_root = Path(__file__).resolve().parent.parent
    default_output = project_root / "saved_models" / "fsu_priors" / "all-MiniLM-L6-v2.pt"
    default_heatmap = project_root / "saved_models" / "fsu_priors" / "all-MiniLM-L6-v2_similarity.png"
    return str(default_output), str(default_heatmap)


def main():
    default_output, default_heatmap = get_default_paths()
    
    parser = argparse.ArgumentParser(description="Generate language-model priors for FSU field types.")
    parser.add_argument(
        "--model-name",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument(
        "--output-path",
        default=default_output,
        help="Path to save the encoded FSU priors.",
    )
    parser.add_argument(
        "--heatmap-path",
        default=default_heatmap,
        help="Path to save the cosine similarity heatmap.",
    )
    args = parser.parse_args()

    fsu_names, embeddings = encode_fsu_descriptions(args.model_name)
    save_prior_file(fsu_names, embeddings, args.output_path, args.model_name)
    save_similarity_heatmap(fsu_names, embeddings, args.heatmap_path)

    print(f"[INFO] Saved FSU priors to {args.output_path}")
    print(f"[INFO] Saved similarity heatmap to {args.heatmap_path}")
    print(f"[INFO] Number of FSU types: {len(fsu_names)}")
    print(f"[INFO] Source embedding dim: {embeddings.shape[1]}")


if __name__ == "__main__":
    main()
