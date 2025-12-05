import os

# ==========================
# 1. 数据集配置
# ==========================
class DatasetConfig:
    # 根目录，存放 pcap 和 matrix
    dataset_name = ["iscxvpn2016", "ustctfc2016"]
    dataset_name = dataset_name[1]  # 选择数据集
    ROOT_DIR = f"/root/table_transformer/dataset/{dataset_name}"
    print(f"Using dataset: {dataset_name}")
    # 数据目录
    MATRIX_DIR = os.path.join(ROOT_DIR, "matrix")
    
    # 每个流采样的前 x、后 z 和中间 y 包数量
    X = 100  # 前 x 个包
    Y = 0  # 中间 y 个包
    Z = 0  # 后 z 个包
    
    # 特征列配置
    FEATURE_COLUMNS = [
"frame.encap_type", "frame.time_epoch", "frame.time_delta",
                  "frame.time_relative", "frame.number", "frame.len", "frame.marked", 
                  "ip.version", "ip.hdr_len", "ip.dsfield", "ip.dsfield.dscp", "ip.dsfield.ecn", "ip.len", "ip.id",
                  "ip.flags", "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto",
                  "ip.checksum", "ip.checksum.status",  "tcp.stream",
                  "tcp.len", "tcp.seq", "tcp.nxtseq", "tcp.ack", "tcp.hdr_len", "tcp.flags",
                  "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack",
                  "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
                  "tcp.window_size", "tcp.window_size_scalefactor", "tcp.checksum", "tcp.checksum.status", "tcp.urgent_pointer",
                  "tcp.time_relative", "tcp.time_delta", "tcp.analysis.bytes_in_flight", "tcp.analysis.push_bytes_sent", "tcp.segment",
                  "tcp.segment.count", "tcp.reassembled.length",  "udp.length",
                  "udp.checksum", "udp.checksum.status", "udp.stream", "l4_payload_len",
        "direction",
    ]
    if dataset_name == "iscxvpn2016":
        APP_LABEL_MAP = {
            "aim": 0,
            "email": 1,
            "facebook": 2,
            "sftp": 3,
            "gmail": 4,
            "hangout": 5,
            "icq": 6,
            "netflix": 7,
            "scp": 8,
            "ftp": 9,
            "skype": 10,
            "spotify": 11,
            "vimeo": 12,
            "torrent": 13,
            "voipbuster": 14,
            "youtube": 15,

        }
        # 标签映射：根据子目录名来生成应用类型标签
        APP_TYPE_BY_DIR = {}
        data_path = os.path.join(ROOT_DIR, "pcap")
        for app_type in os.listdir(data_path):
            if "pcap" in app_type and "pcapng" not in app_type:
                for label_name in APP_LABEL_MAP.keys():
                    if label_name in app_type.lower():
                        APP_TYPE_BY_DIR[app_type[:-5]] = label_name
                        break
    # print(APP_TYPE_BY_DIR)
#     BitTorrent.pcap  FTP.pcap    Htbot.pcap   Neris.pcap    Shifu.pcap  SMB-2.pcap  Weibo-1.pcap  Weibo-4.pcap
# Cridex.pcap      Geodo.pcap  Miuref.pcap  Nsis-ay.pcap  Skype.pcap  Tinba.pcap  Weibo-2.pcap  WorldOfWarcraft.pcap
# Facetime.pcap    Gmail.pcap  MySQL.pcap   Outlook.pcap  SMB-1.pcap  Virut.pcap  Weibo-3.pcap  Zeus.pcap
    if dataset_name == "ustctfc2016":
        APP_LABEL_MAP = {
            "BitTorrent": 0,
            "Cridex": 1,
            "Facetime": 2,
            "FTP": 3,
            "Geodo": 4,
            "Gmail": 5,
            "Htbot": 6,
            "Miuref": 7,
            "MySQL": 8,
            "Neris": 9,
            "Nsis-ay": 10,
            "Outlook": 11,
            "Shifu": 12,
            "Skype": 13,
            "SMB": 14,
            "Tinba": 15,
            "Virut": 16,
            "WorldOfWarcraft": 17,
            "Weibo": 18,
            "Zeus": 19,
        }
        # 标签映射：根据子目录名来生成应用类型标签
        APP_TYPE_BY_DIR = {}
        data_path = os.path.join(ROOT_DIR, "pcap")
        for app_type in os.listdir(data_path):
            if "pcap" in app_type and "pcapng" not in app_type:
                for label_name in APP_LABEL_MAP.keys():
                    if label_name.lower() in app_type.lower():
                        APP_TYPE_BY_DIR[app_type[:-5]] = label_name
                        break


    # 应用类型 -> 整数标签
    # ['aim', 'email', 'facebook', 'sftp', 'gmail', 'hangout', 'icq', 'netflix', 'scp', 'ftp', 'skype', 'spotify', 'vimeo', 'torrent', 'voipbuster', 'youtube']
    


# ==========================
# 2. 训练配置
# ==========================
class TrainingConfig:
    # 任务
    TASK = "cls"  # 'cls' 或 'mvm'
    # 批量大小
    BATCH_SIZE = 16

    # 数据加载的工作线程数
    NUM_WORKERS = 8
    
    # 学习率
    LEARNING_RATE = 5e-5
    
    # 训练轮数
    EPOCHS = 2000
    
    # 是否使用 CUDA（GPU）
    USE_CUDA = True
    
    # 随机种子（确保结果可复现）
    SEED = 999
    
    # 日志输出路径
    LOG_DIR = "logs"
    
    # 每多少轮保存一次模型
    SAVE_INTERVAL = 100  # 每个 epoch 保存一次模型


# ==========================
# 3. 模型配置
# ==========================
class ModelConfig:
    # 输入特征数量
    NUM_FEATURES = len(DatasetConfig.FEATURE_COLUMNS)
    
    # 模型隐藏维度（Transformer）
    D_MODEL = 384  # 你可以根据需要调整
    
    # Transformer 参数
    N_HEAD = 8  # self-attention 头数
    N_LAYERS = 4  # Transformer 层数
    
    # 类别数（应用类型的数量）
    NUM_CLASSES = len(DatasetConfig.APP_LABEL_MAP)


# ==========================
# 4. 其他配置
# ==========================
class MiscellaneousConfig:
    # 随机种子（确保训练稳定性）
    SEED = 999

    # 输出模型保存路径
    MODEL_SAVE_PATH = "saved_models"

    # 是否打印详细日志
    VERBOSE = True

    # 是否保存训练日志和模型
    SAVE_MODEL = True
    SAVE_LOGS = True

class PretrainConfig:
    MVM_EPOCHS = 5           # 预训练跑 20 个 epoch（先试 10~20）
    MVM_MASK_RATIO = 0.15     # 每个样本随机 mask 15% 的时间步
    # MVM_LOSS_FEATURE_IDX = [0, 1, 2, 3]   # 举例：只在这几列上做 MVM loss
    USE_FEATURE_NORM = True   # 是否使用特征标准化
    MVM_FEATURES = [
"frame.time_delta",
                  "frame.time_relative", "frame.len", 
                  "ip.hdr_len", "ip.len", 
                  "ip.flags", "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto",
                  "ip.checksum.status",  
                  "tcp.seq", "tcp.nxtseq", "tcp.ack", "tcp.hdr_len",
                  "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack",
                  "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
                  "tcp.checksum.status", "tcp.window_size_scalefactor",
                  "tcp.window_size",
                  "tcp.time_relative", "tcp.time_delta", "tcp.reassembled.length",  
                  "udp.checksum.status",  "l4_payload_len",
        "direction",
    ]
    MVM_FEATURE_IDX = [DatasetConfig.FEATURE_COLUMNS.index(n) for n in MVM_FEATURES if n in DatasetConfig.FEATURE_COLUMNS]


# ==========================
# 5. 配置整合
# ==========================
class Config:
    # 数据集配置
    dataset = DatasetConfig
    pretrain = PretrainConfig
    # 训练配置
    training = TrainingConfig

    # 模型配置
    model = ModelConfig

    # 其他配置
    miscellaneous = MiscellaneousConfig