import os

# ==========================
# 1. 数据集配置
# ==========================
class DatasetConfig:
    # 根目录，存放 pcap 和 matrix
    dataset_name = ["iscxvpn2016", "mawi", 'tls120', 'ustctfc2016', 'ciper']
    dataset_name = dataset_name[4]  # 选择数据集
    ROOT_DIR = f"/root/table_transformer/dataset/{dataset_name}"
    print(f"Using dataset: {dataset_name}")
    # 数据目录
    MATRIX_DIR = os.path.join(ROOT_DIR, "matrix")
    
    # 每个流采样的前 x、后 z 和中间 y 包数量
    X = 100  # 前 x 个包
    Y = 0  # 中间 y 个包
    Z = 0  # 后 z 个包
    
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
        APP_TYPE_BY_DIR = {}
        data_path = os.path.join(ROOT_DIR, "pcap")
        for app_type in os.listdir(data_path):
            if "pcap" in app_type and "pcapng" not in app_type:
                for label_name in APP_LABEL_MAP.keys():
                    if label_name in app_type.lower():
                        APP_TYPE_BY_DIR[app_type[:-5]] = label_name
                        break
    if dataset_name == "tls120":
        APP_LABEL_MAP = {
           '163.com': 0, '51.la': 1, '51cto.com': 2, 'acm.org': 3, 'adobe.com': 4, 'alibaba.com': 5, 'alicdn.com': 6, 'alipay.com': 7, 'amap.com': 8, 'amazonaws.com': 9, 'ampproject.org': 10, 'apple.com': 11, 'arxiv.org': 12, 'asus.com': 13, 'atlassian.net': 14, 'azureedge.net': 15, 'baidu.com': 16, 'bilibili.com': 17, 'biligame.com': 18, 'booking.com': 19, 'chia.net': 20, 'chinatax.gov.cn': 21, 'cisco.com': 22, 'cloudflare.com': 23, 'cloudfront.net': 24, 'cnblogs.com': 25, 'codepen.io': 26, 'crazyegg.com': 27, 'criteo.com': 28, 'ctrip.com': 29, 'dailymotion.com': 30, 'deepl.com': 31, 'digitaloceanspaces.com': 32, 'duckduckgo.com': 33, 'eastday.com': 34, 'eastmoney.com': 35, 'elsevier.com': 36, 'facebook.com': 37, 'feishu.cn': 38, 'ggpht.com': 39, 'github.com': 40, 'gitlab.com': 41, 'gmail.com': 42, 'goat.com': 43, 'google.com': 44, 'grammarly.com': 45, 'gravatar.com': 46, 'guancha.cn': 47, 'huanqiu.com': 48, 'huawei.com': 49, 'hubspot.com': 50, 'huya.com': 51, 'ibm.com': 52, 'icloud.com': 53, 'ieee.org': 54, 'instagram.com': 55, 'iqiyi.com': 56, 'jb51.net': 57, 'jd.com': 58, 'kugou.com': 59, 'leetcode-cn.com': 60, 'media.net': 61, 'mi.com': 62, 'microsoft.com': 63, 'mozilla.org': 64, 'msn.com': 65, 'naver.com': 66, 'netflix.com': 67, 'nike.com': 68, 'notion.so': 69, 'nvidia.com': 70, 'office.net': 71, 'onlinedown.net': 72, 'opera.com': 73, 'oracle.com': 74, 'outbrain.com': 75, 'overleaf.com': 76, 'paypal.com': 77, 'pinduoduo.com': 78, 'python.org': 79, 'qcloud.com': 80, 'qq.com': 81, 'researchgate.net': 82, 'runoob.com': 83, 'sciencedirect.com': 84, 'semanticscholar.org': 85, 'sina.com.cn': 86, 'smzdm.com': 87, 'snapchat.com': 88, 'sohu.com': 89, 'spring.io': 90, 'springer.com': 91, 'squarespace.com': 92, 'statcounter.com': 93, 'steampowered.com': 94, 't.co': 95, 'taboola.com': 96, 'teads.tv': 97, 'thepaper.cn': 98, 'tiktok.com': 99, 'toutiao.com': 100, 'twimg.com': 101, 'twitter.com': 102, 'unity3d.com': 103, 'v2ex.com': 104, 'vivo.com.cn': 105, 'vk.com': 106, 'vmware.com': 107, 'walmart.com': 108, 'weibo.com': 109, 'wikimedia.org': 110, 'wikipedia.org': 111, 'wp.com': 112, 'xiaomi.com': 113, 'ximalaya.com': 114, 'yahoo.com': 115, 'yandex.ru': 116, 'youtube.com': 117, 'yy.com': 118, 'zhihu.com': 119
        }
        APP_TYPE_BY_DIR = {}
        APP_TYPE_BY_DIR = {k: k for k, v in APP_LABEL_MAP.items()} 
    if dataset_name == "mawi":
        APP_LABEL_MAP = {}
        APP_TYPE_BY_DIR = {}
    if dataset_name == "ustctfc2016":
        APP_LABEL_MAP = {
            "BitTorrent": 0,
            "Cridex": 1,
            "FTP": 2,
            "Facetime": 3,
            "Geodo": 4,
            "Gmail": 5,
            "Htbot": 6,
            "Miuref": 7,
            "MySQL": 8,
            "Neris": 9,
            "Nsis-ay": 10,
            "Outlook": 11,
            "SMB": 12,
            "Shifu": 13,
            "Skype": 14,
            "Tinba": 15,
            "Virut": 16,
            "Weibo": 17,
            "WorldOfWarcraft": 18,
            "Zeus": 19,
        }
        APP_TYPE_BY_DIR = {k: k for k, v in APP_LABEL_MAP.items()}
    if dataset_name == "ciper":
        APP_LABEL_MAP = {
            "adblockplus.org": 0,
            "arin.net": 1,
            "cloudfront.net": 2,
            "coinbase.com": 3,
            "cookielaw.org": 4,
            "ctfassets.net": 5,
            "doubleclick.net": 6,
            "flipboard.com": 7,
            "garmin.com": 8,
            "getpocket.com": 9,
            "gmx.net": 10,
            "google-analytics.com": 11,
            "google.com": 12,
            "googleapis.com": 13,
            "googletagmanager.com": 14,
            "gstatic.com": 15,
            "hotjar.com": 16,
            "hs-scripts.com": 17,
            "hsadspixel.net": 18,
            "hubspot.com": 19,
            "joinhoney.com": 20,
            "like-video.com": 21,
            "logitech.com": 22,
            "mozilla.net": 23,
            "naver.com": 24,
            "onetrust.com": 25,
            "qualified.com": 26,
            "robinhood.com": 27,
            "segment.com": 28,
            "sharethis.com": 29,
            "steamstatic.com": 30,
            "trustarc.com": 31,
            "twitter.com": 32,
            "typekit.net": 33,
            "ubuntu.com": 34,
            "waze.com": 35,
            "web.de": 36,
            "wistia.com": 37,
            "xnxx-cdn.com": 38,
            "yahoo.co.jp": 39,
            "yimg.jp": 40,
        }
        APP_TYPE_BY_DIR = {k: k for k, v in APP_LABEL_MAP.items()}


class TrainingConfig:
    TASK = "extract_emb"  # 可选: "cls", "mvm", "mvm_v4", "analysis", "attention_vis", "extract_emb"
    BATCH_SIZE = 16
    
    # 嵌入提取配置
    EMBEDDING_SAVE_PATH = "embeddings"

    NUM_WORKERS = 8
    
    LEARNING_RATE = 1e-4
    
    EPOCHS = 200
    
    USE_CUDA = True
    
    SEED = 999
    
    LOG_DIR = "logs"
    
    SAVE_INTERVAL = 100  

    # Open-set TLS120 experiment:
    # Train on known classes, detect known vs unknown at test time.
    OPEN_SET_NUM_KNOWN_CLASSES = 60
    OPEN_SET_KNOWN_CLASS_IDS = None  # None => use [0, 1, ..., OPEN_SET_NUM_KNOWN_CLASSES-1]
    OPEN_SET_TRAIN_RATIO = 0.8
    OPEN_SET_VAL_RATIO = 0.1
    OPEN_SET_THRESHOLD_QUANTILE = 0.95
    OPEN_SET_EVAL_INTERVAL = 10
    OPEN_SET_SCORE_TYPE = "energy"

    USE_CENTER_LOSS = False
    CENTER_LOSS_WEIGHT = 0.01


class ModelConfig:
    NUM_FEATURES = len(DatasetConfig.FEATURE_COLUMNS)
    
    D_MODEL = 384  
    # 预计算 field-type prior；为空字符串时回退到随机初始化方案一
    FSU_PRIOR_PATH = "saved_models/fsu_priors/all-MiniLM-L6-v2.pt"
    # 可选: "frozen" / "finetune" / "residual"
    FSU_PRIOR_MODE = "residual"
    
    N_HEAD = 8  
    N_LAYERS = 4  
    
    if DatasetConfig.dataset_name in ["iscxvpn2016", "tls120", "ustctfc2016", "ciper"]:
        NUM_CLASSES = len(DatasetConfig.APP_LABEL_MAP)
    else:
        NUM_CLASSES = 0  # 无监督任务

class MiscellaneousConfig:
    SEED = 999

    MODEL_SAVE_PATH = "saved_models"

    VERBOSE = True

    SAVE_MODEL = True
    SAVE_LOGS = True

class PretrainConfig:
    MVM_EPOCHS = 5           
    MVM_MASK_RATIO = 0.3   
    USE_FEATURE_NORM = True   
    MVM_FEATURES = [
        "frame.time_delta",  "frame.len", 
                  "ip.version", "ip.hdr_len", "ip.dsfield", "ip.dsfield.dscp", "ip.dsfield.ecn", "ip.len", 
                  "ip.flags", "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto","ip.checksum.status",
                  "tcp.len", "tcp.hdr_len", "tcp.flags",
                  "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack",
                  "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
                  "tcp.window_size", "tcp.window_size_scalefactor",  "tcp.checksum.status", "tcp.urgent_pointer",
                  "tcp.time_delta", "tcp.analysis.bytes_in_flight", "tcp.analysis.push_bytes_sent", "tcp.segment",
                  "tcp.segment.count", "tcp.reassembled.length",  "udp.length",
                  "udp.checksum.status", "l4_payload_len",
        "direction",
    ]
    MVM_FEATURE_IDX = [DatasetConfig.FEATURE_COLUMNS.index(n) for n in MVM_FEATURES if n in DatasetConfig.FEATURE_COLUMNS]
    WATCH_FEATURES = ["frame.time_delta", "ip.len", "tcp.window_size"]
    WATCH_FEATURE_IDX = [DatasetConfig.FEATURE_COLUMNS.index(n) for n in WATCH_FEATURES if n in DatasetConfig.FEATURE_COLUMNS]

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
