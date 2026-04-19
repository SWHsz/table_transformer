"""
Table Transformer 配置管理模块

重构后的配置系统，支持从 YAML 文件加载配置，同时保持与原 config.py 的兼容性。

使用方法:
    from src.config import Config, DatasetConfig, TrainingConfig, ModelConfig, PretrainConfig, MiscellaneousConfig
    
    # 访问配置
    print(Config.dataset.dataset_name)
    print(Config.training.batch_size)
"""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional, Union


# ==========================
# 特征列定义（全局常量）
# ==========================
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


def get_project_root() -> Path:
    """
    自动检测项目根目录。
    
    检测策略：
    1. 从当前文件位置向上查找，直到找到包含 configs/ 目录的目录
    2. 如果找不到，使用当前工作目录
    
    Returns:
        Path: 项目根目录的绝对路径
    """
    # 从当前文件开始向上查找
    current_file = Path(__file__).resolve()
    current_dir = current_file.parent
    
    # 向上查找直到找到包含 configs/ 的目录或到达文件系统根
    while current_dir != current_dir.parent:
        if (current_dir / "configs").exists() or (current_dir / ".git").exists():
            return current_dir
        current_dir = current_dir.parent
    
    # 回退到当前工作目录
    return Path(os.getcwd()).resolve()


def load_yaml_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    加载 YAML 配置文件。
    
    Args:
        config_path: YAML 配置文件路径，默认为 configs/default.yaml
        
    Returns:
        Dict: 配置字典
    """
    if config_path is None:
        config_path = get_project_root() / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ==========================
# 配置类定义
# ==========================

class DatasetConfig:
    """数据集配置类"""
    
    # 类变量，将在初始化时设置
    dataset_name: str = "ciper"
    ROOT_DIR: str = ""
    MATRIX_DIR: str = ""
    
    # 采样参数
    X: int = 100
    Y: int = 0
    Z: int = 0
    
    # 特征列（引用全局常量）
    FEATURE_COLUMNS: List[str] = FEATURE_COLUMNS
    
    # 标签映射
    APP_LABEL_MAP: Dict[str, int] = {}
    APP_TYPE_BY_DIR: Dict[str, str] = {}
    
    @classmethod
    def initialize(cls, config: Dict[str, Any], project_root: Path) -> None:
        """从配置字典初始化数据集配置"""
        dataset_config = config.get('dataset', {})
        
        # 获取数据集名称
        available_datasets = dataset_config.get('available_datasets', 
            ["iscxvpn2016", "mawi", "tls120", "ustctfc2016", "ciper"])
        
        name = dataset_config.get('name', 'ciper')
        # 支持索引或名称
        if isinstance(name, int) and 0 <= name < len(available_datasets):
            cls.dataset_name = available_datasets[name]
        else:
            cls.dataset_name = name
        
        print(f"Using dataset: {cls.dataset_name}")
        
        # 路径配置
        paths = dataset_config.get('paths', {})
        dataset_dir = paths.get('dataset_dir', 'dataset')
        matrix_subdir = paths.get('matrix_subdir', 'matrix')
        pcap_subdir = paths.get('pcap_subdir', 'pcap')
        
        # 支持绝对路径和相对路径
        if os.path.isabs(dataset_dir):
            cls.ROOT_DIR = os.path.join(dataset_dir, cls.dataset_name)
        else:
            cls.ROOT_DIR = str(project_root / dataset_dir / cls.dataset_name)
        cls.MATRIX_DIR = os.path.join(cls.ROOT_DIR, matrix_subdir)
        
        # 采样参数
        sampling = dataset_config.get('sampling', {})
        cls.X = sampling.get('x', 100)
        cls.Y = sampling.get('y', 0)
        cls.Z = sampling.get('z', 0)
        
        # 加载数据集特定的标签映射
        datasets_config = dataset_config.get('datasets', {})
        dataset_specific = datasets_config.get(cls.dataset_name, {})
        cls.APP_LABEL_MAP = dataset_specific.get('app_label_map', {})
        
        # 生成 APP_TYPE_BY_DIR
        cls.APP_TYPE_BY_DIR = {}
        if cls.dataset_name == "iscxvpn2016":
            data_path = os.path.join(cls.ROOT_DIR, pcap_subdir)
            if os.path.exists(data_path):
                for app_type in os.listdir(data_path):
                    if "pcap" in app_type and "pcapng" not in app_type:
                        for label_name in cls.APP_LABEL_MAP.keys():
                            if label_name in app_type.lower():
                                cls.APP_TYPE_BY_DIR[app_type[:-5]] = label_name
                                break
        elif cls.dataset_name in ["tls120", "ustctfc2016", "ciper", "itc_net_scenario_a", "itc_net_scenario_b"]:
            cls.APP_TYPE_BY_DIR = {k: k for k, v in cls.APP_LABEL_MAP.items()}


class TrainingConfig:
    """训练配置类"""
    
    TASK: str = "extract_emb"
    BATCH_SIZE: int = 16
    EMBEDDING_SAVE_PATH: str = "embeddings"
    NUM_WORKERS: int = 8
    LEARNING_RATE: float = 1e-4
    EPOCHS: int = 200
    USE_CUDA: bool = True
    SEED: int = 999
    LOG_DIR: str = "logs"
    SAVE_INTERVAL: int = 100
    
    # Open-set 配置
    OPEN_SET_NUM_KNOWN_CLASSES: int = 60
    OPEN_SET_KNOWN_CLASS_IDS: Optional[List[int]] = None
    OPEN_SET_TRAIN_RATIO: float = 0.8
    OPEN_SET_VAL_RATIO: float = 0.1
    OPEN_SET_THRESHOLD_QUANTILE: float = 0.95
    OPEN_SET_EVAL_INTERVAL: int = 10
    OPEN_SET_SCORE_TYPE: str = "energy"
    
    # Center Loss 配置
    USE_CENTER_LOSS: bool = False
    CENTER_LOSS_WEIGHT: float = 0.01
    
    @classmethod
    def initialize(cls, config: Dict[str, Any], project_root: Path) -> None:
        """从配置字典初始化训练配置"""
        training_config = config.get('training', {})
        
        cls.TASK = training_config.get('task', 'extract_emb')
        cls.BATCH_SIZE = training_config.get('batch_size', 16)
        cls.NUM_WORKERS = training_config.get('num_workers', 8)
        cls.LEARNING_RATE = training_config.get('learning_rate', 1e-4)
        cls.EPOCHS = training_config.get('epochs', 200)
        cls.USE_CUDA = training_config.get('use_cuda', True)
        cls.SEED = training_config.get('seed', 999)
        cls.SAVE_INTERVAL = training_config.get('save_interval', 100)
        
        # 路径（转换为绝对路径）
        cls.EMBEDDING_SAVE_PATH = str(project_root / training_config.get('embedding_save_path', 'embeddings'))
        cls.LOG_DIR = str(project_root / training_config.get('log_dir', 'logs'))
        
        # Open-set 配置
        open_set = training_config.get('open_set', {})
        cls.OPEN_SET_NUM_KNOWN_CLASSES = open_set.get('num_known_classes', 60)
        cls.OPEN_SET_KNOWN_CLASS_IDS = open_set.get('known_class_ids', None)
        cls.OPEN_SET_TRAIN_RATIO = open_set.get('train_ratio', 0.8)
        cls.OPEN_SET_VAL_RATIO = open_set.get('val_ratio', 0.1)
        cls.OPEN_SET_THRESHOLD_QUANTILE = open_set.get('threshold_quantile', 0.95)
        cls.OPEN_SET_EVAL_INTERVAL = open_set.get('eval_interval', 10)
        cls.OPEN_SET_SCORE_TYPE = open_set.get('score_type', 'energy')
        
        # Center Loss
        cls.USE_CENTER_LOSS = training_config.get('use_center_loss', False)
        cls.CENTER_LOSS_WEIGHT = training_config.get('center_loss_weight', 0.01)


class ModelConfig:
    """模型配置类"""
    
    NUM_FEATURES: int = len(FEATURE_COLUMNS)
    D_MODEL: int = 384
    FSU_PRIOR_PATH: str = "saved_models/fsu_priors/all-MiniLM-L6-v2.pt"
    FSU_PRIOR_MODE: str = "residual"
    N_HEAD: int = 8
    N_LAYERS: int = 4
    NUM_CLASSES: int = 0
    
    @classmethod
    def initialize(cls, config: Dict[str, Any], project_root: Path) -> None:
        """从配置字典初始化模型配置"""
        model_config = config.get('model', {})
        
        cls.NUM_FEATURES = len(FEATURE_COLUMNS)
        cls.D_MODEL = model_config.get('d_model', 384)
        cls.N_HEAD = model_config.get('n_head', 8)
        cls.N_LAYERS = model_config.get('n_layers', 4)
        
        # FSU 配置
        fsu_prior = model_config.get('fsu_prior', {})
        fsu_path = fsu_prior.get('path', 'saved_models/fsu_priors/all-MiniLM-L6-v2.pt')
        cls.FSU_PRIOR_PATH = str(project_root / fsu_path)
        cls.FSU_PRIOR_MODE = fsu_prior.get('mode', 'residual')
        
        # 类别数量（根据数据集计算）
        if DatasetConfig.dataset_name in ["iscxvpn2016", "tls120", "ustctfc2016", "ciper", "itc_net_scenario_a", "itc_net_scenario_b", "itc_net_scenario_c", "itc_net_scenario_d", "itc_net_scenario_e"]:
            cls.NUM_CLASSES = len(DatasetConfig.APP_LABEL_MAP)
        else:
            cls.NUM_CLASSES = 0


class MiscellaneousConfig:
    """其他配置类"""
    
    SEED: int = 999
    MODEL_SAVE_PATH: str = "saved_models"
    VERBOSE: bool = True
    SAVE_MODEL: bool = True
    SAVE_LOGS: bool = True
    
    @classmethod
    def initialize(cls, config: Dict[str, Any], project_root: Path) -> None:
        """从配置字典初始化其他配置"""
        misc_config = config.get('miscellaneous', {})
        
        cls.SEED = misc_config.get('seed', 999)
        cls.VERBOSE = misc_config.get('verbose', True)
        cls.SAVE_MODEL = misc_config.get('save_model', True)
        cls.SAVE_LOGS = misc_config.get('save_logs', True)
        
        # 路径
        cls.MODEL_SAVE_PATH = str(project_root / misc_config.get('model_save_path', 'saved_models'))


class PretrainConfig:
    """预训练配置类"""
    
    MVM_EPOCHS: int = 5
    MVM_MASK_RATIO: float = 0.3
    USE_FEATURE_NORM: bool = True
    MVM_FEATURES: List[str] = []
    MVM_FEATURE_IDX: List[int] = []
    WATCH_FEATURES: List[str] = []
    WATCH_FEATURE_IDX: List[int] = []
    
    @classmethod
    def initialize(cls, config: Dict[str, Any], project_root: Path) -> None:
        """从配置字典初始化预训练配置"""
        pretrain_config = config.get('pretrain', {})
        
        cls.MVM_EPOCHS = pretrain_config.get('mvm_epochs', 5)
        cls.MVM_MASK_RATIO = pretrain_config.get('mvm_mask_ratio', 0.3)
        cls.USE_FEATURE_NORM = pretrain_config.get('use_feature_norm', True)
        
        # MVM 特征
        cls.MVM_FEATURES = pretrain_config.get('mvm_features', [])
        cls.MVM_FEATURE_IDX = [
            FEATURE_COLUMNS.index(n) for n in cls.MVM_FEATURES 
            if n in FEATURE_COLUMNS
        ]
        
        # 监控特征
        cls.WATCH_FEATURES = pretrain_config.get('watch_features', [])
        cls.WATCH_FEATURE_IDX = [
            FEATURE_COLUMNS.index(n) for n in cls.WATCH_FEATURES 
            if n in FEATURE_COLUMNS
        ]


class Config:
    """
    主配置类
    
    整合所有配置子类，提供统一的配置访问接口。
    与原 config.py 的 Config 类保持兼容。
    """
    
    # 配置子类（类属性）
    dataset: type = DatasetConfig
    training: type = TrainingConfig
    model: type = ModelConfig
    pretrain: type = PretrainConfig
    miscellaneous: type = MiscellaneousConfig
    
    # 便捷访问属性（与原 config.py 兼容）
    @classmethod
    def get_dataset(cls) -> type:
        return cls.dataset
    
    @classmethod
    def get_training(cls) -> type:
        return cls.training
    
    @classmethod
    def get_model(cls) -> type:
        return cls.model
    
    @classmethod
    def get_pretrain(cls) -> type:
        return cls.pretrain
    
    @classmethod
    def get_miscellaneous(cls) -> type:
        return cls.miscellaneous


# ==========================
# 配置初始化
# ==========================

def initialize_config(config_path: Optional[Union[str, Path]] = None, 
                      overrides: Optional[Dict[str, Any]] = None) -> None:
    """
    初始化所有配置类。
    
    Args:
        config_path: YAML 配置文件路径，默认为 configs/default.yaml
        overrides: 用于覆盖 YAML 配置的字典，例如 {'training.batch_size': 32}
    """
    # 加载 YAML 配置
    config = load_yaml_config(config_path)
    
    # 应用覆盖
    if overrides:
        for key, value in overrides.items():
            keys = key.split('.')
            target = config
            for k in keys[:-1]:
                if k not in target:
                    target[k] = {}
                target = target[k]
            target[keys[-1]] = value
    
    # 获取项目根目录
    project_root = get_project_root()
    if config.get('project_root'):
        project_root = Path(config['project_root']).resolve()
    
    # 按顺序初始化各配置类
    DatasetConfig.initialize(config, project_root)
    TrainingConfig.initialize(config, project_root)
    ModelConfig.initialize(config, project_root)
    MiscellaneousConfig.initialize(config, project_root)
    PretrainConfig.initialize(config, project_root)


# 自动初始化（当模块被导入时）
def _auto_initialize():
    """尝试自动初始化配置"""
    try:
        default_config_path = get_project_root() / "configs" / "default.yaml"
        if default_config_path.exists():
            initialize_config()
    except Exception as e:
        print(f"Warning: Failed to auto-initialize config: {e}")
        print("Please call initialize_config() manually.")


# 模块加载时自动初始化
_auto_initialize()


# ==========================
# 向后兼容的导出变量
# ==========================

# 这些变量名与原 config.py 导出的变量名保持一致
# 便于现有代码通过 `from src.config import XXX` 使用

# 配置类实例（与原 config.py 兼容）
DatasetConfigClass = DatasetConfig
TrainingConfigClass = TrainingConfig
ModelConfigClass = ModelConfig
PretrainConfigClass = PretrainConfig
MiscellaneousConfigClass = MiscellaneousConfig

# 便捷字典（与原 config.py 兼容）
# 这些字典在原始代码中被直接使用
DATASET_CONFIG = {
    'dataset_name': DatasetConfig.dataset_name,
    'ROOT_DIR': DatasetConfig.ROOT_DIR,
    'MATRIX_DIR': DatasetConfig.MATRIX_DIR,
    'X': DatasetConfig.X,
    'Y': DatasetConfig.Y,
    'Z': DatasetConfig.Z,
    'FEATURE_COLUMNS': DatasetConfig.FEATURE_COLUMNS,
    'APP_LABEL_MAP': DatasetConfig.APP_LABEL_MAP,
    'APP_TYPE_BY_DIR': DatasetConfig.APP_TYPE_BY_DIR,
}

TRAIN_CONFIG = {
    'TASK': TrainingConfig.TASK,
    'BATCH_SIZE': TrainingConfig.BATCH_SIZE,
    'EMBEDDING_SAVE_PATH': TrainingConfig.EMBEDDING_SAVE_PATH,
    'NUM_WORKERS': TrainingConfig.NUM_WORKERS,
    'LEARNING_RATE': TrainingConfig.LEARNING_RATE,
    'EPOCHS': TrainingConfig.EPOCHS,
    'USE_CUDA': TrainingConfig.USE_CUDA,
    'SEED': TrainingConfig.SEED,
    'LOG_DIR': TrainingConfig.LOG_DIR,
    'SAVE_INTERVAL': TrainingConfig.SAVE_INTERVAL,
    'OPEN_SET_NUM_KNOWN_CLASSES': TrainingConfig.OPEN_SET_NUM_KNOWN_CLASSES,
    'OPEN_SET_KNOWN_CLASS_IDS': TrainingConfig.OPEN_SET_KNOWN_CLASS_IDS,
    'OPEN_SET_TRAIN_RATIO': TrainingConfig.OPEN_SET_TRAIN_RATIO,
    'OPEN_SET_VAL_RATIO': TrainingConfig.OPEN_SET_VAL_RATIO,
    'OPEN_SET_THRESHOLD_QUANTILE': TrainingConfig.OPEN_SET_THRESHOLD_QUANTILE,
    'OPEN_SET_EVAL_INTERVAL': TrainingConfig.OPEN_SET_EVAL_INTERVAL,
    'OPEN_SET_SCORE_TYPE': TrainingConfig.OPEN_SET_SCORE_TYPE,
    'USE_CENTER_LOSS': TrainingConfig.USE_CENTER_LOSS,
    'CENTER_LOSS_WEIGHT': TrainingConfig.CENTER_LOSS_WEIGHT,
}

MODEL_CONFIG = {
    'NUM_FEATURES': ModelConfig.NUM_FEATURES,
    'D_MODEL': ModelConfig.D_MODEL,
    'FSU_PRIOR_PATH': ModelConfig.FSU_PRIOR_PATH,
    'FSU_PRIOR_MODE': ModelConfig.FSU_PRIOR_MODE,
    'N_HEAD': ModelConfig.N_HEAD,
    'N_LAYERS': ModelConfig.N_LAYERS,
    'NUM_CLASSES': ModelConfig.NUM_CLASSES,
}

PRETRAIN_CONFIG = {
    'MVM_EPOCHS': PretrainConfig.MVM_EPOCHS,
    'MVM_MASK_RATIO': PretrainConfig.MVM_MASK_RATIO,
    'USE_FEATURE_NORM': PretrainConfig.USE_FEATURE_NORM,
    'MVM_FEATURES': PretrainConfig.MVM_FEATURES,
    'MVM_FEATURE_IDX': PretrainConfig.MVM_FEATURE_IDX,
    'WATCH_FEATURES': PretrainConfig.WATCH_FEATURES,
    'WATCH_FEATURE_IDX': PretrainConfig.WATCH_FEATURE_IDX,
}

MISCELLANEOUS_CONFIG = {
    'SEED': MiscellaneousConfig.SEED,
    'MODEL_SAVE_PATH': MiscellaneousConfig.MODEL_SAVE_PATH,
    'VERBOSE': MiscellaneousConfig.VERBOSE,
    'SAVE_MODEL': MiscellaneousConfig.SAVE_MODEL,
    'SAVE_LOGS': MiscellaneousConfig.SAVE_LOGS,
}


# 更新字典的辅助函数
def _update_config_dicts():
    """更新配置字典以反映当前的配置值"""
    DATASET_CONFIG.update({
        'dataset_name': DatasetConfig.dataset_name,
        'ROOT_DIR': DatasetConfig.ROOT_DIR,
        'MATRIX_DIR': DatasetConfig.MATRIX_DIR,
        'X': DatasetConfig.X,
        'Y': DatasetConfig.Y,
        'Z': DatasetConfig.Z,
        'FEATURE_COLUMNS': DatasetConfig.FEATURE_COLUMNS,
        'APP_LABEL_MAP': DatasetConfig.APP_LABEL_MAP,
        'APP_TYPE_BY_DIR': DatasetConfig.APP_TYPE_BY_DIR,
    })
    
    TRAIN_CONFIG.update({
        'TASK': TrainingConfig.TASK,
        'BATCH_SIZE': TrainingConfig.BATCH_SIZE,
        'EMBEDDING_SAVE_PATH': TrainingConfig.EMBEDDING_SAVE_PATH,
        'NUM_WORKERS': TrainingConfig.NUM_WORKERS,
        'LEARNING_RATE': TrainingConfig.LEARNING_RATE,
        'EPOCHS': TrainingConfig.EPOCHS,
        'USE_CUDA': TrainingConfig.USE_CUDA,
        'SEED': TrainingConfig.SEED,
        'LOG_DIR': TrainingConfig.LOG_DIR,
        'SAVE_INTERVAL': TrainingConfig.SAVE_INTERVAL,
        'OPEN_SET_NUM_KNOWN_CLASSES': TrainingConfig.OPEN_SET_NUM_KNOWN_CLASSES,
        'OPEN_SET_KNOWN_CLASS_IDS': TrainingConfig.OPEN_SET_KNOWN_CLASS_IDS,
        'OPEN_SET_TRAIN_RATIO': TrainingConfig.OPEN_SET_TRAIN_RATIO,
        'OPEN_SET_VAL_RATIO': TrainingConfig.OPEN_SET_VAL_RATIO,
        'OPEN_SET_THRESHOLD_QUANTILE': TrainingConfig.OPEN_SET_THRESHOLD_QUANTILE,
        'OPEN_SET_EVAL_INTERVAL': TrainingConfig.OPEN_SET_EVAL_INTERVAL,
        'OPEN_SET_SCORE_TYPE': TrainingConfig.OPEN_SET_SCORE_TYPE,
        'USE_CENTER_LOSS': TrainingConfig.USE_CENTER_LOSS,
        'CENTER_LOSS_WEIGHT': TrainingConfig.CENTER_LOSS_WEIGHT,
    })
    
    MODEL_CONFIG.update({
        'NUM_FEATURES': ModelConfig.NUM_FEATURES,
        'D_MODEL': ModelConfig.D_MODEL,
        'FSU_PRIOR_PATH': ModelConfig.FSU_PRIOR_PATH,
        'FSU_PRIOR_MODE': ModelConfig.FSU_PRIOR_MODE,
        'N_HEAD': ModelConfig.N_HEAD,
        'N_LAYERS': ModelConfig.N_LAYERS,
        'NUM_CLASSES': ModelConfig.NUM_CLASSES,
    })
    
    PRETRAIN_CONFIG.update({
        'MVM_EPOCHS': PretrainConfig.MVM_EPOCHS,
        'MVM_MASK_RATIO': PretrainConfig.MVM_MASK_RATIO,
        'USE_FEATURE_NORM': PretrainConfig.USE_FEATURE_NORM,
        'MVM_FEATURES': PretrainConfig.MVM_FEATURES,
        'MVM_FEATURE_IDX': PretrainConfig.MVM_FEATURE_IDX,
        'WATCH_FEATURES': PretrainConfig.WATCH_FEATURES,
        'WATCH_FEATURE_IDX': PretrainConfig.WATCH_FEATURE_IDX,
    })
    
    MISCELLANEOUS_CONFIG.update({
        'SEED': MiscellaneousConfig.SEED,
        'MODEL_SAVE_PATH': MiscellaneousConfig.MODEL_SAVE_PATH,
        'VERBOSE': MiscellaneousConfig.VERBOSE,
        'SAVE_MODEL': MiscellaneousConfig.SAVE_MODEL,
        'SAVE_LOGS': MiscellaneousConfig.SAVE_LOGS,
    })


# 在初始化后更新字典
if DatasetConfig.ROOT_DIR:  # 检查是否已初始化
    _update_config_dicts()
