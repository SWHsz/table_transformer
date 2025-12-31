import os

def generate_label_map(root_dir):
    """
    root_dir: 你的数据集目录，如 '/root/dataset/iscxvpn2016/matrix'
    输出：按字典序排序的子目录名，并为每个目录映射 label id
    """
    # 仅保留文件夹
    subdirs = [
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ]

    # 排序
    subdirs = sorted(subdirs)

    # 生成映射
    label_map = {name: idx for idx, name in enumerate(subdirs)}

    # 打印可直接复制的格式
    print("APP_LABEL_MAP = {")
    for name, idx in label_map.items():
        print(f'    "{name}": {idx},')
    print("}")

    return label_map

print("Generating label map for dataset...")
root_dir = "/root/table_transformer/dataset/tls120/matrix"

label_map = generate_label_map(root_dir)
print("Generated label map:", label_map)