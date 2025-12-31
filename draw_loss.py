import matplotlib.pyplot as plt
import numpy as np
import re

# === 你的数据（请自行替换） ===
LOG_PATTERN = re.compile(
    r"Feature\s+(.+?)\s+\(idx\s+\d+\):\s+MSE Loss\s*=\s*([0-9eE\+\-\.]+)"
)

def parse_log_to_dict(path):
    feat2loss = {}
    with open(path, "r") as f:
        for line in f:
            m = LOG_PATTERN.search(line)
            if m:
                feat = m.group(1).strip()
                loss = float(m.group(2))
                feat2loss[feat] = loss
    return feat2loss

loss_all = parse_log_to_dict("./logs/all.txt")
loss_sem = parse_log_to_dict("./logs/sem.txt")

#取交集
common_features = set(loss_all.keys()) & set(loss_sem.keys())
# === 协议分类用于颜色编码 ===
def proto(feat):
    if feat.startswith("frame."): return "Frame"
    if feat.startswith("ip."): return "IP"
    if feat.startswith("tcp."): return "TCP"
    if feat.startswith("udp."): return "UDP"
    return "Other"

proto_color = {
    "Frame": "C0",
    "IP": "C1",
    "TCP": "C2",
    "UDP": "C3",
    "Other": "C4",
}

# === 计算 loss 降幅比例 ===
features = list(loss_all.keys())
ratios = []

colors = []

for f in common_features:
    r= np.log10(loss_all[f] + 1e-8) - np.log10(loss_sem[f] + 1e-8)
    print(f)
    print(r)
    ratios.append(r)
    colors.append(proto_color[proto(f)])

# === 绘图 ===
plt.figure(figsize=(12, 8))
x = np.arange(len(common_features))

plt.bar(x, ratios, color=colors, alpha=0.8)

plt.xticks(x, common_features, rotation=60, ha='right')
plt.ylabel("Loss Reduction Ratio  ( (all - sem) / all )")
plt.title("Per-feature MSE Loss Reduction after Semantic-aware Masking")

# 添加图例
import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color=proto_color["Frame"], label="Frame"),
    mpatches.Patch(color=proto_color["IP"], label="IP"),
    mpatches.Patch(color=proto_color["TCP"], label="TCP"),
]
plt.legend(handles=legend_handles, title="Protocol Layer")

plt.tight_layout()
plt.show()
plt.savefig("loss_reduction_ratio.png", dpi=300)