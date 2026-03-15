import matplotlib.pyplot as plt
import numpy as np
import re
font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
from matplotlib import font_manager

font_prop = font_manager.FontProperties(fname=font_path)

# 在rcParams中直接指定字体家族
plt.rcParams['pdf.fonttype'] = 42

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
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# === 计算 log10 值并排序 ===
log_loss_all = {f: np.log10(loss_all[f] + 1e-8) for f in common_features}
log_loss_sem = {f: np.log10(loss_sem[f] + 1e-8) for f in common_features}

# 按 loss_all 从大到小排序
sorted_features = sorted(common_features, key=lambda f: log_loss_all[f], reverse=True)

# 准备数据
log_all_sorted = [log_loss_all[f] for f in sorted_features]
log_sem_sorted = [log_loss_sem[f] for f in sorted_features]

# 颜色：前3个深红色，其余深绿色
colors = ['darkred' if i < 3 else 'darkgreen' for i in range(len(sorted_features))]

# === 绘图 ===
plt.rcParams.update({
    'font.size': 20,
    'axes.titlesize': 22,
    'axes.labelsize': 20,
    'xtick.labelsize': 25,
    'ytick.labelsize': 20,
    'legend.fontsize': 30,
})

fig, ax = plt.subplots(figsize=(18, 10))
x = np.arange(len(sorted_features))
width = 0.6

# 绘制 w/o Selective Masking（实心填充）
bars_all = ax.bar(x, log_all_sorted, width, color=colors, alpha=0.8, hatch='...', edgecolor='white')

# 绘制 w/ Selective Masking（斜条纹）
bars_sem = ax.bar(x, log_sem_sorted, width, color=colors, alpha=0.8, 
                   hatch='///', edgecolor='white', linewidth=0.5)

# x轴旋转角度改为45°
ax.set_xticks(x)
ax.set_xticklabels(sorted_features, rotation=45, ha='right')
ax.set_ylabel(r"$\log_{10}$(MSE Loss)")

# 添加y轴网格线
ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
ax.set_axisbelow(True)

# 添加图例
legend_handles = [
    mpatches.Patch(facecolor='darkred', alpha=0.8, label='Unstable FSU'),
    mpatches.Patch(facecolor='darkgreen', alpha=0.8, label='Stable FSU'),
    mpatches.Patch(facecolor='gray', alpha=0.8, label='w/o Selective Masking', hatch='...'),
    mpatches.Patch(facecolor='gray', alpha=0.8, hatch='///', edgecolor='white', label='w/ Selective Masking'),
]
ax.legend(handles=legend_handles, loc='upper right')

plt.tight_layout()
plt.savefig("ablation_selective_masking.pdf", dpi=300, bbox_inches='tight')
plt.show()