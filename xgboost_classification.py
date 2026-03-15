import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ======================
# 1. 加载 npy 数据
# ======================
MVM_FEATURES = [
    "frame.time_delta", "frame.time_relative", "frame.len", 
    "ip.hdr_len", 
    "ip.flags.rb", "ip.flags.df", "ip.flags.mf", "ip.frag_offset", "ip.ttl", "ip.proto",
    "tcp.hdr_len",
    "tcp.flags.res", "tcp.flags.cwr", "tcp.flags.urg", "tcp.flags.ack", 
    "tcp.flags.push", "tcp.flags.reset", "tcp.flags.syn", "tcp.flags.fin",
    "direction",
]
feature_names = [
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
X = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_X.npy")      # [N, T, F]
y = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_y.npy")      # [N]

print("Loaded X:", X.shape)
print("Loaded y:", y.shape)
selected_indices = [feature_names.index(f) for f in MVM_FEATURES]
X = X[:, :, selected_indices]
N, T, F = X.shape

# 保存原始特征名（用于后面分析）

# 或者用你自己的特征名：
# feature_names = ['frame.time_relative', 'tcp.flags.ack', 'frame.len', ...]

X = X.reshape(N, T * F)   # 展平为 XGBoost 可接受格式
print("Flattened X:", X.shape)

# 展平后的特征名：feature_0_t0, feature_0_t1, ...
flattened_feature_names = [f'{feature_names[f]}_t{t}' for t in range(T) for f in range(F)]

# ======================
# 2. 分层划分 train/val
# ======================

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0]}")

# ======================
# 3. 训练 XGBoost
# ======================

model = XGBClassifier(
    n_estimators=500,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=len(np.unique(y)),
    eval_metric="mlogloss",
    tree_method="hist",
    device="cuda:0",
)

print("Training...")
model.fit(X_train, y_train, verbose=True, eval_set=[(X_val, y_val)])

# ======================
# 4. 测试表现
# ======================

y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"Validation Accuracy = {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# ======================
# 5. 特征重要性分析
# ======================

# 方法1: 直接获取重要性 (gain 类型，最常用)
importance = model.feature_importances_  # [T * F]

# 方法2: 按不同类型获取重要性
from xgboost import plot_importance

# gain: 特征带来的平均增益（推荐）
# weight: 特征被使用的次数
# cover: 特征覆盖的样本数

importance_gain = model.get_booster().get_score(importance_type='gain')
importance_weight = model.get_booster().get_score(importance_type='weight')

# ======================
# 6. 聚合到原始特征维度
# ======================

# 因为展平了 [T, F] -> [T*F]，需要把重要性聚合回 F 个原始特征
importance_per_feature = np.zeros(F)

for t in range(T):
    for f in range(F):
        idx = t * F + f  # 展平后的索引
        importance_per_feature[f] += importance[idx]

# 归一化
importance_per_feature = importance_per_feature / importance_per_feature.sum()

# ======================
# 7. 创建 DataFrame 并排序
# ======================

df = pd.DataFrame({
    'feature_name': MVM_FEATURES,
    'importance': importance_per_feature,
})
df = df.sort_values('importance', ascending=False).reset_index(drop=True)
df.insert(0, 'rank', range(1, len(df) + 1))

print("\n" + "=" * 50)
print("Feature Importance Ranking (XGBoost)")
print("=" * 50)
print(df.to_string(index=False))

# 保存 CSV
df.to_csv('xgboost_feature_importance.csv', index=False)
print("\nSaved to: xgboost_feature_importance.csv")

# ======================
# 8. 可视化
# ======================

plt.figure(figsize=(12, 8))

# Top 20 特征
top_n = min(20, F)
df_top = df.head(top_n)

plt.barh(range(top_n), df_top['importance'].values[::-1], color='steelblue')
plt.yticks(range(top_n), df_top['feature_name'].values[::-1])
plt.xlabel('Importance')
plt.title(f'Top {top_n} Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig('xgboost_feature_importance.png', dpi=150)
plt.show()

print("\nVisualization saved to: xgboost_feature_importance.png")