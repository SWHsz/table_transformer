import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ======================
# 1. 加载 npy 数据
# ======================

X = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_X.npy")      # [N, T, F]
y = np.load("/root/table_transformer/dataset/iscxvpn2016/npy/flows_y.npy")      # [N]

print("Loaded X:", X.shape)
print("Loaded y:", y.shape)

# delete_features = [23,24,25,26,53,54]
# X = np.delete(X, delete_features, axis=2)  # 删除指定特征列
N, T, F = X.shape
X = X.reshape(N, T * F)   # 展平为 XGBoost 可接受格式
print("Flattened X:", X.shape)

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

    # 关键：启用 GPU
    tree_method="hist",
    predictor="predictor",
    device="gpu:0",
)


print("Training...")
model.fit(X_train, y_train,verbose=True,
          eval_set=[(X_val, y_val)])

# ======================
# 4. 测试表现
# ======================

y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"Validation Accuracy = {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_val, y_pred))
