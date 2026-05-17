"""
Train all 5 ML models for Insurance Charges Prediction
Models: Linear Regression, ANN, RNN/LSTM, K-Means, Backpropagation (NumPy)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/insurance.csv"
MODEL_DIR   = "models"
STATIC_DIR  = "app/static"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(f"{STATIC_DIR}/plots", exist_ok=True)

# ─── 1. Load & Preprocess ─────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(df.head())

# Encode categoricals
le_sex    = LabelEncoder()
le_smoker = LabelEncoder()
le_region = LabelEncoder()

df['sex_enc']    = le_sex.fit_transform(df['sex'])
df['smoker_enc'] = le_smoker.fit_transform(df['smoker'])
df['region_enc'] = le_region.fit_transform(df['region'])

# Save encoders
joblib.dump(le_sex,    f"{MODEL_DIR}/le_sex.pkl")
joblib.dump(le_smoker, f"{MODEL_DIR}/le_smoker.pkl")
joblib.dump(le_region, f"{MODEL_DIR}/le_region.pkl")

FEATURES = ['age', 'sex_enc', 'bmi', 'children', 'smoker_enc', 'region_enc']
TARGET   = 'charges'

X = df[FEATURES].values
y = df[TARGET].values

# Scale features
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

joblib.dump(scaler_X, f"{MODEL_DIR}/scaler_X.pkl")
joblib.dump(scaler_y, f"{MODEL_DIR}/scaler_y.pkl")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42
)

y_train_orig = scaler_y.inverse_transform(y_train.reshape(-1,1)).ravel()
y_val_orig   = scaler_y.inverse_transform(y_val.reshape(-1,1)).ravel()
y_test_orig  = scaler_y.inverse_transform(y_test.reshape(-1,1)).ravel()

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

metrics_all = {}

def eval_metrics(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    print(f"\n[{name}]  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return {"MAE": round(mae,2), "RMSE": round(rmse,2), "R2": round(r2,4), "MAPE": round(mape,2)}


# ─── EDA Plots ────────────────────────────────────────────────────────────────
print("\nGenerating EDA plots...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.patch.set_facecolor('#0f172a')
for ax in axes.flat:
    ax.set_facecolor('#1e293b')
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')

# 1. Distribution of charges
axes[0,0].hist(df['charges'], bins=40, color='#38bdf8', alpha=0.85, edgecolor='#0ea5e9')
axes[0,0].set_title('Distribution of Insurance Charges', color='#f1f5f9', fontsize=11)
axes[0,0].set_xlabel('Charges (USD)', color='#94a3b8')
axes[0,0].set_ylabel('Frequency', color='#94a3b8')

# 2. Age vs Charges
scatter = axes[0,1].scatter(df['age'], df['charges'],
    c=df['smoker'].map({'yes':1,'no':0}), cmap='coolwarm', alpha=0.6, s=15)
axes[0,1].set_title('Age vs Charges (color=smoker)', color='#f1f5f9', fontsize=11)
axes[0,1].set_xlabel('Age', color='#94a3b8')
axes[0,1].set_ylabel('Charges (USD)', color='#94a3b8')

# 3. BMI vs Charges
axes[0,2].scatter(df['bmi'], df['charges'], c='#a78bfa', alpha=0.5, s=15)
axes[0,2].set_title('BMI vs Charges', color='#f1f5f9', fontsize=11)
axes[0,2].set_xlabel('BMI', color='#94a3b8')
axes[0,2].set_ylabel('Charges (USD)', color='#94a3b8')

# 4. Smoker vs Charges
smoker_data = [df[df['smoker']=='no']['charges'].values,
               df[df['smoker']=='yes']['charges'].values]
bp = axes[1,0].boxplot(smoker_data, patch_artist=True,
    boxprops=dict(facecolor='#1e40af', color='#38bdf8'),
    medianprops=dict(color='#f59e0b', linewidth=2),
    whiskerprops=dict(color='#94a3b8'),
    capprops=dict(color='#94a3b8'),
    flierprops=dict(markerfacecolor='#f87171', markersize=3))
bp['boxes'][1].set_facecolor('#7c3aed')
axes[1,0].set_xticklabels(['Non-Smoker', 'Smoker'], color='#94a3b8')
axes[1,0].set_title('Smoker vs Charges', color='#f1f5f9', fontsize=11)
axes[1,0].set_ylabel('Charges (USD)', color='#94a3b8')

# 5. Region distribution
region_counts = df['region'].value_counts()
axes[1,1].bar(region_counts.index, region_counts.values,
    color=['#38bdf8','#a78bfa','#34d399','#f59e0b'], alpha=0.85)
axes[1,1].set_title('Region Distribution', color='#f1f5f9', fontsize=11)
axes[1,1].set_xlabel('Region', color='#94a3b8')
axes[1,1].set_ylabel('Count', color='#94a3b8')
for tick in axes[1,1].get_xticklabels():
    tick.set_color('#94a3b8')

# 6. Correlation heatmap
numeric_df = df[['age','bmi','children','charges','sex_enc','smoker_enc','region_enc']]
corr = numeric_df.corr()
im = axes[1,2].imshow(corr.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
axes[1,2].set_xticks(range(len(corr.columns)))
axes[1,2].set_yticks(range(len(corr.columns)))
axes[1,2].set_xticklabels(corr.columns, rotation=45, ha='right', color='#94a3b8', fontsize=7)
axes[1,2].set_yticklabels(corr.columns, color='#94a3b8', fontsize=7)
axes[1,2].set_title('Correlation Matrix', color='#f1f5f9', fontsize=11)
for i in range(len(corr)):
    for j in range(len(corr)):
        axes[1,2].text(j, i, f'{corr.values[i,j]:.2f}',
            ha='center', va='center', color='white', fontsize=6)

plt.tight_layout(pad=2)
plt.savefig(f"{STATIC_DIR}/plots/eda.png", dpi=120, bbox_inches='tight',
    facecolor='#0f172a')
plt.close()
print("EDA plot saved.")


# ─── MODEL 1: Linear Regression ───────────────────────────────────────────────
print("\n=== Model 1: Linear Regression ===")
lr = LinearRegression()
lr.fit(X_train, y_train)
joblib.dump(lr, f"{MODEL_DIR}/linear_regression.pkl")

y_pred_lr_scaled = lr.predict(X_test)
y_pred_lr = scaler_y.inverse_transform(y_pred_lr_scaled.reshape(-1,1)).ravel()
metrics_all['Linear Regression'] = eval_metrics('Linear Regression', y_test_orig, y_pred_lr)
metrics_all['Linear Regression']['y_pred'] = y_pred_lr.tolist()
metrics_all['Linear Regression']['y_test'] = y_test_orig.tolist()

# Residual plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0f172a')
for ax in axes:
    ax.set_facecolor('#1e293b')
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values(): spine.set_edgecolor('#334155')

residuals = y_test_orig - y_pred_lr
axes[0].scatter(y_pred_lr, residuals, alpha=0.5, color='#38bdf8', s=15)
axes[0].axhline(0, color='#f59e0b', linewidth=2, linestyle='--')
axes[0].set_title('Residual Plot — Linear Regression', color='#f1f5f9')
axes[0].set_xlabel('Predicted', color='#94a3b8')
axes[0].set_ylabel('Residual', color='#94a3b8')

axes[1].scatter(y_test_orig, y_pred_lr, alpha=0.5, color='#a78bfa', s=15)
mn, mx = y_test_orig.min(), y_test_orig.max()
axes[1].plot([mn, mx], [mn, mx], color='#f59e0b', linewidth=2, linestyle='--')
axes[1].set_title('Actual vs Predicted — LR', color='#f1f5f9')
axes[1].set_xlabel('Actual', color='#94a3b8')
axes[1].set_ylabel('Predicted', color='#94a3b8')

plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/lr_residual.png", dpi=100, bbox_inches='tight', facecolor='#0f172a')
plt.close()


# ─── MODEL 2: ANN ─────────────────────────────────────────────────────────────
print("\n=== Model 2: ANN ===")
tf.random.set_seed(42)

ann = keras.Sequential([
    layers.Input(shape=(6,)),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])
ann.compile(optimizer=keras.optimizers.Adam(0.001), loss='mse', metrics=['mae'])
early_stop = keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)

history_ann = ann.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=200, batch_size=32,
    callbacks=[early_stop], verbose=0
)
ann.save(f"{MODEL_DIR}/ann_model.h5")

y_pred_ann_scaled = ann.predict(X_test, verbose=0).ravel()
y_pred_ann = scaler_y.inverse_transform(y_pred_ann_scaled.reshape(-1,1)).ravel()
metrics_all['ANN'] = eval_metrics('ANN', y_test_orig, y_pred_ann)

# Loss curve
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')
ax.tick_params(colors='#94a3b8')
for spine in ax.spines.values(): spine.set_edgecolor('#334155')

ax.plot(history_ann.history['loss'], color='#38bdf8', label='Train Loss', linewidth=2)
ax.plot(history_ann.history['val_loss'], color='#f59e0b', label='Val Loss', linewidth=2)
ax.set_title('ANN — Training Loss Curve', color='#f1f5f9', fontsize=13)
ax.set_xlabel('Epoch', color='#94a3b8')
ax.set_ylabel('MSE Loss', color='#94a3b8')
ax.legend(facecolor='#1e293b', labelcolor='#f1f5f9')
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/ann_loss.png", dpi=100, bbox_inches='tight', facecolor='#0f172a')
plt.close()

# Save loss history
ann_loss_data = {
    'train': [float(v) for v in history_ann.history['loss']],
    'val':   [float(v) for v in history_ann.history['val_loss']]
}
with open(f"{MODEL_DIR}/ann_loss.json", 'w') as f:
    json.dump(ann_loss_data, f)


# ─── MODEL 3: RNN/LSTM ────────────────────────────────────────────────────────
print("\n=== Model 3: RNN/LSTM ===")
# Reshape for LSTM: (samples, timesteps, features) — treat each feature as 1 timestep
X_train_rnn = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
X_val_rnn   = X_val.reshape(X_val.shape[0], 1, X_val.shape[1])
X_test_rnn  = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

rnn = keras.Sequential([
    layers.Input(shape=(1, 6)),
    layers.LSTM(64, return_sequences=True),
    layers.Dropout(0.3),
    layers.LSTM(32),
    layers.Dropout(0.2),
    layers.Dense(16, activation='relu'),
    layers.Dense(1)
])
rnn.compile(optimizer=keras.optimizers.Adam(0.001), loss='mse', metrics=['mae'])

history_rnn = rnn.fit(
    X_train_rnn, y_train,
    validation_data=(X_val_rnn, y_val),
    epochs=150, batch_size=32,
    callbacks=[early_stop], verbose=0
)
rnn.save(f"{MODEL_DIR}/rnn_model.h5")

y_pred_rnn_scaled = rnn.predict(X_test_rnn, verbose=0).ravel()
y_pred_rnn = scaler_y.inverse_transform(y_pred_rnn_scaled.reshape(-1,1)).ravel()
metrics_all['RNN/LSTM'] = eval_metrics('RNN/LSTM', y_test_orig, y_pred_rnn)

# Loss curve
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')
ax.tick_params(colors='#94a3b8')
for spine in ax.spines.values(): spine.set_edgecolor('#334155')

ax.plot(history_rnn.history['loss'], color='#34d399', label='Train Loss', linewidth=2)
ax.plot(history_rnn.history['val_loss'], color='#f87171', label='Val Loss', linewidth=2)
ax.set_title('RNN/LSTM — Training Loss Curve', color='#f1f5f9', fontsize=13)
ax.set_xlabel('Epoch', color='#94a3b8')
ax.set_ylabel('MSE Loss', color='#94a3b8')
ax.legend(facecolor='#1e293b', labelcolor='#f1f5f9')
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/rnn_loss.png", dpi=100, bbox_inches='tight', facecolor='#0f172a')
plt.close()

rnn_loss_data = {
    'train': [float(v) for v in history_rnn.history['loss']],
    'val':   [float(v) for v in history_rnn.history['val_loss']]
}
with open(f"{MODEL_DIR}/rnn_loss.json", 'w') as f:
    json.dump(rnn_loss_data, f)


# ─── MODEL 4: K-Means Clustering ──────────────────────────────────────────────
print("\n=== Model 4: K-Means Clustering ===")

# Elbow method
inertia_list = []
silhouette_list = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia_list.append(km.inertia_)
    silhouette_list.append(silhouette_score(X_scaled, km.labels_))

# Best k by silhouette
best_k = K_range[np.argmax(silhouette_list)]
print(f"  Best K = {best_k} (silhouette={max(silhouette_list):.4f})")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
kmeans.fit(X_scaled)
joblib.dump(kmeans, f"{MODEL_DIR}/kmeans.pkl")

labels = kmeans.labels_
sil_score = silhouette_score(X_scaled, labels)
metrics_all['K-Means'] = {
    "K": best_k,
    "Inertia": round(kmeans.inertia_, 2),
    "Silhouette": round(sil_score, 4),
    "MAE": "N/A", "RMSE": "N/A", "R2": "N/A", "MAPE": "N/A"
}
print(f"  K-Means Silhouette: {sil_score:.4f}, Inertia: {kmeans.inertia_:.2f}")

# Elbow + cluster plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor('#0f172a')
for ax in axes:
    ax.set_facecolor('#1e293b')
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values(): spine.set_edgecolor('#334155')

axes[0].plot(list(K_range), inertia_list, 'o-', color='#38bdf8', linewidth=2, markersize=7)
axes[0].axvline(x=best_k, color='#f59e0b', linestyle='--', linewidth=2, label=f'Best K={best_k}')
axes[0].set_title('Elbow Method', color='#f1f5f9', fontsize=11)
axes[0].set_xlabel('Number of Clusters K', color='#94a3b8')
axes[0].set_ylabel('Inertia', color='#94a3b8')
axes[0].legend(facecolor='#1e293b', labelcolor='#f1f5f9')

axes[1].plot(list(K_range), silhouette_list, 's-', color='#a78bfa', linewidth=2, markersize=7)
axes[1].axvline(x=best_k, color='#f59e0b', linestyle='--', linewidth=2, label=f'Best K={best_k}')
axes[1].set_title('Silhouette Score vs K', color='#f1f5f9', fontsize=11)
axes[1].set_xlabel('Number of Clusters K', color='#94a3b8')
axes[1].set_ylabel('Silhouette Score', color='#94a3b8')
axes[1].legend(facecolor='#1e293b', labelcolor='#f1f5f9')

# Cluster scatter: Age vs Charges
colors_clust = plt.cm.Set1(np.linspace(0, 1, best_k))
for ci in range(best_k):
    mask = labels == ci
    axes[2].scatter(df['age'].values[mask], df['charges'].values[mask],
        color=colors_clust[ci], alpha=0.6, s=15, label=f'Cluster {ci}')
axes[2].set_title(f'K-Means Clusters (K={best_k})', color='#f1f5f9', fontsize=11)
axes[2].set_xlabel('Age', color='#94a3b8')
axes[2].set_ylabel('Charges (USD)', color='#94a3b8')
axes[2].legend(facecolor='#1e293b', labelcolor='#f1f5f9', markerscale=2, fontsize=8)

plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/kmeans.png", dpi=100, bbox_inches='tight', facecolor='#0f172a')
plt.close()

# Save cluster stats per cluster
cluster_stats = []
for ci in range(best_k):
    mask = labels == ci
    cluster_stats.append({
        'cluster': ci,
        'count': int(mask.sum()),
        'avg_charges': round(float(df['charges'].values[mask].mean()), 2),
        'avg_age': round(float(df['age'].values[mask].mean()), 1),
        'avg_bmi': round(float(df['bmi'].values[mask].mean()), 1),
        'smoker_pct': round(float((df['smoker'].values[mask] == 'yes').mean() * 100), 1)
    })
with open(f"{MODEL_DIR}/cluster_stats.json", 'w') as f:
    json.dump(cluster_stats, f)


# ─── MODEL 5: Backpropagation (NumPy Manual) ──────────────────────────────────
print("\n=== Model 5: Backpropagation (NumPy) ===")

class BackpropNN:
    def __init__(self, layer_sizes, lr=0.01):
        self.lr = lr
        self.weights = []
        self.biases  = []
        np.random.seed(42)
        for i in range(len(layer_sizes)-1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2/layer_sizes[i])
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_grad(self, z):
        return (z > 0).astype(float)

    def forward(self, X):
        self.zs, self.as_ = [], [X]
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            self.zs.append(z)
            a = self.relu(z) if i < len(self.weights)-1 else z
            self.as_.append(a)
        return a

    def backward(self, y_true):
        m   = y_true.shape[0]
        dA  = (self.as_[-1] - y_true.reshape(-1,1)) * 2 / m
        dws, dbs = [], []
        for i in reversed(range(len(self.weights))):
            if i < len(self.weights)-1:
                dZ = dA * self.relu_grad(self.zs[i])
            else:
                dZ = dA
            dW = self.as_[i].T @ dZ
            dB = dZ.mean(axis=0, keepdims=True)
            dA = dZ @ self.weights[i].T
            dws.insert(0, dW)
            dbs.insert(0, dB)
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * dws[i]
            self.biases[i]  -= self.lr * dbs[i]

    def fit(self, X, y, val_data=None, epochs=500, batch_size=32):
        m = X.shape[0]
        train_losses, val_losses = [], []
        for ep in range(epochs):
            idx = np.random.permutation(m)
            X_s, y_s = X[idx], y[idx]
            for start in range(0, m, batch_size):
                Xb = X_s[start:start+batch_size]
                yb = y_s[start:start+batch_size]
                self.forward(Xb)
                self.backward(yb)
            pred  = self.forward(X).ravel()
            tloss = np.mean((pred - y)**2)
            train_losses.append(float(tloss))
            if val_data:
                vpred = self.forward(val_data[0]).ravel()
                vloss = np.mean((vpred - val_data[1])**2)
                val_losses.append(float(vloss))
            if (ep+1) % 100 == 0:
                print(f"  Epoch {ep+1}/{epochs}  Loss={tloss:.4f}")
        return train_losses, val_losses

    def predict(self, X):
        return self.forward(X).ravel()

bp_model = BackpropNN([6, 64, 32, 16, 1], lr=0.005)
bp_train_loss, bp_val_loss = bp_model.fit(
    X_train, y_train,
    val_data=(X_val, y_val),
    epochs=500, batch_size=32
)

# Save weights
joblib.dump(bp_model.weights, f"{MODEL_DIR}/bp_weights.pkl")
joblib.dump(bp_model.biases, f"{MODEL_DIR}/bp_biases.pkl")

y_pred_bp_scaled = bp_model.predict(X_test)
y_pred_bp = scaler_y.inverse_transform(y_pred_bp_scaled.reshape(-1,1)).ravel()
metrics_all['Backpropagation'] = eval_metrics('Backpropagation', y_test_orig, y_pred_bp)

# Loss curve
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')
ax.tick_params(colors='#94a3b8')
for spine in ax.spines.values(): spine.set_edgecolor('#334155')
ax.plot(bp_train_loss, color='#f59e0b', label='Train Loss', linewidth=1.5, alpha=0.9)
ax.plot(bp_val_loss, color='#f87171', label='Val Loss', linewidth=1.5, alpha=0.9)
ax.set_title('Backpropagation — Convergence', color='#f1f5f9', fontsize=13)
ax.set_xlabel('Epoch', color='#94a3b8')
ax.set_ylabel('MSE Loss', color='#94a3b8')
ax.legend(facecolor='#1e293b', labelcolor='#f1f5f9')
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/bp_loss.png", dpi=100, bbox_inches='tight', facecolor='#0f172a')
plt.close()

bp_loss_data = {'train': bp_train_loss, 'val': bp_val_loss}
with open(f"{MODEL_DIR}/bp_loss.json", 'w') as f:
    json.dump(bp_loss_data, f)


# ─── Model Comparison Plot ─────────────────────────────────────────────────────
print("\nGenerating comparison plots...")

compare_models = {k: v for k, v in metrics_all.items() if k != 'K-Means'}

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor('#0f172a')
fig.suptitle('Model Performance Comparison', color='#f1f5f9', fontsize=14, fontweight='bold')
for ax in axes:
    ax.set_facecolor('#1e293b')
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values(): spine.set_edgecolor('#334155')

model_names = list(compare_models.keys())
short_names = ['LR', 'ANN', 'RNN', 'BP']
bar_colors  = ['#38bdf8', '#a78bfa', '#34d399', '#f59e0b']

mae_vals  = [compare_models[m]['MAE']  for m in model_names]
rmse_vals = [compare_models[m]['RMSE'] for m in model_names]
r2_vals   = [compare_models[m]['R2']   for m in model_names]

for ax, vals, title, color_list in [
    (axes[0], mae_vals,  'MAE (↓ better)',  bar_colors),
    (axes[1], rmse_vals, 'RMSE (↓ better)', bar_colors),
    (axes[2], r2_vals,   'R² Score (↑ better)', bar_colors)
]:
    bars = ax.bar(short_names, vals, color=color_list, alpha=0.85, edgecolor='#0f172a', linewidth=1.5)
    ax.set_title(title, color='#f1f5f9', fontsize=11)
    ax.set_ylabel('Score', color='#94a3b8')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
            f'{val:.2f}', ha='center', va='bottom', color='#f1f5f9', fontsize=9, fontweight='bold')
    for tick in ax.get_xticklabels():
        tick.set_color('#94a3b8')

plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/plots/comparison.png", dpi=120, bbox_inches='tight', facecolor='#0f172a')
plt.close()


# ─── Save all metrics ─────────────────────────────────────────────────────────
# Remove large arrays before saving
metrics_save = {}
for model, m in metrics_all.items():
    metrics_save[model] = {k: v for k, v in m.items() if k not in ['y_pred', 'y_test']}

with open(f"{MODEL_DIR}/metrics.json", 'w') as f:
    json.dump(metrics_save, f)

print("\n✅ All models trained and saved!")
print(json.dumps(metrics_save, indent=2))
