import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, auc, classification_report,
                             roc_auc_score, precision_recall_curve, average_precision_score)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, LSTM, Bidirectional, Concatenate, Conv1D, LayerNormalization, Dropout, MultiHeadAttention, GlobalAveragePooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from scipy.stats import wilcoxon, f_oneway
import joblib
import warnings
warnings.filterwarnings("ignore")

n_runs = 5             
epochs = 10           
batch_size = 256
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)
random_seeds = [42 + i for i in range(n_runs)]

print("Loading dataset...")
train_df = pd.read_csv(r"path_of_the_training-set.csv")
test_df = pd.read_csv(r"path_of_the_testing-set.csv")
data = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

print("Preprocessing data...")

data = data.drop_duplicates().dropna()

X = data.drop(['label', 'attack_cat'], axis=1, errors='ignore')
y = data['label'] if 'label' in data.columns else data.iloc[:, -1]

for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

X_train, X_temp, y_train, y_temp = train_test_split(X_resampled, y_resampled, test_size=0.3, stratify=y_resampled, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

X_train_r = np.expand_dims(X_train, axis=2)
X_val_r = np.expand_dims(X_val, axis=2)
X_test_r = np.expand_dims(X_test, axis=2)

input_shape = (X_train_r.shape[1], 1)

def dense_atrous_spatial_pyramid(x):
    x1 = Conv1D(64, 3, dilation_rate=1, padding='same', activation='relu')(x)
    x2 = Conv1D(64, 3, dilation_rate=2, padding='same', activation='relu')(x)
    x3 = Conv1D(64, 3, dilation_rate=3, padding='same', activation='relu')(x)
    return Concatenate()([x1, x2, x3])

def conformer_block(x, num_heads=4, ff_dim=128):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=ff_dim)(x, x)
    attn_output = Dropout(0.2)(attn_output)
    out1 = LayerNormalization(epsilon=1e-6)(x + attn_output)

    ffn = tf.keras.Sequential([
        Dense(ff_dim, activation='relu'),
        Dense(x.shape[-1])
    ])
    ffn_output = ffn(out1)
    ffn_output = Dropout(0.2)(ffn_output)
    return LayerNormalization(epsilon=1e-6)(out1 + ffn_output)

def build_DAS_BiLSConformer(input_shape):
    inputs = Input(shape=input_shape)
    x = dense_atrous_spatial_pyramid(inputs)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = conformer_block(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)
    return model

def build_variant_without_conformer(input_shape):
    inputs = Input(shape=input_shape)
    x = dense_atrous_spatial_pyramid(inputs)
    x = Bidirectional(LSTM(64, return_sequences=False))(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    return Model(inputs, outputs)

def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob)
    avg_prec = average_precision_score(y_true, y_prob)
    false_alarm = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": avg_prec,
        "false_alarm_rate": false_alarm,
        "specificity": specificity,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)
    }

proposed_metrics = []
variant_metrics = []
history_list = []

for run_idx, seed in enumerate(random_seeds):
    print(f"\n--- RUN {run_idx+1}/{n_runs} (seed={seed}) ---")
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    model = build_DAS_BiLSConformer(input_shape)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train_r, y_train, validation_data=(X_val_r, y_val),
                        epochs=epochs, batch_size=batch_size,
                        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
                        verbose=0)
    history_list.append(history)
    y_prob = model.predict(X_test_r, verbose=0).ravel()
    y_pred = (y_prob > 0.5).astype(int)
    m = compute_metrics(y_test, y_pred, y_prob)
    proposed_metrics.append(m)
    print(f"Proposed model - run {run_idx+1} F1: {m['f1']:.4f}, ROC-AUC: {m['roc_auc']:.4f}")

    variant = build_variant_without_conformer(input_shape)
    variant.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
    variant.fit(X_train_r, y_train, validation_data=(X_val_r, y_val),
                epochs=epochs, batch_size=batch_size,
                callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
                verbose=0)
    y_prob_v = variant.predict(X_test_r, verbose=0).ravel()
    y_pred_v = (y_prob_v > 0.5).astype(int)
    mv = compute_metrics(y_test, y_pred_v, y_prob_v)
    variant_metrics.append(mv)
    print(f"Variant model  - run {run_idx+1} F1: {mv['f1']:.4f}, ROC-AUC: {mv['roc_auc']:.4f}")

def metrics_list_to_df(lst):
    df = pd.DataFrame(lst)
    return df

df_prop = metrics_list_to_df(proposed_metrics)
df_var = metrics_list_to_df(variant_metrics)
df_prop.to_csv(os.path.join(results_dir, "proposed_metrics.csv"), index=False)
df_var.to_csv(os.path.join(results_dir, "variant_metrics.csv"), index=False)

metrics_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate", "specificity"]
stat_results = []

print("\n=== Statistical Tests (Proposed vs Variant) ===")
for metric in metrics_names:
    a = df_prop[metric].values
    b = df_var[metric].values
    try:
        w_stat, w_p = wilcoxon(a, b)
    except Exception as e:
        w_stat, w_p = np.nan, np.nan
    try:
        f_stat, f_p = f_oneway(a, b)
    except Exception as e:
        f_stat, f_p = np.nan, np.nan

    stat_results.append({
        "metric": metric,
        "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else None,
        "wilcoxon_p": float(w_p) if not np.isnan(w_p) else None,
        "anova_f": float(f_stat) if not np.isnan(f_stat) else None,
        "anova_p": float(f_p) if not np.isnan(f_p) else None
    })
    print(f"{metric}: Wilcoxon p={w_p:.4g}, ANOVA p={f_p:.4g}")

pd.DataFrame(stat_results).to_csv(os.path.join(results_dir, "statistical_tests.csv"), index=False)

plot_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_alarm_rate", "specificity"]
combined = []
for df, label in [(df_prop, "Proposed"), (df_var, "Variant")]:
    tmp = df[plot_metrics].copy()
    tmp["model"] = label
    combined.append(tmp)
combo_df = pd.concat(combined, axis=0).reset_index(drop=True)
plt.figure(figsize=(12,6))
sns.boxplot(data=combo_df.melt(id_vars="model", var_name="metric", value_name="value"),
            x="metric", y="value", hue="model")
plt.xticks(rotation=30)
plt.title("Metric distributions across runs")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "metrics_boxplots.png"))
plt.close()

best_idx = int(df_prop['f1'].idxmax())
print(f"\nBest proposed run index (by F1): {best_idx}")

best_seed = random_seeds[best_idx]
tf.keras.utils.set_random_seed(best_seed)
best_model = build_DAS_BiLSConformer(input_shape)
best_model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
best_model.fit(X_train_r, y_train, validation_data=(X_val_r, y_val), epochs=epochs, batch_size=batch_size,
               callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)], verbose=0)
y_prob_best = best_model.predict(X_test_r, verbose=0).ravel()
y_pred_best = (y_prob_best > 0.5).astype(int)

fpr, tpr, _ = roc_curve(y_test, y_prob_best)
roc_auc_val = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc_val:.4f})')
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Best Proposed Run")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "roc_best_proposed.png"))
plt.close()

prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_prob_best)
pr_auc_val = average_precision_score(y_test, y_prob_best)
plt.figure()
plt.plot(rec_vals, prec_vals, label=f'PR (AP = {pr_auc_val:.4f})')
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Best Proposed Run")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "pr_best_proposed.png"))
plt.close()

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Best Proposed Run")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "confusion_best_proposed.png"))
plt.close()

best_history = history_list[best_idx]
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(best_history.history['loss'], label='train_loss')
plt.plot(best_history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.legend()
plt.subplot(1,2,2)
plt.plot(best_history.history['accuracy'], label='train_acc')
plt.plot(best_history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "train_val_curves_best_run.png"))
plt.close()

print("\nClassification report for best proposed run:")
print(classification_report(y_test, y_pred_best))
with open(os.path.join(results_dir, "classification_report_best_proposed.txt"), "w") as f:
    f.write(classification_report(y_test, y_pred_best))

summary = pd.DataFrame({
    "metric": plot_metrics,
    "proposed_mean": df_prop[plot_metrics].mean().values,
    "proposed_std": df_prop[plot_metrics].std().values,
    "variant_mean": df_var[plot_metrics].mean().values,
    "variant_std": df_var[plot_metrics].std().values
})
summary.to_csv(os.path.join(results_dir, "summary_metrics.csv"), index=False)

print(f"\nAll results saved to the '{results_dir}' directory.")
print("Key files: proposed_metrics.csv, variant_metrics.csv, statistical_tests.csv, summary_metrics.csv, and plots.")
