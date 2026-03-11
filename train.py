#!/usr/bin/env python3
"""
Train MANY seeds, pick top-K, and write ensemble_config.json
Run: python train.py
"""

import json
from pathlib import Path
from food_attractiveness_model_optimized import train_model
import numpy as np
from tensorflow import keras

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def tune_threshold(y_true, p, t_min=0.30, t_max=0.70, steps=201):
    best_t, best_acc = 0.5, 0.0
    for t in np.linspace(t_min, t_max, steps):
        acc = ((p >= t).astype(int) == y_true.astype(int)).mean()
        if acc > best_acc:
            best_acc, best_t = float(acc), float(t)
    return best_t, best_acc

questionnaire_folder = "Questionaire Images"
questionnaire_csv = "data_from_questionaire.csv"
instagram_folder = "Instagram Images [Original]"
instagram_csv = "data_from_intragram.csv"


SPLIT_SEED = 777
USE_EXTRA_FEATURES = True
CACHE_PATH = "pairs_cache_v4.npz"

SEEDS = [42, 123, 999, 7, 77, 2024, 2025, 888, 1001, 31415]
EPOCHS = 180
BATCH_SIZE = 16
VAL_SPLIT = 0.15
LR = 3e-4

TOP_K = 5

print("\n" + "=" * 70)
print("Training Food Attractiveness Models (Bagging/Ensemble)")
print("=" * 70 + "\n")

results = []
for s in SEEDS:
    out_model = f"food_model_seed{s}.h5"
    payload = train_model(
        questionnaire_folder, questionnaire_csv,
        instagram_folder, instagram_csv,
        output_model_path=out_model,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        val_split=VAL_SPLIT,
        lr=LR,
        seed=s,
        split_seed=SPLIT_SEED,
        use_extra_features=USE_EXTRA_FEATURES,
        cache_path=CACHE_PATH,
        force_rebuild_cache=False,
    )
    results.append(payload)

# เลือกตาม "ความแม่นบน val หลัง tune threshold" ก่อน แล้วค่อยดู AUC
results_sorted = sorted(results, key=lambda d: (d["val_acc_at_threshold"], d["best_val_auc"]), reverse=True)
best = results_sorted[:TOP_K]

cache = np.load(CACHE_PATH, allow_pickle=False)
X1 = cache["X1"].astype(np.float32)
X2 = cache["X2"].astype(np.float32)
M  = cache["M"].astype(np.float32)
y  = cache["y"].astype(np.float32)

# recreate the same stratified split used in train_model (split_seed fixed)
from sklearn.model_selection import train_test_split
strat_key = (np.argmax(M, axis=1).astype(str) + "_" + y.astype(int).astype(str))
idx = np.arange(len(y))
_, va_idx = train_test_split(idx, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=strat_key)

X1_va, X2_va, M_va, y_va = X1[va_idx], X2[va_idx], M[va_idx], y[va_idx]

# ---- Ensemble prediction on val (avg-logit) ----
logits = []
for d in best:
    model = keras.models.load_model(d["model_path"])  # FeatureAttention ถูก register แล้ว
    p = model.predict([X1_va, X2_va, M_va], verbose=0).reshape(-1)
    logits.append(logit(p))
p_ens = sigmoid(np.mean(np.stack(logits, axis=0), axis=0))

ens_t, ens_acc = tune_threshold(y_va, p_ens, 0.30, 0.70, 201)
print(f"\n[Ensemble] Tuned threshold on val: t={ens_t:.3f} | acc@t={ens_acc:.4f}")

print("\n" + "=" * 70)
print("Top models:")
for i, d in enumerate(best, 1):
    print(f"{i}. {d['model_path']} | AUC={d['best_val_auc']:.4f} | ACC@t={d['val_acc_at_threshold']:.4f} | t={d['best_threshold']:.3f}")
print("=" * 70)

cfg = {
    "split_seed": SPLIT_SEED,
    "use_extra_features": USE_EXTRA_FEATURES,
    "cache_path": CACHE_PATH,
    "top_k": TOP_K,
    "models": [
        {"path": d["model_path"], "threshold": d["best_threshold"], "val_auc": d["best_val_auc"], "val_acc_t": d["val_acc_at_threshold"], "seed": d["seed"]}
        for d in best
    ],
}
cfg["ensemble_threshold"] = ens_t
cfg["ensemble_val_acc_at_threshold"] = ens_acc



Path("ensemble_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nWrote ensemble_config.json")
print("Next: python predict.py\n")