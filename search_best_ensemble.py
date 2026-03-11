import numpy as np
from itertools import combinations
from tensorflow import keras
from sklearn.model_selection import train_test_split
from food_attractiveness_model_optimized import FeatureAttention

CACHE_PATH = "pairs_cache_v4.npz"
VAL_SPLIT = 0.15
SPLIT_SEED = 777

CANDIDATES = [
    "food_model_seed2024.h5",
    "food_model_seed2025.h5",
    "food_model_seed77.h5",
    "food_model_seed31415.h5",
    "food_model_seed123.h5",
]

def sigmoid(x):
    return 1/(1+np.exp(-x))

def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))

def tune_threshold(y_true, p, t_min=0.30, t_max=0.70, steps=201):
    best_t, best_acc = 0.5, 0.0
    for t in np.linspace(t_min, t_max, steps):
        acc = ((p >= t).astype(int) == y_true.astype(int)).mean()
        if acc > best_acc:
            best_acc, best_t = float(acc), float(t)
    return best_t, best_acc

# load val split from cache
cache = np.load(CACHE_PATH, allow_pickle=False)
X1 = cache["X1"].astype(np.float32)
X2 = cache["X2"].astype(np.float32)
M  = cache["M"].astype(np.float32)
y  = cache["y"].astype(np.float32)

strat_key = (np.argmax(M, axis=1).astype(str) + "_" + y.astype(int).astype(str))
idx = np.arange(len(y))
_, va_idx = train_test_split(idx, test_size=VAL_SPLIT, random_state=SPLIT_SEED, stratify=strat_key)

X1_va, X2_va, M_va, y_va = X1[va_idx], X2[va_idx], M[va_idx], y[va_idx]

def eval_subset(paths):
    models = [keras.models.load_model(p, custom_objects={"FeatureAttention": FeatureAttention}) for p in paths]
    logits = []
    for m in models:
        p = m.predict([X1_va, X2_va, M_va], verbose=0).reshape(-1)
        logits.append(logit(p))
    p_ens = sigmoid(np.mean(np.stack(logits, axis=0), axis=0))
    t, acc = tune_threshold(y_va, p_ens)
    return t, acc

best = {"paths": None, "t": None, "acc": -1}

for k in range(1, len(CANDIDATES)+1):
    for subset in combinations(CANDIDATES, k):
        t, acc = eval_subset(list(subset))
        if acc > best["acc"]:
            best = {"paths": subset, "t": t, "acc": acc}
        print(f"k={k} subset={subset} -> acc={acc:.4f} t={t:.3f}")

print("\nBEST:")
print(best)