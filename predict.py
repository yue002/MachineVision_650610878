#!/usr/bin/env python3
"""
Predict with ensemble_config.json
Writes Winner into test.csv (overwrite).
Run: python predict.py
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from tensorflow import keras

from food_attractiveness_model_optimized import build_image_index, FeatureExtractor, menu_onehot, FeatureAttention

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def main():
    cfg_path = Path("ensemble_config.json")
    if not cfg_path.exists():
        raise FileNotFoundError("ensemble_config.json not found. Run python train.py first.")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    models_cfg = cfg["models"]
    use_extra = bool(cfg.get("use_extra_features", True))

    test_images_folder = "Test Images"
    test_csv_path = "test.csv"
    output_csv_path = "test.csv"

    if not Path(test_images_folder).exists():
        raise FileNotFoundError(f"Missing folder: {test_images_folder}")
    if not Path(test_csv_path).exists():
        raise FileNotFoundError(f"Missing file: {test_csv_path}")

    print("=" * 70)
    print("PREDICTING TEST SET (ENSEMBLE)")
    print("=" * 70)
    print("\n[1/3] Loading models...")

    loaded = []
    thresholds = []
    for m in models_cfg:
        mp = m["path"]
        if not Path(mp).exists():
            raise FileNotFoundError(f"Missing model: {mp}")
        model = keras.models.load_model(mp, custom_objects={"FeatureAttention": FeatureAttention})
        loaded.append(model)
        thresholds.append(float(m.get("threshold", 0.5)))
        print(f"  ✓ {mp} | t={float(m.get('threshold',0.5)):.3f} | val_auc={m.get('val_auc')}")
    # ถ้า train.py tune ensemble_threshold ไว้ ให้ใช้ค่านั้น
    t_ens = float(cfg.get("ensemble_threshold", float(np.mean(thresholds)) if thresholds else 0.5))
    print(f"  -> Ensemble threshold (mean): {t_ens:.3f}")

    img_index = build_image_index(test_images_folder)
    fe = FeatureExtractor(img_index, use_extra=use_extra)

    print("\n[2/3] Loading test data...")
    df = pd.read_csv(test_csv_path)
    for c in ["Image 1", "Image 2"]:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in {test_csv_path}")
    has_menu = ("Menu" in df.columns)

    print("[3/3] Extracting features + predicting...")
    X1, X2, M, ok = [], [], [], []
    fd = int(loaded[0].inputs[0].shape[-1])

    for i, row in df.iterrows():
        f1 = fe.extract_features(row["Image 1"])
        f2 = fe.extract_features(row["Image 2"])
        if f1 is None or f2 is None:
            ok.append(False)
            X1.append(np.zeros((fd,), dtype=np.float32))
            X2.append(np.zeros((fd,), dtype=np.float32))
            M.append(np.zeros((5,), dtype=np.float32))
            continue
        ok.append(True)
        X1.append(f1)
        X2.append(f2)
        M.append(menu_onehot(row["Menu"]) if has_menu else np.zeros((5,), dtype=np.float32))

        if (i + 1) % 10 == 0:
            print(f"  processed {i+1}/{len(df)}")

    X1 = np.stack(X1).astype(np.float32)
    X2 = np.stack(X2).astype(np.float32)
    M  = np.stack(M).astype(np.float32)
    ok = np.array(ok, dtype=bool)

    # avg-logit ensemble
    logits = []
    for model in loaded:
        p = model.predict([X1, X2, M], verbose=0).reshape(-1)
        logits.append(logit(p))
    p_ens = sigmoid(np.mean(np.stack(logits, axis=0), axis=0))

    winner = np.ones((len(df),), dtype=int)
    winner[ok] = np.where(p_ens[ok] >= t_ens, 1, 2)

    df["Winner"] = winner
    df.to_csv(output_csv_path, index=False)

    print("\n✓ Prediction completed!")
    print(f"  Saved to: {output_csv_path}")
    print(f"  Missing image rows defaulted to Winner=1: {(~ok).sum()}")
    print(f"  Image 1 winners: {(winner == 1).sum()}")
    print(f"  Image 2 winners: {(winner == 2).sum()}")
    print(f"  Ensemble threshold used: {t_ens:.3f}")

if __name__ == "__main__":
    main()