

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------
# Constants / Menu encoding
# -----------------------------
MENUS = ["Sushi", "Ramen", "Burger", "Pizza", "Dessert"]
MENU_TO_IDX = {m: i for i, m in enumerate(MENUS)}
MENU_DIM = len(MENUS)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def menu_onehot(menu: str) -> np.ndarray:
    m = str(menu)
    v = np.zeros((MENU_DIM,), dtype=np.float32)
    if m in MENU_TO_IDX:
        v[MENU_TO_IDX[m]] = 1.0
    return v


def build_image_index(*roots: str) -> Dict[str, str]:
    """
    Scan all roots recursively and map filename -> full path.
    Keeps the first found, warns if duplicates exist.
    """
    index: Dict[str, str] = {}
    dups: Dict[str, List[str]] = {}

    for r in roots:
        root = Path(r)
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                name = p.name
                if name in index:
                    dups.setdefault(name, [index[name]]).append(str(p))
                else:
                    index[name] = str(p)

    if dups:
        print(f"[WARN] Duplicate filenames found: {len(dups)} (showing up to 5) -> {list(dups.keys())[:5]}")
        index["_dups"] = str(len(dups))

    return index


def resolve_image_path(name_or_path: str, index: Dict[str, str]) -> Optional[str]:
    if name_or_path is None:
        return None
    base = Path(str(name_or_path)).name
    return index.get(base, None)


# -----------------------------
# Feature extractor (BASE 20 + OPTIONAL EXTRA)
# -----------------------------
class FeatureExtractor:
    def __init__(self, image_index: Dict[str, str], target_size=(224, 224), use_extra: bool = True):
        self.index = image_index
        self.target_size = target_size
        self.use_extra = use_extra
        self._feat_cache: Dict[str, np.ndarray] = {}

    def load_image(self, filename: str) -> Optional[np.ndarray]:
        path = resolve_image_path(filename, self.index)
        if path is None:
            return None
        img = cv2.imread(path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        return img

    @staticmethod
    def _colorfulness(rgb01: np.ndarray) -> float:
        """Hasler & Süsstrunk colorfulness metric (approx)."""
        rgb = (rgb01 * 255.0).astype(np.float32)
        R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        rg = np.abs(R - G)
        yb = np.abs(0.5 * (R + G) - B)
        return float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))

    def extract_features(self, filename: str) -> Optional[np.ndarray]:
        base = Path(str(filename)).name
        if base in self._feat_cache:
            return self._feat_cache[base]

        image = self.load_image(base)
        if image is None:
            return None

        feats: List[float] = []

        # 1-3: mean RGB
        feats.extend(np.mean(image, axis=(0, 1)).tolist())

        hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

        # 4: saturation mean
        feats.append(float(np.mean(hsv[:, :, 1])))
        # 5: brightness mean
        feats.append(float(np.mean(image)))
        # 6: contrast (std of gray)
        gray = np.mean(image, axis=2)
        feats.append(float(np.std(gray)))

        # edges
        edges = cv2.Canny((image * 255).astype(np.uint8), 100, 200)
        edge_mean = float(np.mean(edges) / 255.0)

        # 7: edge density
        feats.append(edge_mean)
        # 8: hue variation
        feats.append(float(np.std(hsv[:, :, 0])))
        # 9: saturation std
        feats.append(float(np.std(hsv[:, :, 1])))

        # 10-12: histogram summary per channel
        for c in range(3):
            hist = np.histogram(image[:, :, c], bins=8, range=(0.0, 1.0))[0].astype(np.float32)
            feats.append(float(np.mean(hist[:4])))

        # 13: mean luminance histogram count
        hist_g = np.histogram(gray, bins=8, range=(0.0, 1.0))[0].astype(np.float32)
        feats.append(float(np.mean(hist_g)))

        # 14: texture energy
        gray_u8 = (gray * 255).astype(np.uint8)
        gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
        texture_energy = float(np.mean(np.sqrt(gx**2 + gy**2)) / 255.0)
        feats.append(texture_energy)

        # 15: edge intensity
        feats.append(edge_mean)

        # 16-17: focus center
        y_coords, x_coords = np.where(gray > np.mean(gray))
        if len(y_coords) > 0:
            center_y = float(np.mean(y_coords) / gray.shape[0])
            center_x = float(np.mean(x_coords) / gray.shape[1])
        else:
            center_y, center_x = 0.5, 0.5
        feats.append(center_y)
        feats.append(center_x)

        # 18-20: std RGB
        feats.append(float(np.std(image[:, :, 0])))
        feats.append(float(np.std(image[:, :, 1])))
        feats.append(float(np.std(image[:, :, 2])))

        # Extra features (to push accuracy)
        if self.use_extra:
            lap = cv2.Laplacian(gray_u8, cv2.CV_64F).var()
            feats.append(float(lap / 1000.0))        # 21 sharpness
            feats.append(float(1.0 / (1.0 + lap)))   # 22 blur-ish
            feats.append(self._colorfulness(image) / 100.0)  # 23 colorfulness
            feats.append(float(np.mean(gray >= 0.98)))       # 24 highlight clip
            feats.append(float(np.mean(gray <= 0.02)))       # 25 shadow clip
            h = np.histogram(gray, bins=32, range=(0.0, 1.0))[0].astype(np.float32)
            p = h / (h.sum() + 1e-8)
            ent = -np.sum(p * np.log(p + 1e-8))
            feats.append(float(ent / 5.0))                  # 26 entropy

            h_, w_ = gray.shape
            cx0, cx1 = int(w_ * 0.33), int(w_ * 0.66)
            cy0, cy1 = int(h_ * 0.33), int(h_ * 0.66)
            center = gray[cy0:cy1, cx0:cx1]
            border = np.concatenate([
                gray[:cy0, :].ravel(),
                gray[cy1:, :].ravel(),
                gray[cy0:cy1, :cx0].ravel(),
                gray[cy0:cy1, cx1:].ravel(),
            ])
            feats.append(float((center.std() + 1e-6) / (border.std() + 1e-6)))  # 27 thirds-contrast
            feats.append(float(np.percentile(hsv[:, :, 1], 90)))                # 28 sat p90
            feats.append(float(np.percentile(gray, 90)))                        # 29 bright p90
            ec = edges[cy0:cy1, cx0:cx1]
            feats.append(float(np.mean(ec) / 255.0))                            # 30 center-edge density

        vec = np.array(feats, dtype=np.float32)
        self._feat_cache[base] = vec
        return vec


@keras.utils.register_keras_serializable(package="Food")
class FeatureAttention(layers.Layer):
    def __init__(self, feature_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.feature_dim = feature_dim
        self.fc = layers.Dense(feature_dim, activation="tanh")
        self.att = layers.Dense(feature_dim, activation="softmax")

    def call(self, x):
        w = self.att(self.fc(x))
        return x * w


def build_ranker(feature_dim: int, menu_dim: int = MENU_DIM, lr: float = 3e-4) -> keras.Model:
    f1_in = keras.Input(shape=(feature_dim,), name="feat1")
    f2_in = keras.Input(shape=(feature_dim,), name="feat2")
    menu_in = keras.Input(shape=(menu_dim,), name="menu")

    norm = layers.Normalization(axis=-1, name="feat_norm")
    f1 = norm(f1_in)
    f2 = norm(f2_in)

    f1m = layers.Concatenate()([f1, menu_in])
    f2m = layers.Concatenate()([f2, menu_in])

    att1 = FeatureAttention(feature_dim + menu_dim, name="att1")(f1m)
    att2 = FeatureAttention(feature_dim + menu_dim, name="att2")(f2m)

    tower = keras.Sequential(
        [
            layers.Dense(256, activation="swish"),
            layers.BatchNormalization(),
            layers.Dropout(0.12),
            layers.Dense(128, activation="swish"),
            layers.BatchNormalization(),
            layers.Dropout(0.10),
            layers.Dense(64, activation="swish"),
            layers.Dense(1, name="score"),
        ],
        name="shared_tower",
    )

    s1 = tower(att1)
    s2 = tower(att2)
    diff = layers.Subtract(name="score_diff")([s1, s2])
    p = layers.Activation("sigmoid", name="p_img1_wins")(diff)

    model = keras.Model(inputs=[f1_in, f2_in, menu_in], outputs=p, name="food_ranker")
    opt = keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0)
    model.compile(
        optimizer=opt,
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="acc"), keras.metrics.AUC(name="auc")],
    )
    model._feat_norm = norm  # type: ignore
    return model


def _safe_vote_weight(df: pd.DataFrame) -> np.ndarray:
    if {"Num Voter", "Num Vote 1", "Num Vote 2"}.issubset(df.columns):
        nv = pd.to_numeric(df["Num Voter"], errors="coerce").fillna(1).clip(lower=1)
        v1 = pd.to_numeric(df["Num Vote 1"], errors="coerce").fillna(0)
        v2 = pd.to_numeric(df["Num Vote 2"], errors="coerce").fillna(0)
        margin = (v1 - v2).abs() / nv
        w = np.clip(margin.to_numpy(np.float32), 0.2, 1.0)
        w = np.nan_to_num(w, nan=0.5, posinf=1.0, neginf=0.5)
        return w
    return np.ones((len(df),), dtype=np.float32)


def _tune_threshold(y_true: np.ndarray, p: np.ndarray, t_min=0.30, t_max=0.70, steps=161) -> Tuple[float, float]:
    best_t, best_acc = 0.5, 0.0
    ts = np.linspace(t_min, t_max, steps)
    yt = y_true.astype(int)
    for t in ts:
        acc = ((p >= t).astype(int) == yt).mean()
        if acc > best_acc:
            best_acc = float(acc)
            best_t = float(t)
    return best_t, best_acc


def prepare_pairs(
    questionnaire_folder: str,
    questionnaire_csv: str,
    instagram_folder: Optional[str] = None,
    instagram_csv: Optional[str] = None,
    *,
    use_extra_features: bool = True,
    cache_path: str = "pairs_cache_v4.npz",
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    cache_file = Path(cache_path)
    if cache_file.exists() and not force_rebuild:
        data = np.load(str(cache_file), allow_pickle=False)
        return (
            data["X1"].astype(np.float32),
            data["X2"].astype(np.float32),
            data["M"].astype(np.float32),
            data["y"].astype(np.float32),
            data["w"].astype(np.float32),
            int(data["feature_dim"]),
        )

    dfq = pd.read_csv(questionnaire_csv)
    dfq["source"] = "q"
    dfs = [dfq]
    if instagram_folder and instagram_csv and Path(instagram_csv).exists():
        dfi = pd.read_csv(instagram_csv)
        dfi["source"] = "ig"
        dfs.append(dfi)

    df = pd.concat(dfs, ignore_index=True)
    for c in ["Image 1", "Image 2", "Menu", "Winner"]:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}'")

    roots = [questionnaire_folder]
    if instagram_folder:
        roots.append(instagram_folder)
    img_index = build_image_index(*roots)
    fe = FeatureExtractor(img_index, use_extra=use_extra_features)

    weights = _safe_vote_weight(df)

    X1_list, X2_list, M_list, y_list, w_list = [], [], [], [], []
    for i, row in df.iterrows():
        f1 = fe.extract_features(row["Image 1"])
        f2 = fe.extract_features(row["Image 2"])
        if f1 is None or f2 is None:
            continue
        M_list.append(menu_onehot(row["Menu"]))
        winner = int(row["Winner"]) if str(row["Winner"]).strip() != "" else 0
        y_list.append(1.0 if winner == 1 else 0.0)
        X1_list.append(f1)
        X2_list.append(f2)
        w_list.append(float(weights[i]))

    X1 = np.stack(X1_list).astype(np.float32)
    X2 = np.stack(X2_list).astype(np.float32)
    M  = np.stack(M_list).astype(np.float32)
    y  = np.array(y_list, dtype=np.float32)
    w  = np.array(w_list, dtype=np.float32)

    feature_dim = int(X1.shape[1])

    # swap augmentation
    X1_sw, X2_sw = X2.copy(), X1.copy()
    M_sw = M.copy()
    y_sw = 1.0 - y
    w_sw = w.copy()

    X1 = np.vstack([X1, X1_sw])
    X2 = np.vstack([X2, X2_sw])
    M  = np.vstack([M,  M_sw])
    y  = np.hstack([y,  y_sw])
    w  = np.hstack([w,  w_sw])

    np.savez_compressed(str(cache_file), X1=X1, X2=X2, M=M, y=y, w=w, feature_dim=feature_dim)
    return X1, X2, M, y, w, feature_dim


def train_model(
    questionnaire_folder: str,
    questionnaire_csv: str,
    instagram_folder: Optional[str] = None,
    instagram_csv: Optional[str] = None,
    *,
    output_model_path: str = "food_model.h5",
    epochs: int = 180,
    batch_size: int = 16,
    val_split: float = 0.15,
    lr: float = 3e-4,
    seed: int = 42,
    split_seed: int = 777,
    use_extra_features: bool = True,
    cache_path: str = "pairs_cache_v4.npz",
    force_rebuild_cache: bool = False,
) -> Dict:
    np.random.seed(seed)
    tf.random.set_seed(seed)

    print("=" * 70)
    print(f"TRAINING (seed={seed} split_seed={split_seed} extra={use_extra_features})")
    print("=" * 70)

    X1, X2, M, y, w, feature_dim = prepare_pairs(
        questionnaire_folder, questionnaire_csv, instagram_folder, instagram_csv,
        use_extra_features=use_extra_features,
        cache_path=cache_path,
        force_rebuild=force_rebuild_cache,
    )

    strat_key = (np.argmax(M, axis=1).astype(str) + "_" + y.astype(int).astype(str))
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=val_split, random_state=split_seed, stratify=strat_key)

    X1_tr, X2_tr, M_tr, y_tr, w_tr = X1[tr_idx], X2[tr_idx], M[tr_idx], y[tr_idx], w[tr_idx]
    X1_va, X2_va, M_va, y_va, w_va = X1[va_idx], X2[va_idx], M[va_idx], y[va_idx], w[va_idx]

    model = build_ranker(feature_dim=feature_dim, menu_dim=MENU_DIM, lr=lr)
    model._feat_norm.adapt(np.vstack([X1_tr, X2_tr]))  # type: ignore

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=6, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(output_model_path, monitor="val_auc", mode="max", save_best_only=True),
    ]

    hist = model.fit(
        [X1_tr, X2_tr, M_tr],
        y_tr,
        sample_weight=w_tr,
        validation_data=([X1_va, X2_va, M_va], y_va, w_va),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        callbacks=callbacks,
    )

    best_val_auc = float(max(hist.history.get("val_auc", [0.0])))
    best_val_acc = float(max(hist.history.get("val_acc", [0.0])))

    p_va = model([X1_va, X2_va, M_va], training=False).numpy().reshape(-1)
    best_t, best_acc_t = _tune_threshold(y_va, p_va)

    th_path = Path(output_model_path).with_suffix(".threshold.json")
    payload = {
        "model_path": output_model_path,
        "best_threshold": best_t,
        "val_acc_at_threshold": best_acc_t,
        "best_val_auc": best_val_auc,
        "best_val_acc": best_val_acc,
        "seed": seed,
        "split_seed": split_seed,
        "val_split": val_split,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "feature_dim": feature_dim,
        "use_extra_features": use_extra_features,
        "cache_path": cache_path,
    }
    th_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n✓ Training completed.")
    print(f"Best Val AUC: {best_val_auc:.4f}")
    print(f"Best Val ACC: {best_val_acc:.4f}")
    print(f"Best threshold: {best_t:.3f} | val_acc@t: {best_acc_t:.4f}")
    print(f"Saved: {output_model_path}")
    print(f"Saved: {th_path}")

    return payload