"""
Script de Entrenamiento de Lengua de Señas Peruana (LSP) para Google Colab / Local.
Entrena CompactLSPModel (CNN 1D + Bi-GRU + Atención + Velocidad Temporal Δx)
sobre secuencias de landmarks normalizadas por tamaño de palma (30 x 138) con
data augmentation anatómico, enmascarado temporal, pesos por clase, label smoothing,
gradient clipping, early stopping y reporte completo de métricas y gráficas.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

try:
    from src.model import CompactLSPModel
    from src.landmark_extractor import normalize_lsp_sequence
except ImportError:
    import torch.nn.functional as F

    def normalize_lsp_sequence(seq: np.ndarray) -> np.ndarray:
        out = np.asarray(seq, dtype=np.float32).copy()
        for t in range(out.shape[0]):
            for start in (0, 63):
                block = out[t, start : start + 63].reshape(21, 3)
                palm_len = float(np.linalg.norm(block[9]))
                if palm_len > 1e-4 and float(np.max(np.abs(block))) < 1.2:
                    palm_scale = max(palm_len, 0.05)
                    out[t, start : start + 63] = np.clip(
                        (block / palm_scale).flatten(), -4.0, 4.0
                    )
        return out

    class CompactLSPModel(nn.Module):
        def __init__(self, num_classes, input_dim=138, hidden_dim=96, dropout=0.45, use_velocity=True):
            super().__init__()
            self.use_velocity = use_velocity
            eff_dim = input_dim * 2 if use_velocity else input_dim
            self.in_norm = nn.LayerNorm(eff_dim)
            self.conv = nn.Sequential(
                nn.Conv1d(eff_dim, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(
                input_size=128,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            self.attention = nn.Sequential(
                nn.Linear(hidden_dim * 2, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 2, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            if x.dim() == 5:
                b, s = x.shape[0], x.shape[1]
                x = x.view(b, s, -1)
            if self.use_velocity:
                vel = torch.zeros_like(x)
                vel[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
                x = torch.cat([x, vel], dim=-1)
            x = self.in_norm(x)
            x = x.transpose(1, 2)
            x = self.conv(x)
            x = x.transpose(1, 2)
            gru_out, _ = self.gru(x)
            attn_weights = F.softmax(self.attention(gru_out), dim=1)
            context = torch.sum(attn_weights * gru_out, dim=1)
            return self.classifier(context)


# ==============================================================================
# 1. DATASET Y AUGMENTATION ANATÓMICO SOBRE LANDMARKS NORMALIZADOS
# ==============================================================================
def _rotate_xy_blocks(seq: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rota suavemente las coordenadas (x, y) de cada bloque de 3D landmarks."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out = seq.copy()
    num_pts = out.shape[1] // 3
    reshaped = out.reshape(out.shape[0], num_pts, 3)
    x = reshaped[:, :, 0].copy()
    y = reshaped[:, :, 1].copy()
    reshaped[:, :, 0] = c * x - s * y
    reshaped[:, :, 1] = s * x + c * y
    return reshaped.reshape(out.shape)


def _time_warp_sequence(seq: np.ndarray) -> np.ndarray:
    """Aplica estiramiento/compresión temporal manteniendo longitud fija T."""
    t_len = seq.shape[0]
    speed = np.random.uniform(0.80, 1.20)
    new_len = max(6, int(round(t_len * speed)))
    src_idx = np.linspace(0, t_len - 1, new_len)
    dst_idx = np.linspace(0, new_len - 1, t_len)
    warped = np.empty_like(seq)
    for col in range(seq.shape[1]):
        interp_mid = np.interp(src_idx, np.arange(t_len), seq[:, col])
        warped[:, col] = np.interp(dst_idx, np.arange(new_len), interp_mid)
    return warped


class LSPDataset(Dataset):
    def __init__(self, samples, labels, augment=False):
        self.samples = samples
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx].astype(np.float32).copy()  # shape: (T, D)
        y = self.labels[idx]

        if self.augment:
            if np.random.rand() < 0.6:
                x = _time_warp_sequence(x)
            if np.random.rand() < 0.65:
                angle = np.deg2rad(np.random.uniform(-12.0, 12.0))
                x = _rotate_xy_blocks(x, angle)
            scale = np.random.uniform(0.92, 1.08)
            x[:, :126] = x[:, :126] * scale
            if x.shape[1] == 138:
                shift = np.random.uniform(-0.05, 0.05, size=(1, 12)).astype(np.float32)
                x[:, 126:138] = np.clip(x[:, 126:138] + shift, -3.0, 3.0)
            noise = np.random.normal(0.0, 0.025, x.shape).astype(np.float32)
            x = x + noise
            # Enmascarado temporal ligero (SpecAugment) para evitar memorización por frame
            if np.random.rand() < 0.35 and x.shape[0] >= 10:
                mask_len = np.random.randint(2, 5)
                start_f = np.random.randint(0, x.shape[0] - mask_len + 1)
                x[start_f : start_f + mask_len, :] = 0.0

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# ==============================================================================
# 2. GRÁFICAS DE EVALUACIÓN (SIN DEPENDENCIA DE DISPLAY)
# ==============================================================================
def _save_evaluation_plots(history, cm, classes, output_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[!] matplotlib no disponible; se omiten gráficas PNG.")
        return

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Curvas de Pérdida (LSP PUCP)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].set_title("Exactitud Entrenamiento vs Validación")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close(fig)

    fig_cm, ax = plt.subplots(figsize=(max(8, len(classes) * 0.45), max(7, len(classes) * 0.4)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig_cm.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase Real")
    ax.set_title("Matriz de Confusión - Test (LSP PUCP)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig_cm)


# ==============================================================================
# 3. PIPELINE DE ENTRENAMIENTO CON SPLIT 70 / 15 / 15 Y EARLY STOPPING
# ==============================================================================
def train_model(
    dataset_path="data/lsp_pucp_dataset.npz",
    output_dir="models_lsp",
    epochs=100,
    batch_size=32,
    lr=1.5e-3,
    patience=20,
    hidden_dim=96,
    dropout=0.45,
    use_velocity=True,
    include_classes=None,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Entrenando CompactLSPModel en: {device}")

    data = np.load(dataset_path, allow_pickle=True)
    X = data["samples"].astype(np.float32)  # (N, seq_len, input_dim)
    y_raw = data["labels"]

    if include_classes is not None:
        allowed = set(include_classes)
        mask = np.array([lbl in allowed for lbl in y_raw], dtype=bool)
        X = X[mask]
        y_raw = y_raw[mask]

    # Normalizar automáticamente si las manos están en escala cruda sin dividir por tamaño de palma
    palm_normalized = False
    if X.shape[2] >= 126 and float(np.abs(X[:, :, :126]).mean()) < 0.15:
        X = np.stack([normalize_lsp_sequence(seq) for seq in X], axis=0).astype(np.float32)
        palm_normalized = True
        print(f"[*] Normalización de palma aplicada -> media abs manos: {np.abs(X[:, :, :126]).mean():.4f}")

    seq_len = int(X.shape[1])
    input_dim = int(X.shape[2])

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = le.classes_.tolist()
    num_classes = len(classes)
    print(f"[*] Clases ({num_classes}): {classes}")
    print(f"[*] Muestras totales: {len(X)} | Tensor por muestra: ({seq_len}, {input_dim})")

    # Split estratificado 70% train / 15% val / 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"[*] Partición -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    train_ds = LSPDataset(X_train, y_train, augment=True)
    val_ds = LSPDataset(X_val, y_val, augment=False)
    test_ds = LSPDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Ponderación inversa a la frecuencia de clase
    class_counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    class_weights = len(y_train) / (num_classes * np.maximum(class_counts, 1.0))
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = CompactLSPModel(
        num_classes=num_classes,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        use_velocity=use_velocity,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Parámetros entrenables: {num_params:,} (use_velocity={use_velocity}, dropout={dropout})")

    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    weights_out = os.path.join(output_dir, "best_model.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss_sum += loss.item() * len(by)
            tr_correct += (logits.argmax(dim=-1) == by).sum().item()
            tr_total += len(by)

        scheduler.step()
        train_loss = tr_loss_sum / max(1, tr_total)
        train_acc = tr_correct / max(1, tr_total)

        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                val_loss_sum += loss.item() * len(by)
                val_correct += (logits.argmax(dim=-1) == by).sum().item()
                val_total += len(by)

        val_loss = val_loss_sum / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), weights_out)
        else:
            epochs_no_improve += 1

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Época [{epoch:03d}/{epochs:03d}] | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% "
                f"(Mejor: {best_val_acc*100:.1f}% en Ep #{best_epoch})"
            )

        if epochs_no_improve >= patience:
            print(f"[*] Early Stopping activado en la época {epoch} (paciencia={patience}).")
            break

    # Evaluación final en conjunto de prueba (Test) con el mejor checkpoint
    model.load_state_dict(torch.load(weights_out, map_location=device))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            preds = model(bx).argmax(dim=-1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(by.numpy().tolist())

    test_acc = float(accuracy_score(y_true, y_pred))
    test_f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cls_report = classification_report(
        y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    np.save(os.path.join(output_dir, "label_encoder_classes.npy"), le.classes_)
    config = {
        "architecture": "CompactLSPModel",
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "use_velocity": use_velocity,
        "palm_normalized": palm_normalized,
        "seq_len": seq_len,
        "num_classes": num_classes,
        "num_parameters": int(num_params),
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "test_acc": test_acc,
        "test_f1_macro": test_f1_macro,
        "classes": classes,
        "dataset_sources": ["PUCP Aprendo en Casa 2020 (HDOAGH)", "PUCP-DGI156 (OJYYYS)"],
    }
    with open(os.path.join(output_dir, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    metrics_report = {
        "summary": {
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "best_epoch": int(best_epoch),
            "best_val_acc": float(best_val_acc),
            "test_acc": test_acc,
            "test_f1_macro": test_f1_macro,
        },
        "per_class": cls_report,
        "history": history,
    }
    with open(os.path.join(output_dir, "metrics_report.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2, ensure_ascii=False)

    _save_evaluation_plots(history, cm, classes, output_dir)

    print(f"\n[ÉXITO] Modelo LSP exportado en: {output_dir}")
    print(f"  Mejor Val Acc: {best_val_acc*100:.2f}% (Época {best_epoch})")
    print(f"  Test Acc:      {test_acc*100:.2f}% | Test F1-Macro: {test_f1_macro*100:.2f}%")
    return config, metrics_report


if __name__ == "__main__":
    train_model()
