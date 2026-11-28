"""
Pipeline local paralelo para descargar datasets públicos de Lengua de Señas Peruana (LSP)
de la PUCP (HDOAGH Aprendo en Casa 2020 + PUCP-DGI156 + PUCP-TEST), extraer secuencias
de 30 x 138 landmarks con MediaPipe Holistic en múltiples núcleos y entrenar CompactLSPModel.
"""

import os
import sys
import re
import json
import time
import shutil
import subprocess
import tarfile
import unicodedata
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.filters import EMALandmarkFilter
from src.landmark_extractor import extract_lsp_features, mp_holistic
from src.model import CompactLSPModel
import train_lsp_colab

RAW_DIR = ROOT_DIR / "data" / "pucp_raw"
HDOAGH_DIR = RAW_DIR / "hdoagh"
DGI156_DIR = RAW_DIR / "pucp_dgi156"
TEST_DIR = RAW_DIR / "pucp_test"
OUTPUT_MODEL_DIR = ROOT_DIR / "models_lsp"
DATASET_NPZ = ROOT_DIR / "data" / "lsp_pucp_dataset.npz"
OFFICIAL_TEST_NPZ = ROOT_DIR / "data" / "lsp_pucp_test_official.npz"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
NOISE_TOKENS = {"", "???", "NNN", "AH", "OH", "EH", "MMM", "XXX"}
SEQ_LEN = 30
MIN_HAND_FRAME_RATIO = 0.20
TOP_K_CLASSES = 25
MIN_SAMPLES_PER_CLASS = 25

# Worker global state
_WORKER_HOLISTIC = None


def _init_worker():
    global _WORKER_HOLISTIC
    _WORKER_HOLISTIC = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_gloss(raw: str) -> str:
    txt = raw.strip().upper()
    txt = re.sub(r"\([^)]*\)", "", txt)
    txt = re.sub(r"[¿?¡!.,;:\"'_]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt in NOISE_TOKENS:
        return ""
    if re.fullmatch(r"[A-ZÁÉÍÓÚÑ](-[A-ZÁÉÍÓÚÑ])+", txt) or txt.startswith(("G-", "S-")):
        return ""
    return txt


def index_videos(root_dir: Path):
    by_exact = {}
    by_ascii = {}
    for p in root_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            stem_low = p.stem.lower()
            by_exact[stem_low] = p
            by_ascii[_strip_accents(stem_low)] = p
    return by_exact, by_ascii


def find_video(by_exact: dict, by_ascii: dict, key: str):
    if not key:
        return None
    k = key.lower()
    return by_exact.get(k) or by_ascii.get(_strip_accents(k))


def srt_time_to_sec(ts: str) -> float:
    hh, mm, rest = ts.strip().split(":")
    ss, ms = rest.replace(".", ",").split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def download_file(url: str, dest: Path, expected_size: int = 0, retries: int = 12) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if expected_size == 0:
        try:
            probe_req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"}
            )
            with urllib.request.urlopen(probe_req, timeout=30) as presp:
                cr = presp.headers.get("Content-Range", "")
                if "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                    expected_size = int(cr.rsplit("/", 1)[-1])
                else:
                    expected_size = int(presp.headers.get("Content-Length", 0))
        except Exception:
            expected_size = 0

    if dest.exists():
        cur_size = dest.stat().st_size
        if (expected_size > 0 and cur_size == expected_size) or (expected_size == 0 and cur_size > 1024):
            print(f"[OK] Ya descargado: {dest.name} ({cur_size / 1e6:.1f} MB)")
            return dest
        if cur_size > 0:
            dest.replace(part)

    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if existing > 0 and (expected_size == 0 or existing < expected_size):
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                is_partial = (status == 206)
                rem_len = int(resp.headers.get("Content-Length", 0))
                cr = resp.headers.get("Content-Range", "")
                if expected_size == 0 and "/" in cr and cr.rsplit("/", 1)[-1].isdigit():
                    expected_size = int(cr.rsplit("/", 1)[-1])
                total = expected_size or ((existing + rem_len) if is_partial and rem_len > 0 else rem_len)

                mode = "ab" if is_partial else "wb"
                initial = existing if is_partial else 0
                with open(part, mode) as f, tqdm(
                    total=total,
                    initial=initial,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as bar:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        f.write(chunk)
                        bar.update(len(chunk))

            final_size = part.stat().st_size if part.exists() else 0
            if expected_size > 0 and final_size < expected_size:
                raise IOError(f"Descarga incompleta ({final_size}/{expected_size} bytes)")
            part.replace(dest)
            return dest
        except Exception as exc:
            print(f"[!] Error descargando {dest.name} (intento {attempt}/{retries}): {exc}")
            if attempt == retries:
                raise
            time.sleep(min(10, 2 * attempt))
    return dest


def download_and_extract_all():
    for d in (HDOAGH_DIR, DGI156_DIR, TEST_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. HDOAGH (Aprendo en Casa 2020: dict.json + Videos.rar)
    download_file("https://datos.pucp.edu.pe/api/access/datafile/14436", HDOAGH_DIR / "dict.json", expected_size=1177513)
    hdo_rar = download_file("https://datos.pucp.edu.pe/api/access/datafile/14437", HDOAGH_DIR / "Videos.rar", expected_size=244692866)
    if not (HDOAGH_DIR / "extracted.ok").exists():
        seven_z = shutil.which("7z") or shutil.which("7za") or shutil.which("unrar")
        if not seven_z:
            raise RuntimeError("No se encontró 7z ni unrar en PATH para extraer Videos.rar.")
        print(f"[*] Extrayendo {hdo_rar.name} con {seven_z}...")
        if Path(seven_z).stem.lower() == "unrar":
            cmd = [seven_z, "x", "-o+", "-inul", str(hdo_rar), str(HDOAGH_DIR)]
        else:
            cmd = [seven_z, "x", "-y", f"-o{HDOAGH_DIR}", str(hdo_rar)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Fallo al extraer {hdo_rar}: {res.stderr or res.stdout}")
        (HDOAGH_DIR / "extracted.ok").touch()

    # 2. PUCP-DGI156 (SRT.tar + Videos.tar)
    dgi_srt = download_file("https://datos.pucp.edu.pe/api/access/datafile/14429", DGI156_DIR / "SRT.tar", expected_size=196096)
    dgi_vid = download_file("https://datos.pucp.edu.pe/api/access/datafile/14427", DGI156_DIR / "Videos.tar", expected_size=1078811648)
    if not (DGI156_DIR / "extracted.ok").exists():
        print("[*] Extrayendo PUCP-DGI156 (SRT.tar y Videos.tar)...")
        with tarfile.open(dgi_srt) as tf:
            tf.extractall(DGI156_DIR)
        with tarfile.open(dgi_vid) as tf:
            tf.extractall(DGI156_DIR)
        (DGI156_DIR / "extracted.ok").touch()

    # 3. PUCP-TEST (38 videos oficiales)
    req_test = urllib.request.Request(
        "https://datos.pucp.edu.pe/api/datasets/:persistentId/?persistentId=hdl:20.500.12534/FAHXZY",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req_test, timeout=30) as resp:
        test_meta = json.loads(resp.read().decode("utf-8"))
    for fobj in test_meta["data"]["latestVersion"]["files"]:
        df = fobj["dataFile"]
        fname = fobj.get("label", f"{df['id']}.mp4").replace("/", "_")
        download_file(
            f"https://datos.pucp.edu.pe/api/access/datafile/{df['id']}",
            TEST_DIR / fname,
            expected_size=int(df.get("filesize", 0)),
        )


def collect_segments():
    all_segments = []

    # A) HDOAGH
    hdo_exact, hdo_ascii = index_videos(HDOAGH_DIR)
    with open(HDOAGH_DIR / "dict.json", "r", encoding="utf-8") as f:
        hdo_data = json.load(f)

    hdo_count = 0
    for entry in hdo_data.values():
        label = normalize_gloss(entry.get("gloss", ""))
        if not label:
            continue
        for inst in entry.get("instances", []):
            uname = str(inst.get("unique_name", ""))
            kp_stem = Path(str(inst.get("keypoints_path", ""))).stem
            vpath = find_video(hdo_exact, hdo_ascii, uname) or find_video(hdo_exact, hdo_ascii, kp_stem)
            if vpath is not None:
                all_segments.append({
                    "video_path": str(vpath),
                    "start_sec": None,
                    "end_sec": None,
                    "label": label,
                    "source": "HDOAGH",
                })
                hdo_count += 1

    # B) PUCP-DGI156
    dgi_exact, dgi_ascii = index_videos(DGI156_DIR)
    dgi_count = 0
    for srt_file in DGI156_DIR.rglob("*.srt"):
        vpath = find_video(dgi_exact, dgi_ascii, srt_file.stem)
        if vpath is None:
            continue
        txt = srt_file.read_text(encoding="utf-8", errors="replace")
        for block in re.split(r"\r?\n\r?\n", txt.strip()):
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            if len(lines) >= 3 and "-->" in lines[1]:
                t_a, t_b = lines[1].split("-->")
                s_sec, e_sec = srt_time_to_sec(t_a), srt_time_to_sec(t_b)
                if not (0.25 <= (e_sec - s_sec) <= 6.0):
                    continue
                label = normalize_gloss(" ".join(lines[2:]))
                if label:
                    all_segments.append({
                        "video_path": str(vpath),
                        "start_sec": s_sec,
                        "end_sec": e_sec,
                        "label": label,
                        "source": "PUCP-DGI156",
                    })
                    dgi_count += 1

    print(f"[*] Segmentos resueltos -> HDOAGH: {hdo_count} | PUCP-DGI156: {dgi_count} | Total: {len(all_segments)}")
    freq = Counter(s["label"] for s in all_segments)
    print(f"[*] Clases únicas limpias: {len(freq)}")
    print("[*] Top 35 glosas frecuentes:")
    for lbl, cnt in freq.most_common(35):
        print(f"    {lbl:20s}: {cnt}")

    selected_classes = [lbl for lbl, cnt in freq.most_common() if cnt >= MIN_SAMPLES_PER_CLASS][:TOP_K_CLASSES]
    selected_set = set(selected_classes)
    filtered = [s for s in all_segments if s["label"] in selected_set]
    print(f"[*] Vocabulario seleccionado ({len(selected_classes)} clases, {len(filtered)} segmentos): {selected_classes}")
    return filtered, selected_set


def _extract_segment_worker(seg: dict):
    global _WORKER_HOLISTIC
    video_path = seg["video_path"]
    start_sec = seg["start_sec"]
    end_sec = seg["end_sec"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.release()
        return None

    if start_sec is not None and end_sec is not None:
        f_start = max(0, int(round(start_sec * fps)))
        f_end = min(total_frames - 1, int(round(end_sec * fps)))
    else:
        f_start, f_end = 0, total_frames - 1

    if f_end <= f_start:
        cap.release()
        return None

    indices = np.linspace(f_start, f_end, SEQ_LEN, dtype=int)
    target_set = set(indices.tolist())

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_start))
    f_left, f_right = EMALandmarkFilter(0.65), EMALandmarkFilter(0.65)
    feats_by_idx = {}
    hands_by_idx = {}

    for pos in range(f_start, f_end + 1):
        if pos not in target_set:
            if not cap.grab():
                break
            continue
        ret, frame = cap.read()
        if not ret:
            break
        res = _WORKER_HOLISTIC.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        has_l = res.left_hand_landmarks is not None
        has_r = res.right_hand_landmarks is not None
        hands_by_idx[pos] = (has_l or has_r)

        left_norm, left_raw = None, None
        if has_l:
            pts = f_left.update(np.array([[lm.x, lm.y, lm.z] for lm in res.left_hand_landmarks.landmark], dtype=np.float32))
            left_raw = pts.copy()
            left_norm = pts - pts[0]
        else:
            f_left.reset()

        right_norm, right_raw = None, None
        if has_r:
            pts = f_right.update(np.array([[lm.x, lm.y, lm.z] for lm in res.right_hand_landmarks.landmark], dtype=np.float32))
            right_raw = pts.copy()
            right_norm = pts - pts[0]
        else:
            f_right.reset()

        pose_info = {}
        if res.pose_landmarks:
            p = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark], dtype=np.float32)
            pose_info = {"nose": p[0], "l_shoulder": p[11], "r_shoulder": p[12]}

        feats_by_idx[pos] = extract_lsp_features({
            "left_norm": left_norm,
            "right_norm": right_norm,
            "left_raw": left_raw,
            "right_raw": right_raw,
            "pose": pose_info,
        })

    cap.release()
    if not feats_by_idx:
        return None

    zeros = np.zeros(138, dtype=np.float32)
    seq_list = [feats_by_idx.get(int(i), zeros) for i in indices]
    hands_frames = sum(1 for i in indices if hands_by_idx.get(int(i), False))
    if (hands_frames / SEQ_LEN) < MIN_HAND_FRAME_RATIO:
        return None

    return np.stack(seq_list, axis=0).astype(np.float32), seg["label"]


def extract_parallel(segments, desc: str, max_workers: int = 8):
    samples, labels = [], []
    workers = min(max_workers, max(1, (os.cpu_count() or 4) - 2))
    print(f"[*] Extrayendo {len(segments)} clips usando {workers} procesos paralelos...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_extract_segment_worker, seg) for seg in segments]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            out = fut.result()
            if out is not None:
                seq, lbl = out
                samples.append(seq)
                labels.append(lbl)
    return samples, labels


def main():
    t0 = time.time()
    download_and_extract_all()
    filtered_segments, selected_set = collect_segments()

    if len(filtered_segments) < 50:
        raise RuntimeError(f"Muy pocos segmentos resueltos ({len(filtered_segments)}). Verifica la extracción.")

    samples, labels = extract_parallel(filtered_segments, desc="Landmarks PUCP")
    X_all = np.stack(samples, axis=0).astype(np.float32)
    y_all = np.array(labels)
    DATASET_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATASET_NPZ, samples=X_all, labels=y_all)
    print(f"[OK] Dataset guardado: {DATASET_NPZ} | Shape: {X_all.shape} | Clases: {len(set(y_all))}")

    # Extraer clips oficiales PUCP-TEST coincidentes con el vocabulario entrenado
    trained_set = set(y_all.tolist())
    test_segments = []
    for mp4 in sorted(TEST_DIR.glob("*.mp4")):
        lbl = normalize_gloss(mp4.name.split(" - ")[0])
        if lbl in trained_set:
            test_segments.append({
                "video_path": str(mp4),
                "start_sec": None,
                "end_sec": None,
                "label": lbl,
                "source": "PUCP-TEST",
            })

    if test_segments:
        t_samples, t_labels = extract_parallel(test_segments, desc="PUCP-TEST oficial", max_workers=4)
        if t_samples:
            np.savez_compressed(
                OFFICIAL_TEST_NPZ,
                samples=np.stack(t_samples, axis=0).astype(np.float32),
                labels=np.array(t_labels),
            )
            print(f"[OK] PUCP-TEST oficial extraído: {len(t_samples)} videos.")

    # Entrenar CompactLSPModel usando train_lsp_colab
    config, metrics_report = train_lsp_colab.train_model(
        dataset_path=str(DATASET_NPZ),
        output_dir=str(OUTPUT_MODEL_DIR),
        epochs=80,
        batch_size=32,
        lr=1e-3,
        patience=15,
        hidden_dim=128,
    )

    # Evaluar sobre PUCP-TEST oficial si existen coincidencias
    pucp_test_summary = None
    if OFFICIAL_TEST_NPZ.exists():
        td = np.load(OFFICIAL_TEST_NPZ, allow_pickle=True)
        classes = np.load(OUTPUT_MODEL_DIR / "label_encoder_classes.npy", allow_pickle=True).tolist()
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        valid_mask = [lbl in cls_to_idx for lbl in td["labels"]]
        if any(valid_mask):
            tx = torch.tensor(td["samples"][valid_mask].astype(np.float32))
            ty = np.array([cls_to_idx[lbl] for lbl, ok in zip(td["labels"], valid_mask) if ok])
            model = CompactLSPModel(num_classes=len(classes), input_dim=config["input_dim"], hidden_dim=config["hidden_dim"])
            model.load_state_dict(torch.load(OUTPUT_MODEL_DIR / "best_model.pth", map_location="cpu"))
            model.eval()
            with torch.no_grad():
                tp = model(tx).argmax(dim=-1).numpy()
            off_acc = float(accuracy_score(ty, tp))
            pucp_test_summary = {
                "num_videos": int(len(ty)),
                "accuracy": off_acc,
                "details": [
                    {"real": classes[r], "pred": classes[p]}
                    for r, p in zip(ty.tolist(), tp.tolist())
                ],
            }
            print(f"[*] PUCP-TEST oficial ({len(ty)} videos): Accuracy = {off_acc*100:.2f}%")

    config["pucp_test_official"] = pucp_test_summary
    with open(OUTPUT_MODEL_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    metrics_report["summary"]["pucp_test_official"] = pucp_test_summary
    with open(OUTPUT_MODEL_DIR / "metrics_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2, ensure_ascii=False)

    # Resumen por clase (mejores 5 y peores 5 por F1)
    per_cls = [
        (cls_name, vals["f1-score"], vals["precision"], vals["recall"], int(vals["support"]))
        for cls_name, vals in metrics_report["per_class"].items()
        if isinstance(vals, dict) and cls_name not in ("macro avg", "weighted avg")
    ]
    per_cls.sort(key=lambda x: x[1], reverse=True)
    print("\n=== RESUMEN FINAL PUCP LSP ===")
    print(f"Tiempo total: {(time.time() - t0)/60:.1f} min")
    print(f"Val Acc: {config['best_val_acc']*100:.2f}% | Test Acc: {config['test_acc']*100:.2f}% | Test F1-Macro: {config['test_f1_macro']*100:.2f}%")
    print("Top 5 clases (F1):")
    for c, f1, p, r, sup in per_cls[:5]:
        print(f"  {c:18s} | F1={f1*100:5.1f}% P={p*100:5.1f}% R={r*100:5.1f}% (n={sup})")
    print("Bottom 5 clases (F1):")
    for c, f1, p, r, sup in per_cls[-5:]:
        print(f"  {c:18s} | F1={f1*100:5.1f}% P={p*100:5.1f}% R={r*100:5.1f}% (n={sup})")


if __name__ == "__main__":
    main()
