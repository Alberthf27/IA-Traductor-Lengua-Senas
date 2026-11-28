import numpy as np
import cv2
from src.filters import EMALandmarkFilter

try:
    from mediapipe.python.solutions import holistic as mp_holistic
    from mediapipe.python.solutions import drawing_utils as mp_drawing
    from mediapipe.python.solutions import drawing_styles as mp_drawing_styles
except (ImportError, AttributeError):
    try:
        import mediapipe as mp
        mp_holistic = mp.solutions.holistic
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
    except AttributeError:
        # Si mediapipe fue instalado sin solutions (ej. Python 3.12+), alertar claramente
        raise ImportError(
            "MediaPipe no tiene 'solutions'. Asegúrate de seleccionar Python 3.11 "
            "en los Settings de Streamlit Cloud (Settings -> Python version -> 3.11)."
        )

def _normalize_hand_by_palm(hand_norm: np.ndarray) -> np.ndarray:
    """Escala los 21 landmarks centrados en la muñeca por el largo de la palma (muñeca -> MCP medio)."""
    arr = np.asarray(hand_norm, dtype=np.float32).reshape(21, 3)
    palm_len = float(np.linalg.norm(arr[9]))
    if palm_len <= 1e-4:
        return np.zeros(63, dtype=np.float32)
    palm_scale = max(palm_len, 0.05)
    return np.clip((arr / palm_scale).flatten(), -4.0, 4.0).astype(np.float32)


def normalize_lsp_sequence(seq: np.ndarray) -> np.ndarray:
    """Normaliza por tamaño de palma una secuencia ya extraída de forma (T, 138) o (T, 126)."""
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


def extract_lsp_features(spatial_data: dict) -> np.ndarray:
    """
    Construye un vector compacto de 138 características invariantes a escala y posición:
      - 126 valores: landmarks de ambas manos normalizados a muñeca y escalados por tamaño de palma
      - 12 valores: posición relativa de cada muñeca respecto a la nariz y centro de hombros,
        normalizada por el ancho de hombros y acotada en [-3.0, 3.0].
    """
    left_norm = spatial_data.get("left_norm")
    right_norm = spatial_data.get("right_norm")
    left_vec = _normalize_hand_by_palm(left_norm) if left_norm is not None else np.zeros(63, dtype=np.float32)
    right_vec = _normalize_hand_by_palm(right_norm) if right_norm is not None else np.zeros(63, dtype=np.float32)

    pose = spatial_data.get("pose") or {}
    l_sh = pose.get("l_shoulder")
    r_sh = pose.get("r_shoulder")
    nose = pose.get("nose")

    if l_sh is not None and r_sh is not None:
        l_sh_arr = np.asarray(l_sh, dtype=np.float32)
        r_sh_arr = np.asarray(r_sh, dtype=np.float32)
        shoulder_mid = 0.5 * (l_sh_arr + r_sh_arr)
        shoulder_width = max(float(np.linalg.norm(l_sh_arr[:2] - r_sh_arr[:2])), 0.15)
    else:
        shoulder_width = 0.30
        if nose is not None:
            shoulder_mid = np.asarray(nose, dtype=np.float32) + np.array([0.0, 0.25, 0.0], dtype=np.float32)
        else:
            shoulder_mid = np.array([0.5, 0.6, 0.0], dtype=np.float32)

    if nose is None:
        nose_arr = shoulder_mid - np.array([0.0, 0.25, 0.0], dtype=np.float32)
    else:
        nose_arr = np.asarray(nose, dtype=np.float32)

    rel_parts = []
    for raw_key in ("left_raw", "right_raw"):
        hand_raw = spatial_data.get(raw_key)
        if hand_raw is not None:
            wrist = np.asarray(hand_raw[0], dtype=np.float32)
            rel_nose = np.clip((wrist - nose_arr) / shoulder_width, -3.0, 3.0).astype(np.float32)
            rel_sh = np.clip((wrist - shoulder_mid) / shoulder_width, -3.0, 3.0).astype(np.float32)
        else:
            rel_nose = np.zeros(3, dtype=np.float32)
            rel_sh = np.zeros(3, dtype=np.float32)
        rel_parts.extend([rel_nose, rel_sh])

    return np.concatenate([left_vec, right_vec] + rel_parts).astype(np.float32)


class LandmarkExtractor:
    """
    Extrae landmarks de manos y pose (cabeza, hombros) utilizando MediaPipe Holistic.
    Aplica suavizado adaptativo EMA para eliminar el temblequeo de alta frecuencia.
    """
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_holistic = mp_holistic
        self.mp_drawing = mp_drawing
        self.mp_drawing_styles = mp_drawing_styles
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.filter_left = EMALandmarkFilter(alpha=0.65)
        self.filter_right = EMALandmarkFilter(alpha=0.65)

    def extract_landmarks(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(frame_rgb)
        
        annotated_frame = frame_bgr.copy()
        
        left_hand_norm = np.zeros((21, 3), dtype=np.float32)
        right_hand_norm = np.zeros((21, 3), dtype=np.float32)
        
        left_hand_raw = None
        right_hand_raw = None
        hands_detected = False

        # Dibujar y procesar mano izquierda
        if results.left_hand_landmarks:
            hands_detected = True
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
            raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark], dtype=np.float32)
            pts = self.filter_left.update(raw_pts)
            left_hand_raw = pts.copy()
            left_hand_norm = pts - pts[0]
        else:
            self.filter_left.reset()

        # Dibujar y procesar mano derecha
        if results.right_hand_landmarks:
            hands_detected = True
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )
            raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark], dtype=np.float32)
            pts = self.filter_right.update(raw_pts)
            right_hand_raw = pts.copy()
            right_hand_norm = pts - pts[0]
        else:
            self.filter_right.reset()

        # Puntos de referencia faciales/corporales si están disponibles
        pose_info = {}
        if results.pose_landmarks:
            pose_pts = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark], dtype=np.float32)
            pose_info["nose"] = pose_pts[0]       # Nariz / Centro de cara
            pose_info["l_shoulder"] = pose_pts[11] # Hombro izquierdo
            pose_info["r_shoulder"] = pose_pts[12] # Hombro derecho

        # 126 valores para la red profunda
        frame_features = np.concatenate([left_hand_norm.flatten(), right_hand_norm.flatten()])
        
        spatial_data = {
            "left_norm": left_hand_norm if results.left_hand_landmarks else None,
            "right_norm": right_hand_norm if results.right_hand_landmarks else None,
            "left_raw": left_hand_raw,
            "right_raw": right_hand_raw,
            "pose": pose_info,
            "has_left": results.left_hand_landmarks is not None,
            "has_right": results.right_hand_landmarks is not None
        }
        spatial_data["lsp_features"] = extract_lsp_features(spatial_data)

        return frame_features, annotated_frame, hands_detected, spatial_data

    def close(self):
        self.holistic.close()
