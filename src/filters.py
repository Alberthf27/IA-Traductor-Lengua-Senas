import collections
import time
import numpy as np

class EMALandmarkFilter:
    """
    Filtro de Suavizado Exponencial (EMA - Exponential Moving Average)
    para landmarks tridimensionales de MediaPipe.
    Elimina el temblequeo de alta frecuencia (jitter) de la cámara
    manteniendo la respuesta instantánea en transiciones rápidas.
    """
    def __init__(self, alpha=0.65):
        self.alpha = alpha
        self.smoothed_pts = None

    def update(self, current_pts):
        """
        current_pts: np.ndarray de forma (21, 3)
        Retorna los puntos suavizados con la misma forma.
        """
        if current_pts is None:
            self.smoothed_pts = None
            return None

        if self.smoothed_pts is None or len(self.smoothed_pts) != len(current_pts):
            self.smoothed_pts = current_pts.copy()
            return self.smoothed_pts

        # Suavizado adaptativo: si el movimiento es brusco (rápido), aumenta alpha para cero retardo
        displacement = np.linalg.norm(current_pts - self.smoothed_pts, axis=1)
        mean_disp = np.mean(displacement)
        
        # Alpha dinámico: más suave en reposo, más reactivo en movimiento rápido
        adaptive_alpha = min(1.0, max(self.alpha, self.alpha + mean_disp * 2.0))
        
        self.smoothed_pts = adaptive_alpha * current_pts + (1.0 - adaptive_alpha) * self.smoothed_pts
        return self.smoothed_pts.copy()

    def reset(self):
        self.smoothed_pts = None


class PredictionStabilizer:
    """
    Filtro temporal de estabilidad por voto mayoritario y control de repetición.
    Evita parpadeos de un solo fotograma y previene repeticiones infinitas cuando
    la mano permanece quieta en una misma seña.
    """
    def __init__(self, window_size=6, min_consistent=4, repeat_cooldown_sec=1.8, absent_reset_frames=5):
        self.window = collections.deque(maxlen=window_size)
        self.min_consistent = min_consistent
        self.repeat_cooldown_sec = repeat_cooldown_sec
        self.absent_reset_frames = absent_reset_frames
        self.last_emitted_label = None
        self.last_emit_time = 0.0
        self.absent_frames = 0

    def update(self, candidate_label, is_apex=False, now=None):
        """
        Registra la etiqueta candidata del fotograma actual y decide si la
        predicción es estable y si debe agregarse a la oración.
        """
        if now is None:
            now = time.time()

        self.absent_frames = 0
        self.window.append(candidate_label)

        valid_labels = [lbl for lbl in self.window if lbl is not None]
        if not valid_labels:
            return {"stable_label": None, "should_commit": False, "stability_progress": 0.0}

        top_label, top_count = collections.Counter(valid_labels).most_common(1)[0]
        progress = min(1.0, top_count / max(1, self.min_consistent))

        if top_count < self.min_consistent:
            return {"stable_label": None, "should_commit": False, "stability_progress": progress}

        stable_label = top_label
        should_commit = (
            stable_label != self.last_emitted_label
            or (
                stable_label == self.last_emitted_label
                and is_apex
                and (now - self.last_emit_time) >= self.repeat_cooldown_sec
            )
        )

        if should_commit:
            self.last_emitted_label = stable_label
            self.last_emit_time = now

        return {"stable_label": stable_label, "should_commit": should_commit, "stability_progress": 1.0}

    def on_no_hands(self):
        """Limpia la ventana activa cuando no hay manos y reinicia la última seña tras ausencia prolongada."""
        self.absent_frames += 1
        self.window.clear()
        if self.absent_frames >= self.absent_reset_frames:
            self.last_emitted_label = None

    def reset(self):
        self.window.clear()
        self.last_emitted_label = None
        self.last_emit_time = 0.0
        self.absent_frames = 0
