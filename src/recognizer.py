import os
import json
import collections
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.model import ImprovedASLModel, CompactLSPModel
from src.translator import translate_sign
from src.landmark_extractor import LandmarkExtractor, extract_lsp_features
from src.geometric_classifier import analyze_hand_geometry
from src.word_classifier import analyze_gestures_and_words
from src.motion_detector import KinematicMotionDetector
from src.filters import PredictionStabilizer

VALID_MODES = ("words", "letters", "auto")
VALID_PROFILES = ("asl", "lsp")


class ASLRecognizer:
    """
    Controlador de reconocimiento de lengua de señas (ASL / LSP) en tiempo real.
    """
    def __init__(self, models_dir=None, seq_len=30, confidence_threshold=0.60, mode="auto", stability_window=6, min_consistent=4, model_profile="asl"):
        if mode not in VALID_MODES:
            raise ValueError(f"Modo inválido '{mode}'. Opciones válidas: {VALID_MODES}")
        if model_profile not in VALID_PROFILES:
            raise ValueError(f"Perfil inválido '{model_profile}'. Opciones válidas: {VALID_PROFILES}")

        if models_dir is None:
            folder_name = "models_lsp" if model_profile == "lsp" else "models"
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), folder_name)
            
        self.seq_len = seq_len
        self.confidence_threshold = confidence_threshold
        self.mode = mode
        self.model_profile = model_profile
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        labels_file = os.path.join(models_dir, "label_encoder_classes.npy")
        weights_file = os.path.join(models_dir, "best_model.pth")
        config_file = os.path.join(models_dir, "model_config.json")

        cfg = {}
        if os.path.exists(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)

        self.architecture = cfg.get("architecture", "ImprovedASLModel")
        self.input_dim = int(cfg.get("input_dim", 126))
        hidden_dim = int(cfg.get("hidden_dim", 128))
        if "seq_len" in cfg:
            self.seq_len = int(cfg["seq_len"])
        
        self.classes = np.load(labels_file, allow_pickle=True).tolist()
        self.num_classes = len(self.classes)
        
        letter_bools = [len(str(c)) == 1 and str(c).isalpha() for c in self.classes]
        self.letter_mask = torch.tensor(letter_bools, dtype=torch.bool, device=self.device)
        self.word_mask = ~self.letter_mask
        
        if self.architecture == "CompactLSPModel":
            self.model = CompactLSPModel(
                num_classes=self.num_classes,
                input_dim=self.input_dim,
                hidden_dim=hidden_dim,
                dropout=float(cfg.get("dropout", 0.45)),
                use_velocity=bool(cfg.get("use_velocity", True)),
            )
        else:
            self.model = ImprovedASLModel(num_classes=self.num_classes)

        checkpoint = torch.load(weights_file, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        self.sequence_buffer = collections.deque(maxlen=self.seq_len)
        self.wrist_history = collections.deque(maxlen=15)
        self.extractor = LandmarkExtractor()
        self.motion_detector = KinematicMotionDetector()
        self.stabilizer = PredictionStabilizer(window_size=stability_window, min_consistent=min_consistent)
        self._last_conf_by_label = {}

    def set_mode(self, mode: str):
        if mode not in VALID_MODES:
            raise ValueError(f"Modo inválido '{mode}'. Opciones válidas: {VALID_MODES}")
        if mode != self.mode:
            self.mode = mode
            self.stabilizer.reset()

    def reset_state(self):
        self.stabilizer.reset()
        self.motion_detector.reset()
        self.wrist_history.clear()
        self.sequence_buffer.clear()
        self._last_conf_by_label.clear()

    def process_frame(self, frame_bgr):
        landmarks, annotated_frame, hands_detected, spatial_data = self.extractor.extract_landmarks(frame_bgr)
        if self.input_dim == 138:
            seq_features = spatial_data.get("lsp_features")
            if seq_features is None:
                seq_features = extract_lsp_features(spatial_data)
        else:
            seq_features = landmarks
        self.sequence_buffer.append(seq_features)
        
        # Registrar y analizar cinemática de la mano activa
        active_raw = spatial_data.get("right_raw") if spatial_data.get("has_right") else spatial_data.get("left_raw")
        wrist_pos = active_raw[0] if active_raw is not None else None
        index_pos = active_raw[8] if active_raw is not None and len(active_raw) > 8 else None
        
        motion_info = self.motion_detector.update(wrist_pos, index_pos)
        
        prediction_info = {
            "english_label": None,
            "spanish_label": None,
            "confidence": 0.0,
            "top3": [],
            "hands_detected": hands_detected,
            "buffer_fill": len(self.sequence_buffer) / self.seq_len,
            "motion": motion_info,
            "is_apex": motion_info["is_apex"],
            "raw_english_label": None,
            "raw_spanish_label": None,
            "stable_label": None,
            "should_commit": False,
            "stability_progress": 0.0,
            "source": None,
            "mode": self.mode,
            "model_profile": self.model_profile,
        }
        
        if not hands_detected:
            self.stabilizer.on_no_hands()
            self.wrist_history.clear()
            self.motion_detector.reset()
            return annotated_frame, prediction_info

        if active_raw is not None:
            self.wrist_history.append(active_raw[0]) # (x, y, z) de la muñeca
            
        motion_hist_list = list(self.wrist_history)

        # Dibujar HUD cinemático sutil en pantalla
        state_str = motion_info["state"]
        hud_color = (0, 255, 0) if motion_info["is_apex"] else ((0, 165, 255) if state_str == "MOVING" else (200, 200, 200))
        mode_tag = {"words": "PALABRAS", "letters": "LETRAS", "auto": "MIXTO"}[self.mode]
        prof_tag = self.model_profile.upper()
        hud_text = f"[{prof_tag}|{mode_tag}] Apex: ACTIVADO" if motion_info["is_apex"] else f"[{prof_tag}|{mode_tag}] Estado: {state_str}"
        cv2.putText(annotated_frame, hud_text, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)

        raw_en = None
        raw_es = None
        raw_conf = 0.0
        source = None

        # 1. EVALUAR PALABRAS / EXPRESIONES DE ASL CONTEXTUALES (solo en perfil ASL)
        if self.model_profile == "asl" and self.mode in ("words", "auto"):
            word_result = analyze_gestures_and_words(spatial_data, motion_hist_list)
            if word_result:
                raw_en = word_result["word"]
                raw_es = word_result["spanish"]
                raw_conf = word_result["conf"]
                source = "word_rules"
                prediction_info["top3"] = [{"english": raw_en, "spanish": raw_es, "prob": raw_conf}]

        # 2. EVALUAR LETRAS DACTILOLÓGICAS ESTÁTICAS
        if raw_es is None and (self.mode == "letters" or (self.model_profile == "asl" and self.mode == "auto")):
            active_norm = spatial_data.get("right_norm") if spatial_data.get("has_right") else spatial_data.get("left_norm")
            geom_result = analyze_hand_geometry(active_norm)
            if geom_result:
                raw_en = geom_result["letter"]
                raw_es = geom_result["letter"]
                raw_conf = geom_result["conf"]
                source = "letter_geometry"
                prediction_info["top3"] = [{"english": raw_en, "spanish": raw_es, "prob": raw_conf}]

        # 3. EVALUACIÓN DE LA RED NEURONAL PROFUNDA (ASL Bi-LSTM o LSP Bi-GRU + Atención)
        skip_nn_for_lsp_letters = (
            self.model_profile == "lsp"
            and self.mode == "letters"
            and int(self.letter_mask.sum().item()) == 0
        )
        if raw_es is None and not skip_nn_for_lsp_letters and len(self.sequence_buffer) == self.seq_len:
            seq_array = np.array(self.sequence_buffer, dtype=np.float32)
            tensor_input = torch.tensor(seq_array, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor_input)
                if self.mode == "words":
                    active_mask = self.word_mask
                elif self.mode == "letters":
                    active_mask = self.letter_mask
                else:
                    active_mask = None

                if active_mask is not None and int(active_mask.sum().item()) > 0:
                    logits = logits.masked_fill(~active_mask.unsqueeze(0), float("-inf"))
                    active_count = int(active_mask.sum().item())
                else:
                    active_count = self.num_classes

                probs = F.softmax(logits, dim=-1)[0]
                k = min(3, active_count)
                top_values, top_indices = torch.topk(probs, k)
                top3_list = []
                for val, idx in zip(top_values, top_indices):
                    c_raw = str(self.classes[idx.item()])
                    c_esp = translate_sign(c_raw) if self.model_profile == "asl" else c_raw.strip().capitalize()
                    top3_list.append({"english": c_raw, "spanish": c_esp, "prob": val.item()})
                
                prediction_info["top3"] = top3_list
                if top3_list and top3_list[0]["prob"] >= self.confidence_threshold:
                    best = top3_list[0]
                    raw_en = best["english"]
                    raw_es = best["spanish"]
                    raw_conf = best["prob"]
                    source = "neural_net"

        if raw_es is not None:
            self._last_conf_by_label[raw_es] = raw_conf

        stab = self.stabilizer.update(raw_es, is_apex=motion_info["is_apex"])
        prediction_info["raw_english_label"] = raw_en
        prediction_info["raw_spanish_label"] = raw_es
        prediction_info["source"] = source
        prediction_info["stable_label"] = stab["stable_label"]
        prediction_info["should_commit"] = stab["should_commit"]
        prediction_info["stability_progress"] = stab["stability_progress"]

        if stab["stable_label"] is not None:
            prediction_info["spanish_label"] = stab["stable_label"]
            prediction_info["english_label"] = raw_en or stab["stable_label"]
            prediction_info["confidence"] = (
                raw_conf if raw_es == stab["stable_label"]
                else self._last_conf_by_label.get(stab["stable_label"], 0.0)
            )

        return annotated_frame, prediction_info
