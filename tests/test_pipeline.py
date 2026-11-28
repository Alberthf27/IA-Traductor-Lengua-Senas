import json
import os
import tempfile
import unittest
import numpy as np
import time
import torch

from src.filters import EMALandmarkFilter, PredictionStabilizer
from src.motion_detector import KinematicMotionDetector
from src.sentence_builder import MorphosyntacticSentenceAssembler
from src.tts_engine import TextToSpeechManager
from src.recognizer import ASLRecognizer
from src.word_classifier import analyze_gestures_and_words
from src.landmark_extractor import extract_lsp_features
from src.model import CompactLSPModel

class TestASLPipeline(unittest.TestCase):
    
    def test_ema_filter_reduces_jitter(self):
        filter_ema = EMALandmarkFilter(alpha=0.6)
        # Puntos base
        base_pts = np.ones((21, 3), dtype=np.float32) * 0.5
        filter_ema.update(base_pts)
        
        # Inyectar ruido gaussiano simulado de cámara
        noise = np.random.normal(0, 0.05, (21, 3)).astype(np.float32)
        jittered_pts = base_pts + noise
        smoothed_pts = filter_ema.update(jittered_pts)
        
        # El desplazamiento del punto suavizado debe ser menor que el ruido puro
        smoothed_disp = np.mean(np.abs(smoothed_pts - base_pts))
        raw_disp = np.mean(np.abs(jittered_pts - base_pts))
        self.assertLess(smoothed_disp, raw_disp, "El filtro EMA debe atenuar el ruido de alta frecuencia.")

    def test_motion_detector_state_machine(self):
        detector = KinematicMotionDetector()
        
        # 1. Reposo
        res = detector.update([0.5, 0.5, 0.0])
        self.assertFalse(res["is_apex"])
        
        # 2. Movimiento rápido (preparación del gesto)
        for i in range(5):
            detector.update([0.5 + i * 0.03, 0.5 + i * 0.03, 0.0])
        self.assertEqual(detector.state, "MOVING", "Debe entrar en estado MOVING con alta velocidad.")
        
        # 3. Desaceleración y estabilización (Ápice biomecánico)
        apex_triggered = False
        last_pos = [0.65, 0.65, 0.0]
        for _ in range(5):
            res = detector.update(last_pos)
            if res["is_apex"]:
                apex_triggered = True
                break
        self.assertTrue(apex_triggered, "Debe detectar el ápice tras estabilizar la mano después de un movimiento.")

    def test_sentence_assembler_rules(self):
        assembler = MorphosyntacticSentenceAssembler()
        
        # Caso 1: Saludo cortés
        self.assertEqual(assembler.assemble(["Hola", "Amigo"]), "¡Hola, amigo!")
        
        # Caso 2: Petición con cortesía
        self.assertEqual(assembler.assemble(["Por favor", "Agua"]), "Por favor, ¿me das un vaso de agua?")
        
        # Caso 3: Agrupación dactilológica (deletreo)
        self.assertEqual(assembler.assemble(["C", "A", "S", "A"]), "Casa")
        self.assertEqual(assembler.assemble(["H", "O", "L", "A"]), "¡Hola!")
        
        # Caso 4: Palabra simple enriquecida
        self.assertEqual(assembler.assemble(["Gracias"]), "¡Muchas gracias!")
        self.assertEqual(assembler.assemble(["Ayuda"]), "¡Necesito ayuda!")

    def test_lsp_sentence_assembler_phrases(self):
        assembler = MorphosyntacticSentenceAssembler()
        self.assertEqual(assembler.assemble(["Yo", "Comer"]), "Quiero comer.")
        self.assertEqual(assembler.assemble(["Cómo", "Tú"]), "¿Cómo estás?")
        self.assertEqual(assembler.assemble(["Yo", "Caminar", "Casa"]), "Voy caminando a casa.")
        self.assertEqual(assembler.assemble(["Hermano", "Casa"]), "Mi hermano está en casa.")

    def test_tts_engine_caching(self):
        tts = TextToSpeechManager()
        # Verificar que speak_async no levanta excepciones
        tts.speak_async("Prueba")
        
        # Verificar que el generador de bytes con lru_cache funciona
        t0 = time.time()
        bytes1 = tts.generate_audio_bytes("Hola")
        t_first = time.time() - t0
        
        t0 = time.time()
        bytes2 = tts.generate_audio_bytes("Hola")
        t_cached = time.time() - t0
        
        self.assertIsNotNone(bytes1)
        self.assertEqual(bytes1, bytes2)
        # La consulta en caché debe ser ultra rápida (< 10ms)
        self.assertLess(t_cached, 0.010)

    def test_recognizer_end_to_end_inference(self):
        recognizer = ASLRecognizer()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Warmup inicial (TF Lite delegate initialization)
        recognizer.process_frame(dummy_frame)
        
        # Medir latencia en estado estable
        t0 = time.time()
        ann_frame, pred_info = recognizer.process_frame(dummy_frame)
        latency_ms = (time.time() - t0) * 1000
        
        self.assertEqual(ann_frame.shape, dummy_frame.shape)
        self.assertIn("motion", pred_info)
        self.assertIn("is_apex", pred_info)
        self.assertFalse(pred_info["hands_detected"])
        # Inferencia en estado estacionario debe ser menor a 150ms en CPU
        self.assertLess(latency_ms, 150.0, f"Latencia excesiva en estado estacionario: {latency_ms:.1f}ms")

    def test_prediction_stabilizer_filters_noise_and_prevents_repeats(self):
        stab = PredictionStabilizer(window_size=6, min_consistent=4, repeat_cooldown_sec=1.8, absent_reset_frames=3)

        # Parpadeo de 1 solo fotograma no debe confirmarse ni emitirse
        r1 = stab.update("Hola", is_apex=False, now=1.0)
        self.assertIsNone(r1["stable_label"])
        self.assertFalse(r1["should_commit"])

        # Seña consistente por 4 frames -> se confirma y se agrega 1 vez
        for t in (1.1, 1.2, 1.3):
            res = stab.update("Hola", is_apex=False, now=t)
        self.assertEqual(res["stable_label"], "Hola")
        self.assertTrue(res["should_commit"])

        # Si la mano sigue quieta en la misma seña, NO debe repetir aunque pasen >3s
        res_still = stab.update("Hola", is_apex=False, now=5.5)
        self.assertEqual(res_still["stable_label"], "Hola")
        self.assertFalse(res_still["should_commit"])

        # Con nuevo APEX después del cooldown, sí permite repetir la misma seña
        res_apex = stab.update("Hola", is_apex=True, now=6.0)
        self.assertEqual(res_apex["stable_label"], "Hola")
        self.assertTrue(res_apex["should_commit"])

        # Tras ausencia prolongada sin manos, se reinicia el bloqueo de repetición
        for _ in range(3):
            stab.on_no_hands()
        for t in (7.0, 7.1, 7.2, 7.3):
            res_after_reset = stab.update("Hola", is_apex=False, now=t)
        self.assertTrue(res_after_reset["should_commit"])

    def test_recognizer_mode_isolation(self):
        recognizer = ASLRecognizer(confidence_threshold=0.0, mode="words")
        recognizer.sequence_buffer.extend([np.zeros(126, dtype=np.float32)] * recognizer.seq_len)

        # Inyectar pose neutra en frame negro simulando manos detectadas sin coincidencia heurística
        dummy_norm = np.zeros((21, 3), dtype=np.float32)
        dummy_norm[8] = [0.0, -0.2, 0.0]  # patrón de letra 'D' en geometría
        fake_spatial = {
            "left_norm": None,
            "right_norm": dummy_norm,
            "left_raw": None,
            "right_raw": np.ones((21, 3), dtype=np.float32) * 0.5,
            "pose": {},
            "has_left": False,
            "has_right": True,
        }
        orig_extract = recognizer.extractor.extract_landmarks
        recognizer.extractor.extract_landmarks = lambda frame: (
            np.zeros(126, dtype=np.float32),
            frame.copy(),
            True,
            fake_spatial,
        )
        try:
            # En modo 'words', no debe clasificar letras geométricas ni devolver letras en top3 de la red
            recognizer.set_mode("words")
            _, pred_words = recognizer.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
            self.assertNotEqual(pred_words["source"], "letter_geometry")
            self.assertTrue(all(len(item["english"]) > 1 for item in pred_words["top3"]))

            # En modo 'letters', sí debe clasificar solo letras (geometría o red filtrada a letras)
            recognizer.set_mode("letters")
            _, pred_letters = recognizer.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
            self.assertNotEqual(pred_letters["source"], "word_rules")
            self.assertTrue(all(len(item["english"]) == 1 and item["english"].isalpha() for item in pred_letters["top3"]))
        finally:
            recognizer.extractor.extract_landmarks = orig_extract

    def test_word_classifier_gracias_and_drop_protection(self):
        # Mano plana abierta (todos los dedos extendidos respecto a muñeca local)
        open_norm = np.zeros((21, 3), dtype=np.float32)
        for pip, tip in [(2, 4), (6, 8), (10, 12), (14, 16), (18, 20)]:
            open_norm[pip] = [0.0, -0.08, 0.0]
            open_norm[tip] = [0.0, -0.18, 0.0]
        open_norm[17] = [-0.04, -0.05, 0.0]
        open_norm[2] = [0.04, -0.05, 0.0]
        open_norm[4] = [0.10, -0.08, 0.0]

        # Caso 1: "Gracias" a la altura de la barbilla aunque la muñeca quede apenas más abajo
        raw_chin = np.zeros((21, 3), dtype=np.float32)
        raw_chin[0] = [0.50, 0.56, 0.0]
        raw_chin[9] = [0.50, 0.44, 0.0]
        raw_chin[12] = [0.50, 0.36, 0.0]  # palm_y promedio ~ 0.453, nariz en 0.35 -> diff_y ~ +0.103
        spatial_gracias = {
            "has_left": False,
            "has_right": True,
            "right_norm": open_norm,
            "right_raw": raw_chin,
            "pose": {"nose": np.array([0.50, 0.35, 0.0], dtype=np.float32)},
        }
        res_gracias = analyze_gestures_and_words(spatial_gracias, [[0.50, 0.56, 0.0]] * 4)
        self.assertIsNotNone(res_gracias)
        self.assertEqual(res_gracias["word"], "thank_you")

        # Caso 2: Mano abierta bajando verticalmente por el pecho NO debe disparar "Por favor"
        raw_chest = np.zeros((21, 3), dtype=np.float32)
        raw_chest[0] = [0.50, 0.78, 0.0]
        raw_chest[9] = [0.50, 0.68, 0.0]
        raw_chest[12] = [0.50, 0.60, 0.0]
        spatial_drop = {
            "has_left": False,
            "has_right": True,
            "right_norm": open_norm,
            "right_raw": raw_chest,
            "pose": {"nose": np.array([0.50, 0.35, 0.0], dtype=np.float32)},
        }
        motion_drop = [
            [0.50, 0.55, 0.0],
            [0.50, 0.63, 0.0],
            [0.50, 0.71, 0.0],
            [0.50, 0.78, 0.0],
        ]
        res_drop = analyze_gestures_and_words(spatial_drop, motion_drop)
        self.assertIsNone(res_drop)

    def test_lsp_feature_extractor_shape_and_scale_invariance(self):
        def make_spatial(origin, scale):
            hand_norm = np.zeros((21, 3), dtype=np.float32)
            hand_norm[9] = [0.0, -0.12 * scale, 0.0]
            hand_norm[8] = [0.06 * scale, -0.20 * scale, 0.0]
            l_sh = np.array([origin[0] - 0.2 * scale, origin[1] + 0.2 * scale, 0.0], dtype=np.float32)
            r_sh = np.array([origin[0] + 0.2 * scale, origin[1] + 0.2 * scale, 0.0], dtype=np.float32)
            nose = np.array([origin[0], origin[1], 0.0], dtype=np.float32)
            r_raw = np.zeros((21, 3), dtype=np.float32)
            r_raw[0] = [origin[0] + 0.1 * scale, origin[1] + 0.1 * scale, 0.0]
            return {
                "left_norm": None,
                "right_norm": hand_norm,
                "left_raw": None,
                "right_raw": r_raw,
                "pose": {"nose": nose, "l_shoulder": l_sh, "r_shoulder": r_sh},
            }

        f1 = extract_lsp_features(make_spatial((0.40, 0.30), 1.0))
        f2 = extract_lsp_features(make_spatial((0.60, 0.45), 0.7))

        self.assertEqual(f1.shape, (138,))
        self.assertEqual(f1.dtype, np.float32)
        self.assertTrue(np.all(f1[:126] >= -4.0) and np.all(f1[:126] <= 4.0))
        self.assertTrue(np.all(f1[126:] >= -3.0) and np.all(f1[126:] <= 3.0))
        np.testing.assert_allclose(f1, f2, atol=1e-5)

    def test_compact_lsp_model_forward_and_recognizer_loading(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            classes = np.array(["COMER", "HOLA", "YO"])
            model = CompactLSPModel(num_classes=len(classes), input_dim=138, hidden_dim=64)
            torch.save(model.state_dict(), os.path.join(tmp_dir, "best_model.pth"))
            np.save(os.path.join(tmp_dir, "label_encoder_classes.npy"), classes)
            with open(os.path.join(tmp_dir, "model_config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "architecture": "CompactLSPModel",
                        "input_dim": 138,
                        "hidden_dim": 64,
                        "dropout": 0.45,
                        "use_velocity": True,
                        "seq_len": 30,
                        "num_classes": 3,
                    },
                    f,
                )

            rec = ASLRecognizer(
                models_dir=tmp_dir,
                confidence_threshold=0.0,
                mode="words",
                model_profile="lsp",
                min_consistent=1,
            )
            open_norm = np.zeros((21, 3), dtype=np.float32)
            for pip, tip in [(2, 4), (6, 8), (10, 12), (14, 16), (18, 20)]:
                open_norm[pip] = [0.0, -0.08, 0.0]
                open_norm[tip] = [0.0, -0.18, 0.0]
            fake_raw = np.ones((21, 3), dtype=np.float32) * 0.25
            fake_spatial = {
                "left_norm": None,
                "right_norm": open_norm,
                "left_raw": None,
                "right_raw": fake_raw,
                "pose": {"nose": np.array([0.5, 0.4, 0.0], dtype=np.float32)},
                "has_left": False,
                "has_right": True,
            }
            fake_spatial["lsp_features"] = extract_lsp_features(fake_spatial)
            rec.extractor.extract_landmarks = lambda frame: (
                np.zeros(126, dtype=np.float32),
                frame.copy(),
                True,
                fake_spatial,
            )

            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            for _ in range(30):
                _, pred = rec.process_frame(dummy)

            self.assertEqual(pred["model_profile"], "lsp")
            self.assertEqual(pred["source"], "neural_net")
            self.assertIn(pred["spanish_label"], ("Comer", "Hola", "Yo"))

    def test_colab_notebook_valid_json_and_python_syntax(self):
        nb_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "notebooks",
            "Entrenamiento_LSP_PUCP_Colab.ipynb",
        )
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 7)

        for idx, cell in enumerate(code_cells):
            lines = [
                ln for ln in cell.get("source", [])
                if not ln.lstrip().startswith(("!", "%"))
            ]
            compile("".join(lines), f"colab_cell_{idx}", "exec")

if __name__ == "__main__":
    unittest.main()
