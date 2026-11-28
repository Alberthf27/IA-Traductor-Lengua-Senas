import os
import sys
import base64
import threading
import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration, WebRtcMode

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.download_model import download_asl_models
from src.recognizer import ASLRecognizer
from src.tts_engine import TextToSpeechManager
from src.sentence_builder import MorphosyntacticSentenceAssembler

st.set_page_config(
    page_title="Traductor de Lengua de Señas a Voz",
    page_icon="🤟",
    layout="wide",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 1.2rem;
    }
    .sentence-box {
        background-color: #EFF6FF;
        border-radius: 12px;
        padding: 16px 20px;
        border: 2px solid #3B82F6;
        margin-bottom: 15px;
    }
    .sentence-text {
        font-size: 1.7rem;
        font-weight: 700;
        color: #1E40AF;
        word-break: break-word;
    }
    .pred-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 6px solid #10B981;
        margin-bottom: 15px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .word-active {
        font-size: 2.2rem;
        font-weight: 800;
        color: #047857;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤟 Traductor de Lenguaje de Señas a Voz y Frases</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Reconocimiento de Señas (ASL / LSP Perú) y Construcción de Oraciones en Tiempo Real</div>', unsafe_allow_html=True)

lsp_weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_lsp", "best_model.pth")
has_lsp_model = os.path.exists(lsp_weights_path)

with st.sidebar:
    st.header("⚙️ Configuración")
    profile_label = st.selectbox(
        "Modelo de IA:",
        ["ASL Base (77 clases)", "LSP Perú - PUCP"],
        index=1 if has_lsp_model else 0,
    )
    requested_profile = "lsp" if "LSP" in profile_label else "asl"
    if requested_profile == "lsp" and not has_lsp_model:
        st.info("No se encontró `models_lsp/best_model.pth`. Usando **ASL Base**.")
        active_profile = "asl"
    else:
        active_profile = requested_profile

    mode_label = st.radio(
        "Modo de reconocimiento:",
        ["Palabras y Frases", "Abecedario (A-Z)", "Mixto (Auto)"],
        index=0,
    )
    selected_mode = {
        "Palabras y Frases": "words",
        "Abecedario (A-Z)": "letters",
        "Mixto (Auto)": "auto",
    }[mode_label]

    confidence_thresh = st.slider("Umbral de confianza mínima:", 0.30, 0.90, 0.60, 0.05)
    stability_frames = st.slider("Estabilidad (frames consecutivos):", 2, 8, 4, 1)

    st.divider()
    st.header("📖 Guía Rápida")
    with st.expander("Señas y frases esenciales (LSP / ASL)"):
        st.markdown("""
        - **LSP (13 esenciales):** Yo, Tú, Cómo, Bien, Sí, No, Casa, Comer, Caminar, Hermano, Mamá, Pensar, Cuánto.
        - **Frases LSP automáticas:** *Yo + Comer* → "Quiero comer.", *Cómo + Tú* → "¿Cómo estás?", *Yo + Casa* → "Voy a casa."
        - **ASL:** Hola, Gracias, Por favor, Agua, Comer, Beber, Ayuda, Sí, No, Te quiero.
        """)

@st.cache_resource(show_spinner="Cargando modelo de reconocimiento...")
def load_recognizer(profile: str = "asl"):
    if profile == "asl":
        download_asl_models()
    return ASLRecognizer(confidence_threshold=0.60, mode="words", model_profile=profile)

@st.cache_resource
def load_tts():
    return TextToSpeechManager()

recognizer = load_recognizer(active_profile)
tts = load_tts()
sentence_assembler = MorphosyntacticSentenceAssembler()
recognizer.confidence_threshold = confidence_thresh
recognizer.set_mode(selected_mode)
recognizer.stabilizer.min_consistent = stability_frames

if "sentence" not in st.session_state:
    st.session_state.sentence = []
if "audio_to_play" not in st.session_state:
    st.session_state.audio_to_play = None

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
)


class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.stable_word = None
        self.raw_word = None
        self.confidence = 0.0
        self.source = None
        self.top3 = []
        self.pending_commits = []

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        ann_frame, pred_info = recognizer.process_frame(img)
        stable = pred_info.get("spanish_label")
        raw = pred_info.get("raw_spanish_label")
        conf = pred_info.get("confidence", 0.0)

        with self.lock:
            self.stable_word = stable
            self.raw_word = raw
            self.confidence = conf
            self.source = pred_info.get("source")
            self.top3 = pred_info.get("top3", [])
            if stable and pred_info.get("should_commit", False):
                self.pending_commits.append(stable)

        if stable:
            cv2.rectangle(ann_frame, (10, 40), (420, 92), (0, 0, 0), -1)
            cv2.putText(ann_frame, f"{stable} ({conf*100:.0f}%)", (20, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(ann_frame, format="bgr24")


col_cam, col_info = st.columns([3, 2])

with col_cam:
    st.markdown("### 📷 Cámara Web (WebRTC)")
    webrtc_ctx = webrtc_streamer(
        key="sign-translator",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    st.caption("Haz clic en **START** y permite el acceso a tu cámara. Funciona en PC, móvil y Streamlit Cloud.")

current_stable = None
current_raw = None
current_conf = 0.0
current_source = None
current_top3 = []

if webrtc_ctx and webrtc_ctx.video_processor:
    with webrtc_ctx.video_processor.lock:
        if webrtc_ctx.video_processor.pending_commits:
            st.session_state.sentence.extend(webrtc_ctx.video_processor.pending_commits)
            webrtc_ctx.video_processor.pending_commits.clear()
        current_stable = webrtc_ctx.video_processor.stable_word
        current_raw = webrtc_ctx.video_processor.raw_word
        current_conf = webrtc_ctx.video_processor.confidence
        current_source = webrtc_ctx.video_processor.source
        current_top3 = list(webrtc_ctx.video_processor.top3)

with col_info:
    st.markdown("### 💬 Oración Natural Ensamblada")
    frase_mostrar = sentence_assembler.assemble(st.session_state.sentence)
    st.markdown(f"""
    <div class="sentence-box">
        <div class="sentence-text">{frase_mostrar if frase_mostrar else "<i>(Haz señas para formar tu frase...)</i>"}</div>
    </div>
    """, unsafe_allow_html=True)

    c_b1, c_b2, c_b3 = st.columns(3)
    with c_b1:
        if st.button("➕ Agregar", use_container_width=True):
            if current_stable:
                st.session_state.sentence.append(current_stable)
                st.rerun()
    with c_b2:
        if st.button("⬅️ Borrar", use_container_width=True):
            if st.session_state.sentence:
                st.session_state.sentence.pop()
                st.rerun()
    with c_b3:
        if st.button("🗑️ Limpiar", use_container_width=True):
            st.session_state.sentence = []
            st.session_state.audio_to_play = None
            recognizer.reset_state()
            st.rerun()

    if st.button("🔊 Reproducir Oración en Voz Alta", use_container_width=True, type="primary"):
        if frase_mostrar:
            tts.speak_async(frase_mostrar)
            st.session_state.audio_to_play = tts.generate_audio_bytes(frase_mostrar)
        else:
            st.warning("Agrega primero algunas señas a la oración.")

    if st.session_state.audio_to_play:
        b64_audio = base64.b64encode(st.session_state.audio_to_play).decode()
        audio_html = f"""
        <audio id="audioPlayer" autoplay controls style="width: 100%; margin-top: 8px;">
            <source src="data:audio/mp3;base64,{b64_audio}" type="audio/mp3">
        </audio>
        <script>
            var p = document.getElementById('audioPlayer');
            if (p) {{ p.currentTime = 0; p.play().catch(function(){{}}); }}
        </script>
        """
        st.components.v1.html(audio_html, height=60)

    st.markdown("### 🎯 Seña Actual en Pantalla")
    if current_stable:
        source_names = {"word_rules": "Reglas", "letter_geometry": "Geometría", "neural_net": "Red Neuronal"}
        src_tag = source_names.get(current_source, "Estable")
        st.markdown(f"""
        <div class="pred-card">
            <div class="word-active">{current_stable}</div>
            <div>Confianza: <b>{current_conf*100:.1f}%</b> · Origen: <b>{src_tag}</b></div>
        </div>
        """, unsafe_allow_html=True)
    elif current_raw:
        st.info(f"⏳ Confirmando seña: {current_raw}...")
    else:
        st.info("🖐️ Esperando seña estable frente a la cámara...")

    if len(current_top3) > 1:
        st.caption("🔄 Alternativas rápidas (Top-3):")
        alt_cols = st.columns(min(3, len(current_top3)))
        for idx, item in enumerate(current_top3[:3]):
            lbl_alt = item["spanish"]
            prob_alt = item["prob"]
            with alt_cols[idx]:
                if st.button(f"{lbl_alt} ({prob_alt*100:.0f}%)", key=f"top3_{idx}_{lbl_alt}", use_container_width=True):
                    if st.session_state.sentence:
                        st.session_state.sentence[-1] = lbl_alt
                    else:
                        st.session_state.sentence.append(lbl_alt)
                    st.rerun()
