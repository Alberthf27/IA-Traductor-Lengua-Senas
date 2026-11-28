# Guía Técnica de Estudio: Traductor de Lengua de Señas (IA-Proyecto)

Esta guía resume y explica **de forma clara y paso a paso** cómo funciona técnicamente el proyecto, sin necesidad de leer el informe completo. Incluye los **conocimientos previos del curso de IA** necesarios para entender el **Punto IV (Aprendizaje)** y el flujo real implementado en el código.

---

## 0. Conocimientos previos del curso antes de leer el Punto IV

Antes de entrar al código de la red neuronal (`src/model.py`), conviene tener claros 6 conceptos base:

1. **Aprendizaje Supervisado y Clasificación Multiclase**
   - El modelo aprende a partir de ejemplos ya etiquetados: entra una secuencia de movimientos y la salida esperada es una de **77 clases** (26 letras + 51 palabras).
   - La red devuelve **logits** (puntajes crudos por clase). Al pasarlos por **Softmax**, se convierten en probabilidades que suman `1.0` (100%).

2. **Tensores y Dimensiones**
   - Un tensor es un arreglo multidimensional (como una matriz en 3D).
   - Aquí cada entrada tiene forma `(batch, 30, 126)`:
     - `batch`: cuántas muestras se procesan juntas (1 en vivo; 32 al entrenar).
     - `30`: ventana de tiempo (**30 fotogramas** seguidos de video).
     - `126`: características por fotograma (**2 manos × 21 puntos × 3 coordenadas `(x, y, z)`**).

3. **Redes Convolucionales 1D (CNN 1D)**
   - En imágenes 2D buscan bordes y formas; en **1D** recorren una secuencia temporal con una ventana deslizante (`kernel_size=3`) para detectar patrones locales entre fotogramas vecinos y relaciones espaciales entre articulaciones.

4. **Redes Recurrentes (LSTM y Bi-LSTM)**
   - Una seña no es una foto fija, es una **trayectoria en el tiempo**.
   - **LSTM** (*Long Short-Term Memory*) tiene memoria interna para recordar qué pasó al inicio del gesto cuando ya va por el final.
   - **Bi-LSTM** (Bidireccional) lee la secuencia de izquierda a derecha (pasado → futuro) y de derecha a izquierda (futuro → pasado), duplicando el contexto.

5. **Mecanismo de Atención (Attention)**
   - No todos los 30 fotogramas valen lo mismo: varios son transición o pausa.
   - La atención calcula un **peso** para cada fotograma y hace una suma ponderada, quedándose con los instantes donde la seña está mejor formada.

6. **Sobreajuste (*Overfitting*), Regularización y Optimización**
   - **Overfitting:** la red memoriza el dataset de entrenamiento y empeora con datos nuevos.
   - Cómo se combate en este proyecto:
     - **Dropout (0.3):** apaga al azar el 30% de las neuronas durante el entrenamiento para no depender de un solo camino.
     - **BatchNorm:** estabiliza la escala de los números entre capas.
     - **Weight Decay + Early Stopping:** frena el entrenamiento cuando la validación deja de mejorar.

---

## 1. Visión general: el recorrido de un fotograma

Cada imagen que captura la webcam atraviesa **5 etapas en cadena** coordinadas por `src/recognizer.py`:

```text
Webcam (640x480)
  │
  ▼
[1] MediaPipe Holistic + Filtro EMA + Normalización  ──► Vector de 126 números
  │
  ├──► [2] Detector Cinemático de Ápice (velocidad de la mano)
  │
  ▼
[3] Clasificador en Cascada (3 niveles, en orden):
      Nivel A: Reglas contextuales (11 palabras clave)   ── src/word_classifier.py
      Nivel B: Reglas geométricas (13 letras estáticas)  ── src/geometric_classifier.py
      Nivel C: Red Neuronal PyTorch (77 clases, 30 frames) ─ src/model.py
  │
  ▼
[4] Ensamblador Morfosintáctico (arma oraciones en español) ─ src/sentence_builder.py
  │
  ▼
[5] Síntesis de Voz TTS (Windows SAPI / gTTS en caché)   ── src/tts_engine.py
```

---

## 2. Etapa por etapa (con detalle técnico)

### Etapa 1: Extracción de puntos y limpieza (`src/landmark_extractor.py` y `src/filters.py`)
En lugar de meter imágenes RGB completas a la red (pesado y sensible a la ropa o el fondo), se extrae solo el esqueleto:

- **MediaPipe Holistic** detecta **21 puntos 3D `(x, y, z)` por cada mano**, más nariz y hombros de referencia.
- **Filtro EMA Adaptativo (`EMALandmarkFilter`):** las cámaras meten ruido de alta frecuencia (temblequeo). El filtro promedia el punto actual con el anterior usando un factor `alpha = 0.65`:
  $$\hat{p}_t = \alpha_t \cdot p_t + (1 - \alpha_t) \cdot \hat{p}_{t-1}$$
  Si movés la mano rápido, $\alpha_t$ sube automáticamente hacia `1.0` para no introducir retraso.
- **Normalización por traslación:** a los 21 puntos de cada mano se les resta la posición de la muñeca (`pts - pts[0]`). Así la muñeca siempre queda en `(0, 0, 0)` y la predicción no cambia si te corrés a la izquierda o derecha de la cámara.
- Si una mano no aparece en pantalla, sus 63 valores se rellenan con ceros.

### Etapa 2: Detector de Ápice (`src/motion_detector.py`)
¿Cómo sabe el sistema en qué momento exacto terminó una seña para agregarla a la oración?

- Calcula la velocidad instantánea ponderando muñeca (`60%`) y punta del índice (`40%`).
- Usa una **máquina de estados**:
  - `IDLE`: mano quieta.
  - `MOVING`: desplazamiento rápido (preparando la seña).
  - `DECELERATING`: frenando.
  - **`APEX`**: se dispara cuando la mano frena (`speed < 0.009`) durante 3 fotogramas seguidos después de haberse movido, con un enfriamiento (`cooldown`) de 12 fotogramas para no repetir la misma palabra.

### Etapa 3: Clasificación en cascada de 3 niveles (`src/recognizer.py`)
El sistema evalúa **en orden** y devuelve la primera coincidencia:

1. **Nivel A — Reglas contextuales (`src/word_classifier.py`):** detecta 11 palabras frecuentes (`Hola`, `Gracias`, `Por favor`, `Agua`, `Comer`, `Beber`, `Sí`, `No`, `Te quiero`, `Libro`, `Ayuda`) combinando dedos extendidos, altura respecto a la nariz y velocidad.
2. **Nivel B — Reglas geométricas (`src/geometric_classifier.py`):** mide distancias euclidianas entre puntas y nudillos para letras estáticas (`L, Y, W, V, U, I, D, F, B, K, C, O, A`).
3. **Nivel C — Red Neuronal `ImprovedASLModel` (`src/model.py`):** si ninguno de los dos niveles anteriores coincidió y el buffer ya juntó **30 fotogramas**, entra el tensor `(1, 30, 126)` a la red neuronal de **77 clases**.

*(Nota: en `models_high_acc/` existe un modelo MLP separado entrenado con `train_high_acc.py` sobre 26 clases estáticas con 98.69% de precisión, pero `src/recognizer.py` actualmente carga `models/best_model.pth`.)*

---

## 3. Punto IV explicado a fondo: La Red Neuronal (`ImprovedASLModel`)

Tiene **3,258,574 parámetros entrenables** divididos en 4 bloques secuenciales:

| Bloque | Capas en `src/model.py` | Qué hace conceptualmente |
| :--- | :--- | :--- |
| **1. Espacial (CNN 1D)** | `Conv1d(126→128, k=3)` + `BatchNorm1d` + `ReLU` + `Dropout(0.3)`<br>`Conv1d(128→256, k=3)` + `BatchNorm1d` + `ReLU` + `Dropout(0.3)` | Captura relaciones locales entre articulaciones y entre fotogramas contiguos. |
| **2. Temporal (Bi-LSTM)** | `LSTM(256 → 256, layers=2, bidirectional=True, dropout=0.3)` | Recorre los 30 frames hacia adelante y hacia atrás. Al concatenar ambos sentidos entrega un vector de **512** dimensiones por frame. |
| **3. Atención** | `Linear(512→128)` → `Tanh` → `Linear(128→1)` → `Softmax(dim=1)` | Asigna un peso $\alpha_t$ a cada frame y resume los 30 frames en un único vector de contexto de dimensión **512**. |
| **4. Clasificador (MLP)** | `Linear(512→512)` → `BN` → `ReLU` → `Dropout(0.3)`<br>`Linear(512→256)` → `BN` → `ReLU` → `Dropout(0.3)`<br>`Linear(256→77)` | Proyecta el vector de contexto a las **77 clases** finales. En inferencia se aplica `Softmax` y se toma la clase mayor si supera `confidence_threshold` (`0.35`). |

### Cómo se entrenó el modelo base (Sección 6.1.4 del informe)
- **Dataset:** 80% entrenamiento / 20% validación estratificada (77 clases).
- **Optimizador (`AdamW`):** `lr = 0.001`, `weight_decay = 0.0001`.
- **Planificador (`OneCycleLR`):** arranca con *warm-up* desde `4.3e-5`, sube hasta `1.0e-3` y luego desciende con decaimiento coseno.
- **Gradient Clipping (`max_norm = 1.0`):** recorta la norma del gradiente para evitar *exploding gradients* en la Bi-LSTM al retropropagar por 30 pasos temporales.
- **Early Stopping (`patience = 15`):** el entrenamiento corrió 42 épocas. El punto óptimo fue la **época 27** (`64.61%` de exactitud en validación, pérdida `0.8148`); desde la época 28 empezó el *overfitting* (la pérdida de entrenamiento siguió bajando pero la de validación subió).

---

## 4. Etapa final: Texto natural y Voz

- **Ensamblador (`src/sentence_builder.py`):** junta letras deletreadas consecutivas (`["H","O","L","A"]` → `"Hola"`) y transforma combinaciones clave en oraciones completas (`["Por favor", "Agua"]` → `"Por favor, ¿me das un vaso de agua?"`).
- **Motor TTS (`src/tts_engine.py`):** en Windows usa `SAPI.SpVoice` con bandera asíncrona (`SVSFlagsAsync = 1`) para hablar sin trabar el video; para web incluye `generate_audio_bytes()` con `gTTS` y `@functools.lru_cache(maxsize=128)`.
