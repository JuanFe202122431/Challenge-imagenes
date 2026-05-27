# 🖼️ Extracción de Características de Imágenes  
## Color • Forma • Textura

Proyecto enfocado en la extracción de descriptores visuales clásicos utilizando técnicas de visión por computador y aceleración por GPU con CUDA.  

El pipeline permite analizar imágenes mediante:

- 🎨 Descriptores de color
- 🔺 Descriptores de forma
- 🧱 Descriptores de textura
- ⚡ Procesamiento acelerado con GPU
- 🧪 Fusión temprana de características (*Early Fusion*)

---

# 📂 Estructura del Proyecto

```bash
project/
│
├── dataset/
│   ├── train/
│   ├── valid/
│   └── test/
│
├── dataset.py
├── color.py
├── shape.py
├── texture.py
├── features.py
│
├── visualizacion_dataset.py
├── pruebas.py
│
└── README.md
```

---

# ⚙️ Requisitos Previos

Se recomienda utilizar una GPU NVIDIA con soporte CUDA.

## 🔥 Instalar PyTorch con CUDA

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 📦 Librerías adicionales

```bash
pip install opencv-python pandas matplotlib scikit-learn scikit-image tqdm scipy
```

---

# 🚀 Verificar CUDA

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

Salida esperada:

```python
True
NVIDIA GeForce GTX 1650 SUPER
```

---

# 🧩 Módulos Principales

# 1️⃣ dataset.py — Gestión de Datos

Clase encargada de leer la estructura del dataset y organizar las imágenes.

## Funcionalidades

- Lectura automática de:
  - `train.csv`
  - `valid.csv`
- Creación de subconjuntos:
  - Train
  - Valid
  - Test
- Obtención de categorías

## Métodos principales

### `create_splits()`

Organiza:

```python
(ruta_imagen, etiqueta)
```

para facilitar entrenamiento y validación.

---

# 2️⃣ color.py — Descriptor de Color

Implementa histogramas de color clásicos.

## Espacios de color soportados

- RGB
- HSV
- LAB

## Funcionalidades

### `color_hist()`

Calcula histogramas:

- conjuntos
- concatenados

### `Color_pyramid()`

Aplica una pirámide espacial para capturar información local de color mediante subdivisiones de la imagen.

---

# 3️⃣ shape.py — Descriptor de Forma

Implementa extracción de características mediante:

## HOG — Histogram of Oriented Gradients

## Flujo

- Redimensionamiento
- Conversión a escala de grises
- Extracción de bordes y orientaciones

## Método principal

### `__call__()`

Retorna el vector de características de forma.

---

# 4️⃣ texture.py — Descriptor de Textura (GPU)

Implementa análisis de texturas mediante:

- Bancos de filtros
- Textones
- KMeans

con aceleración usando PyTorch + CUDA.

## Funcionalidades

### `filter_map()`

Aplica convoluciones usando:

```text
filterbank.mat
```

directamente en GPU.

---

### `create_dictionary_of_textons()`

Entrena un modelo KMeans para encontrar patrones de textura representativos.

---

### `texture_histogram()`

Genera histogramas de frecuencias de textones.

---

# 5️⃣ features.py — Orquestador de Características

Clase que integra:

- Color
- Forma
- Textura

## Funcionalidades

### `get_features_and_labels()`

- Carga imágenes desde disco
- Ejecuta extractores
- Obtiene etiquetas

---

## 🔗 Early Fusion

Concatena automáticamente descriptores:

```text
Color + Forma
Color + Textura
Forma + Textura
Color + Forma + Textura
```

para crear representaciones híbridas.

---

# 📊 visualizacion_dataset.py

Script destinado al análisis exploratorio del dataset.

## Funcionalidades

### 📈 Balanceo de clases

Genera gráficas horizontales con:

- cantidad de imágenes por clase
- distribución de subconjuntos

---

### 📋 Proporciones

Construye tablas comparativas entre:

- Train
- Valid
- Test

---
