Extracción de Características de Imágenes (Color, Forma y Textura)
Este proyecto implementa un pipeline completo para el procesamiento de imágenes, análisis estadístico y extracción de descriptores visuales utilizando técnicas de visión artificial clásica y aceleración por GPU.
📋 Requisitos Previos
Antes de ejecutar, asegúrate de tener instalada la versión de PyTorch con soporte para CUDA para aprovechar la GPU en la extracción de texturas:

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python pandas matplotlib scikit-learn scikit-image tqdm scipy

Estructura de Archivos
1. dataset.py (Gestión de Datos)
Clase Dataset: Se encarga de leer la estructura de carpetas (train, valid, test) y los archivos CSV asociados.
Funciones clave:
create_splits(): Organiza las rutas de las imágenes y sus etiquetas en listas accesibles para el entrenamiento y la validación.
2. color.py (Descriptor de Color)
Clase Color: Extrae histogramas de color de las imágenes.
Funciones clave:
color_hist(): Calcula histogramas conjuntos o concatenados.
Color_pyramid(): Aplica una pirámide espacial para capturar información de color local dividiendo la imagen en parches.
Soporta espacios de color: RGB, HSV y LAB.
3. shape.py (Descriptor de Forma)
Clase Shape: Utiliza el algoritmo HOG (Histogram of Oriented Gradients).
Funciones clave:
__call__: Redimensiona la imagen, la convierte a escala de grises y extrae el vector de características de forma basado en bordes y orientaciones.
4. texture.py (Descriptor de Textura en GPU)
Clase Texture: Implementa un análisis de texturas mediante Bancos de Filtros y Textones.
Funciones clave:
filter_map(): Aplica el archivo filterbank.mat mediante convoluciones en GPU (usando PyTorch).
create_dictionary_of_textons(): Entrena un modelo KMeans para identificar los patrones de textura (textones) más importantes.
texture_histogram(): Genera un histograma de frecuencia de textones para cada imagen.
5. features.py (Orquestador de Características)
Clase Features: Reúne los tres extractores anteriores.
Funciones clave:
get_features_and_labels(): Carga las imágenes físicamente del disco y ejecuta los tres extractores.
Early Fusion: Automáticamente concatena los vectores (ej: Color + Textura, Color + Forma + Textura) para crear descriptores híbridos.
🚀 Scripts Principales
📊 visualizacion_dataset.py
Este script se utiliza para el análisis exploratorio de los datos antes de extraer características.
Análisis de Balanceo: Genera gráficas de barras horizontales con la cantidad de imágenes por clase.
Proporciones: Crea tablas comparativas de la distribución de clases en Train, Valid y Test.
Muestra Visual: Genera una tabla de ejemplos con 4 columnas (Clase, Imagen Train, Imagen Valid, Imagen Test) para verificar la calidad de las imágenes y el preprocesamiento.
🧪 pruebas.py
Es el punto de entrada principal para la extracción de datos. Su flujo es:
Instancia el Dataset.
Configura los parámetros de Color, Shape y Texture.
Entrena el diccionario de textones con una muestra de imágenes de entrenamiento.
Ejecuta la extracción masiva de características.
Guarda los resultados en diccionarios para su posterior uso en modelos de Machine Learning.