# Clasificación de enfermedades en hojas (PlantVillage) con CNN propias y modelos preentrenados

Curso: Fundamentos de Inteligencia Artificial, Universidad Nacional Micaela Bastidas de Apurímac (UNAMBA).

Integrantes: Yenifer Aguirre Ccoscco, Noel Frank Chahuayo Juarez y Gonzalo Osmar Barreto Geri.

## Dataset

PlantVillage, versión de Kaggle [emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease):
15 clases (pimiento, papa y tomate), 20 639 imágenes RGB.

| Conjunto | Imágenes |
|---|---|
| Entrenamiento (70 %) | 14 441 |
| Validación (15 %) | 3 096 |
| Prueba (15 %) | 3 101 |

La división es estratificada por clase y fija (semilla 42), y es la misma para todos los modelos.
Es la misma proporción 70/15/15 que usa el repositorio de referencia
[CharlesWang185/plantvillage-disease-classifier](https://github.com/CharlesWang185/plantvillage-disease-classifier).

El dataset está desbalanceado: la clase más grande (Tomato Yellow Leaf Curl Virus, 3 209 imágenes) tiene unas
21 veces más imágenes que la más pequeña (Potato healthy, 152). Por eso se usaron pesos por clase y, además de la
exactitud, se reporta el F1 macro.

## Modelos

| Cuaderno | Modelo | Tipo |
|---|---|---|
| `modelos/01_MobileNetV2_PlantVillage.ipynb` | MobileNetV2 | Preentrenado (ImageNet) |
| `modelos/02_ResNet50_PlantVillage.ipynb` | ResNet50 | Preentrenado (ImageNet) |
| `modelos/03_DenseNet121_PlantVillage.ipynb` | DenseNet121 | Preentrenado (ImageNet) |
| `modelos/04_EfficientNetB0_PlantVillage.ipynb` | EfficientNetB0 | Preentrenado (ImageNet) |
| `modelos/05_ConvNeXtTiny_PlantVillage.ipynb` | ConvNeXtTiny | Preentrenado (ImageNet) |
| `modelos/06_CNN_PlantVillage.ipynb` | CNN clásica | Propia, desde cero |
| `modelos/07_CNN_Residual_PlantVillage.ipynb` | CNN residual | Propia, desde cero |

- **Preentrenados:** imágenes de 224×224, etapa 1 con la base congelada (Adam 1e-3) y etapa 2 de fine-tuning
  de las últimas capas (Adam 1e-5), hasta 10 + 10 épocas con Early Stopping.
- **CNN clásica:** 4 bloques Conv2D + ReLU + MaxPooling (32, 64, 128 y 128 filtros), Flatten, Dense 128 con L2,
  Dropout 0.2 y softmax. Imágenes de 128×128.
- **CNN residual:** 4 bloques residuales (Conv2D, BatchNorm, ReLU y atajo, como en ResNet), pooling global,
  Dropout 0.3 y softmax. Imágenes de 128×128.
- Todos usan aumento de datos (volteo horizontal, rotación y zoom) y pesos por clase.

## Resultados en prueba

| Modelo | Exactitud | F1 macro | Top-3 | Parámetros |
|---|---|---|---|---|
| **ResNet50** | **97,81 %** | **97,91 %** | 99,97 % | 23,6 M |
| ConvNeXtTiny | 96,58 % | 96,41 % | 99,81 % | 27,8 M |
| EfficientNetB0 | 96,16 % | 95,70 % | 99,68 % | 4,1 M |
| MobileNetV2 | 95,42 % | 95,18 % | 99,61 % | 2,3 M |
| CNN clásica (propia) | 95,42 % | 94,95 % | 99,74 % | 1,3 M |
| DenseNet121 | 94,42 % | 94,53 % | 99,45 % | 7,1 M |
| CNN residual (propia) | 93,71 % | 93,06 % | 99,52 % | 1,2 M |

Como referencia, el repositorio de CharlesWang185 reporta 88,3 % con ResNet-18 y 81,6 % con EfficientNet-B0
sobre el mismo dataset.

![Comparación de modelos](figuras/comparacion_modelos.png)

## Ablation test

A cada modelo se le quitó un solo componente por corrida, manteniendo todo lo demás igual.

| Cuaderno | Modelo | Componente quitado | Exactitud | F1 macro | Cambio en exactitud |
|---|---|---|---|---|---|
| `ablation/01_CNN_sinAumento.ipynb` | CNN clásica | Aumento de datos | 91,49 % | 89,24 % | −3,93 pts |
| `ablation/02_CNN_sinDropout.ipynb` | CNN clásica | Dropout | 88,17 % | 87,29 % | −7,25 pts |
| `ablation/03_CNN_2bloques.ipynb` | CNN clásica | 2 bloques en vez de 4 | 90,78 % | 89,86 % | −4,64 pts |
| `ablation/04_CNN_Residual_sinAtajos.ipynb` | CNN residual | Conexiones residuales (atajos) | 85,33 % | 79,54 % | −8,38 pts |
| `ablation/05_CNN_Residual_sinBatchNorm.ipynb` | CNN residual | BatchNormalization | 95,49 % | 94,24 % | +1,78 pts |
| `ablation/06_ResNet50_sinFineTuning.ipynb` | ResNet50 | Fine-tuning | 94,23 % | 94,80 % | −3,58 pts |

- En la CNN clásica, el componente que más aporta es el Dropout.
- En la CNN residual, los atajos son lo más importante; sin ellos el F1 macro cae 13,5 puntos, lo que indica
  que las clases con pocas imágenes se confunden mucho más.
- Quitar BatchNorm mejoró a la CNN residual. Es un resultado de una sola corrida y queda como observación.

![Ablation test](figuras/ablation.png)

## Comparación final

`08_Comparacion_Final_PlantVillage.ipynb` lee los resultados de todos los experimentos y genera las tablas y figuras
de la carpeta `figuras/`.

![Exactitud frente a tamaño](figuras/exactitud_vs_parametros.png)

![Curvas de validación](figuras/curvas_validacion.png)

![Matrices de confusión](figuras/matrices_mejores.png)

## Cómo reproducir

1. Descargar el dataset de Kaggle y dividirlo 70/15/15 con la semilla 42.
2. Subir la división comprimida a Google Drive en `IA SUSTI/plantvillage_split.zip`.
3. Abrir cada cuaderno en Google Colab con GPU T4 y ejecutar todas las celdas.
   Cada cuaderno guarda sus resultados en `IA SUSTI/RESULTADO_<modelo>/`.
4. Para el ablation, cambiar un solo interruptor en la celda de configuración (por ejemplo `USAR_DROPOUT = False`).
5. Ejecutar `08_Comparacion_Final_PlantVillage.ipynb`.
