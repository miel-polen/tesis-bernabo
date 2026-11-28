# Clasificación de granos de polen con redes convolucionales

Código de la tesis de maestría de Bernabó (2026). Tiene dos partes:

- `segmentacion/`: detecta los granos en las fotografías del microscopio y guarda un recorte por grano, junto con sus medidas (`metadata.csv`).
- `clasificacion/`: entrena y evalúa las redes sobre esos recortes y genera las tablas y figuras de los capítulos 3 y 4.

Todos los comandos se corren desde esta carpeta, la que contiene a `segmentacion/` y a `clasificacion/`.

## Estructura

```
segmentacion/
  main.py              segmenta una carpeta de fotografías
  segmentation.py      corrección de iluminación, binarización, filtros y recorte
  config.py            parámetros (los valores por defecto son los de la tesis)
  diagnose_image.py    muestra paso a paso qué pasa con una foto, para ajustar umbrales
clasificacion/
  config.py            hiperparámetros y rutas
  core/                carga de datos, modelos, entrenamiento y métricas
  experiments/         un script por experimento de la tesis
  analysis/            estadística, tablas y figuras a partir de los resultados
  data/                diccionarios de vidrios, metadata.csv y class_index.csv
  tests/               pruebas con pytest
  run_all.sh           corre todos los experimentos y análisis en orden
```

## Instalación

Las versiones de `clasificacion/requirements.txt` son las del entorno en que se corrieron los experimentos.

```
python -m venv .venv
source .venv/bin/activate
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r clasificacion/requirements.txt
```

La segmentación sólo necesita OpenCV y NumPy (`segmentacion/requirements.txt`).

## Datos

Las imágenes no vienen con el código por su tamaño. Lo que sí está en `clasificacion/data/`:

- `muestras_diccionario.csv`: cada vidrio con su clase y si se usa para entrenamiento, test o se ignora. Es el diccionario del experimento principal (30 clases).
- `muestras_diccionario_JAIIO_*.csv`: los diccionarios del subconjunto de 10 clases y de los binarios agregados.
- `metadata.csv`: las medidas de cada grano que dejó la segmentación (área, diámetro, solidez, etc.). De acá sale el metadato de tamaño.
- `class_index.csv`: el orden de las clases.

La carpeta de recortes tiene una subcarpeta por vidrio (`296`, `296_002`, ...). Se indica con `--dataset-path` o con la variable de entorno `POLEN_DATASET_PATH`. En la tesis se usaron los recortes de `crops_raw` (ver abajo).

Los demás parámetros de `clasificacion/config.py` también se pueden cambiar con variables de entorno de la forma `POLEN_<NOMBRE>`, por ejemplo `POLEN_DICTIONARY_CSV`.

## Segmentación

```
python -m segmentacion.main --input-dir RUTA/fotos --output-dir RUTA/salida --workers 4
```

Cada corrida crea `RUTA/salida/run_<fecha>_<hora>/` con:

- `crops_raw/<foto>/`: un recorte de 256 x 256 px por grano, con el fondo en blanco;
- `crops_color_normalized/<foto>/`: los mismos recortes con el color normalizado;
- `annotated/`: cada foto con los contornos aceptados dibujados;
- `metadata.csv` y un log de la corrida.

Para revisar una foto en particular (qué contornos se descartaron y por qué):

```
python -m segmentacion.diagnose_image RUTA/foto.tiff --output-dir results/diagnostico
```

## Experimentos de clasificación

| Sección | Script | Qué hace |
|---|---|---|
| 4.1 | `experiments/pilot_v1.py` | piloto, con la división por imágenes al azar |
| 4.2 | `experiments/main_factorial.py` | 4 arquitecturas x gris/RGB x con/sin tamaño x 5 semillas |
| 4.2.6 | `experiments/size_ablation.py` | control del tamaño con validación por vidrios completos |
| 4.3 | `experiments/reduced_10class.py` | subconjunto de 10 clases |
| 4.4.1 | `experiments/binary_aggregated.py` | binarios taxón contra *Agrupae clasum* |
| 4.4.2 | `experiments/binary_one_vs_rest.py` | binarios taxón contra RESTO, 5 semillas |
| 4.4.3 | `experiments/binary_loo_cv.py` | validación cruzada dejando afuera un vidrio positivo |

Cada script se corre como módulo y acepta `--help`. Por ejemplo:

```
python -m clasificacion.experiments.main_factorial --dataset-path RUTA/full_data \
    --output-dir results/clasificacion/main_factorial
```

Para reproducir todo, experimentos y análisis, en orden:

```
bash clasificacion/run_all.sh --dataset-path RUTA/full_data
```

Los análisis de `clasificacion/analysis/` sólo leen los resultados (`test_predictions.csv`, `all_seeds_results.csv`, etc.) y corren en la CPU, así que se pueden repetir sin volver a entrenar. Cada uno explica en su docstring qué lee, qué escribe y a qué tabla o figura de la tesis corresponde.

Los nombres de las carpetas de las corridas terminan en `split_v4`; los análisis las buscan por ese sufijo.

## Tests

```
python -m pytest clasificacion/tests
```

Los tests que necesitan las imágenes se saltean si no encuentran la carpeta indicada en `POLEN_DATASET_PATH`.
