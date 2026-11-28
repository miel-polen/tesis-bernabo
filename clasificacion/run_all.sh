#!/usr/bin/env bash
# Corre todos los experimentos de clasificación de la tesis y después los análisis.
# Se ejecuta desde la carpeta que contiene a clasificacion/, para que el paquete se
# pueda importar. Necesita la carpeta con los recortes de los granos (una
# subcarpeta por vidrio) y, para entrenar en un tiempo razonable, una GPU. El
# metadato de tamaño se lee de clasificacion/data/metadata.csv.
#
# Si hay varias GPU elige la que tiene más memoria libre y la fija con
# CUDA_VISIBLE_DEVICES. Con --gpu <índice> se elige una a mano y con --gpu cpu se
# entrena en la CPU.
#
# Uso:
#   bash clasificacion/run_all.sh --dataset-path RUTA/full_data
#   bash clasificacion/run_all.sh --dataset-path RUTA/full_data --gpu 1
#   PYTHON=RUTA/venv/bin/python bash clasificacion/run_all.sh --dataset-path RUTA/full_data
set -euo pipefail

PY="${PYTHON:-python3}"
DATASET_PATH=""
GPU_ARG=""   # vacío: automática | <índice>: esa GPU | cpu: sin GPU
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-path) DATASET_PATH="$2"; shift 2;;
    --gpu) GPU_ARG="$2"; shift 2;;
    *) echo "argumento desconocido: $1"; exit 1;;
  esac
done
if [[ -z "$DATASET_PATH" ]]; then
  echo "Error: falta --dataset-path <carpeta de recortes>."; exit 1
fi

# Todos los entrenamientos usan una sola placa, que torch ve como cuda:0. Si
# CUDA_VISIBLE_DEVICES ya viene definida, se respeta.
select_gpu() {
  if [[ "$GPU_ARG" == "cpu" ]]; then
    export CUDA_VISIBLE_DEVICES=""
    echo "[gpu] se usa la CPU"; return
  fi
  if [[ -n "$GPU_ARG" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ARG"
    echo "[gpu] GPU $GPU_ARG"; return
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "[gpu] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (ya definida)"; return
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[gpu] no está nvidia-smi; elige torch"; return
  fi
  local best_idx="" best_free=-1 idx free
  while IFS=',' read -r idx free; do
    idx="${idx//[[:space:]]/}"; free="${free//[[:space:]]/}"
    [[ "$idx" =~ ^[0-9]+$ && "$free" =~ ^[0-9]+$ ]] || continue
    if (( free > best_free )); then best_free="$free"; best_idx="$idx"; fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  if [[ -n "$best_idx" ]]; then
    export CUDA_VISIBLE_DEVICES="$best_idx"
    echo "[gpu] GPU $best_idx (${best_free} MiB libres)"
  else
    echo "[gpu] no se pudo leer nvidia-smi; elige torch"
  fi
}
select_gpu

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# Antes de empezar, comprobar que el paquete está completo
if ! "$PY" -c "import clasificacion, clasificacion.core, clasificacion.experiments, clasificacion.analysis" 2>/dev/null; then
  echo "Error: no se puede importar el paquete clasificacion." >&2
  echo "  Intérprete : $("$PY" -c 'import sys; print(sys.executable)' 2>/dev/null) ($("$PY" --version 2>&1))" >&2
  echo "  Se busca en: $REPO_ROOT/clasificacion" >&2
  for sub in core experiments analysis; do
    if [[ -d "$REPO_ROOT/clasificacion/$sub" ]]; then echo "  clasificacion/$sub : está" >&2
    else echo "  clasificacion/$sub : FALTA" >&2; fi
  done
  exit 1
fi

DP=(--dataset-path "$DATASET_PATH")
RES="results/clasificacion"
mkdir -p "$RES"

# Si un paso falla se anota y se sigue con el resto, para no perder horas de
# entrenamiento por un error en un análisis. Al final se listan los pasos que
# fallaron y el script termina con error.
FAILED_STEPS=()

run_step() {   # run_step "<nombre>" <comando...>
  local label="$1"; shift
  echo "== $label =="
  local code=0
  "$@" || code=$?
  if (( code != 0 )); then
    echo "!! FALLÓ (código $code): $label" >&2
    FAILED_STEPS+=("$label")
  fi
}

echo "############ EXPERIMENTOS ############"
run_step "4.1 piloto" \
  $PY -m clasificacion.experiments.pilot_v1 "${DP[@]}" --output-dir "$RES/pilot_v1"

run_step "4.2 experimento principal (16 configuraciones x 5 semillas)" \
  $PY -m clasificacion.experiments.main_factorial "${DP[@]}" --output-dir "$RES/main_factorial"

for S in 42 123 2026; do
  run_step "4.2.6 control del tamaño (DenseNet-121, validación por vidrios, semilla $S)" \
    $PY -m clasificacion.experiments.size_ablation "${DP[@]}" --models densenet121 --group-aware-val \
        --seed "$S" --output-dir "$RES/size_ablation/seed_$S"
done

run_step "4.3 subconjunto de 10 clases" \
  $PY -m clasificacion.experiments.reduced_10class "${DP[@]}" --output-dir "$RES/reduced_10class"

run_step "4.4.1 binaria agregada (taxón contra Agrupae clasum)" \
  $PY -m clasificacion.experiments.binary_aggregated "${DP[@]}" --base-output-dir "$RES/binary_aggregated"

run_step "4.4.2 binaria uno contra el resto (5 taxones x 5 semillas)" \
  $PY -m clasificacion.experiments.binary_one_vs_rest "${DP[@]}" --base-output-dir "$RES/binary_one_vs_rest"

run_step "4.4.3 validación cruzada por vidrio positivo (24 pliegues)" \
  $PY -m clasificacion.experiments.binary_loo_cv "${DP[@]}" --output-dir "$RES/binary_loo_cv"

echo "############ ANÁLISIS (no necesitan GPU) ############"
run_step "4.2.2 resumen y ranking (Welch con FDR)" \
  $PY -m clasificacion.analysis.aggregate_5_seeds --base-output-dir "$RES/main_factorial"

run_step "4.2.8 comparaciones pareadas (McNemar con FDR)" \
  $PY -m clasificacion.analysis.paired_significance --base-output-dir "$RES/main_factorial"

run_step "4.2.8 tabla de las 120 comparaciones" \
  $PY -m clasificacion.analysis.pairwise_table_120

run_step "4.2.5 ANOVA factorial y Tukey" \
  $PY -m clasificacion.analysis.anova_factors --base-output-dir "$RES/main_factorial"

# Usa los test_predictions.csv guardados; no necesita las imágenes ni los checkpoints.
run_step "4.2.7 recall por clase" \
  $PY -m clasificacion.analysis.per_class_recall --base-output-dir "$RES/main_factorial"

run_step "4.2.7 Spearman entre las tres mejores configuraciones" \
  $PY -m clasificacion.analysis.spearman_top3 --base-output-dir "$RES/main_factorial"

run_step "4.2.7 matriz de confusión de 30 clases" \
  $PY -m clasificacion.analysis.confusion_30class

run_step "4.2.7 sesgo de conteo por clase" \
  $PY -m clasificacion.analysis.count_bias_30class

# Figuras 4.1 a 4.6. Van después del ranking y del recall por clase, porque usan
# sus CSV.
run_step "4.2 figuras del experimento principal" \
  $PY -m clasificacion.analysis.report_figures --base-output-dir "$RES/main_factorial"

# Cómo queda el factorial sin las dos clases cuyo vidrio de test no se parece al
# de entrenamiento. Vuelve a puntuar las predicciones, no reentrena.
run_step "4.2.7 sensibilidad a la exclusión de Mentha y Schinus" \
  $PY -m clasificacion.analysis.class_exclusion_sensitivity --base-output-dir "$RES/main_factorial" \
      --exclude "Lamiaceae_Mentha pulegium,Anacardiaceae_Schinus longifolia"

run_step "4.2.7 ranking con y sin las clases excluidas" \
  $PY -m clasificacion.analysis.class_exclusion_ranking --base-output-dir "$RES/main_factorial"

run_step "4.2.6 tablas del control del tamaño (3 semillas)" \
  $PY -m clasificacion.analysis.size_ablation_tables --runs "$RES/size_ablation/seed_*" \
      --out-dir "$RES/size_ablation/tables"

run_step "3.2.2 distribución del tamaño de grano" \
  $PY -m clasificacion.analysis.size_distribution --data-dir "$DATASET_PATH" \
      --factorial-dir "$RES/main_factorial"

run_step "4.4.3 tablas de la validación cruzada" \
  $PY -m clasificacion.analysis.binary_loo_tables --cv-dir "$RES/binary_loo_cv" \
      --fixed-dir "$RES/binary_one_vs_rest"

run_step "4.4.3 detalle por pliegue (tabla 4.21)" \
  $PY -m clasificacion.analysis.binary_loo_breakdown --loo-dir "$RES/binary_loo_cv" \
      --fixed-dir "$RES/binary_one_vs_rest"

run_step "esquemas de los protocolos" \
  $PY "$REPO_ROOT/clasificacion/analysis/protocol_diagrams.py"

run_step "esquema de la validación cruzada" \
  $PY "$REPO_ROOT/clasificacion/analysis/loo_cv_diagram.py"

# mentha_296_review.py no está acá porque necesita una revisión a mano entre sus
# subcomandos (ver su docstring).

echo
if (( ${#FAILED_STEPS[@]} == 0 )); then
  echo "Listo: terminaron todos los pasos."
else
  echo "Terminó con errores; ${#FAILED_STEPS[@]} paso(s) no se completaron:" >&2
  for step in "${FAILED_STEPS[@]}"; do echo "  - $step" >&2; done
  echo "Los resultados de esos pasos faltan o son viejos; hay que volver a correrlos." >&2
  exit 1
fi
