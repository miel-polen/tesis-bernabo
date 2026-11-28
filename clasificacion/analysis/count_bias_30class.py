"""Sesgo de conteo por clase a partir de la matriz de confusión de 30 clases.

Lee la matriz de conteos sumados de las 5 semillas de DenseNet-121 en gris sin
tamaño (la que genera `confusion_30class.py`) y calcula, por clase: reales (suma
de la fila), predichos (suma de la columna), cociente predichos/reales,
|ln(cociente)|, precisión y recall.

Uso:
    python -m clasificacion.analysis.count_bias_30class
"""
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path("results/clasificacion/main_factorial/analysis/confusion_30class")
STEM = "confusion_30clases_densenet121_gris"


def count_bias(counts: pd.DataFrame) -> pd.DataFrame:
    tp = pd.Series(np.diag(counts), index=counts.index)
    real = counts.sum(axis=1)
    pred = counts.sum(axis=0).reindex(counts.index)
    out = pd.DataFrame({"reales": real, "predichos": pred, "cociente": pred / real,
                        "precision_pct": 100 * tp / pred, "recall_pct": 100 * tp / real})
    out["abs_ln_cociente"] = np.log(out.cociente).abs()
    out.index.name = "clase"
    return out.sort_values("cociente", ascending=False)


def main() -> None:
    counts = pd.read_csv(DIR / f"{STEM}_conteos.csv", index_col=0)
    assert list(counts.index) == list(counts.columns)
    assert int(counts.to_numpy().sum()) == 82395
    tab = count_bias(counts)
    tab.to_csv(DIR / f"{STEM}_sesgo_conteo.csv")

    with pd.option_context("display.width", 200):
        print(tab.round(4).to_string())
        print("\ntop 5 |ln(cociente)|:")
        print(tab.sort_values("abs_ln_cociente", ascending=False).head(5).round(4).to_string())
    print("\ncociente > 1,2:", int((tab.cociente > 1.2).sum()),
          "  cociente < 0,8:", int((tab.cociente < 0.8).sum()))


if __name__ == "__main__":
    main()
