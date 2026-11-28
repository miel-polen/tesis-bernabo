#!/usr/bin/env python3
"""Distribución del tamaño de grano en el dataset de 30 clases (sección 3.2.2, paso 2).

Sirve para ver si la cola de diámetros grandes viene de unos pocos granos sueltos
o de unas pocas clases. Sólo lee datos existentes; no se reentrena nada.

Entradas
  muestras_diccionario.csv   vidrio -> clase y uso; la lista de granos se arma con
                             el DictionaryDataset del entrenamiento sobre --data-dir
                             (56 338 granos)
  metadata.csv               diameter_px, diameter_um, touches_border, solidity y
                             laplacian_variance de cada grano
  <factorial>/seed_*/densenet121_gray_size_*/val_predictions.csv
                             imágenes de validación de cada semilla, para rearmar el
                             subconjunto de entrenamiento con el que se calcularon la
                             media y el desvío del tamaño

El tamaño, como entra a la red (modo calibrado, el de main_factorial):
  ln(diameter_px * 100/227), estandarizado con la media y el desvío (ddof = 0)
  del subconjunto de entrenamiento de cada semilla (META_NORM = "fixed"). Esas
  estadísticas no se guardaron con las corridas, así que se recalculan.

Salidas, en <factorial>/analysis/size_distribution/
  train_stats_by_seed.csv   media y desvío de ln(µm) en el entrenamiento de cada semilla
  global.csv                n, media, mediana, desvío, percentiles, mínimo y máximo,
                            asimetría y curtosis, antes y después del logaritmo
  per_class.csv             mediana, rango intercuartil, p95 y máximo por clase
  top1_by_class.csv         granos por encima del p99 global, por clase y vidrio
  top1_by_glass.csv         lo mismo por vidrio
  tail_quality.csv          touches_border, solidity y laplacian_variance de la cola
                            frente al resto, en general y dentro de las mismas clases;
                            también para los atípicos de cada clase (> Q3 + 3 RIC)
  hist_diametro.png/.pdf    histogramas del diámetro y de su logaritmo, con las tres
                            clases de mayor mediana resaltadas

Uso:
  python -m clasificacion.analysis.size_distribution --data-dir RUTA/full_data
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402

from clasificacion.core.data_loader import DictionaryDataset, _parse_dictionary_csv  # noqa: E402

UM_PER_PX = 100.0 / 227.0  # Config.SIZE_UM_PER_PX
TAIL_Q = 0.99
HIGHLIGHT = [("Acanthaceae_Dicliptera squarrosa", "Dicliptera squarrosa", "#0072B2"),
             ("Lamiaceae_Salvia guaranitica", "Salvia guaranitica", "#E69F00"),
             ("Asteraceae_Cirsium vulgare", "Cirsium vulgare", "#009E73")]
REST_COLOR = "#BDBDBD"


def load_grains(dictionary_csv: str, data_dir: str, metadata_csv: str) -> pd.DataFrame:
    _, class_names, class_to_idx = _parse_dictionary_csv(dictionary_csv)
    rows = []
    for usage in ("train", "test"):
        ds = DictionaryDataset(data_dir, dictionary_csv, usage, class_names, class_to_idx)
        rows += [(os.path.basename(p), class_names[ci], glass, usage)
                 for p, ci, glass in ds.samples]
    df = pd.DataFrame(rows, columns=["fname", "cls", "glass", "usage"])
    m = pd.read_csv(metadata_csv)
    m["fname"] = [f"{Path(o).stem}_grain_{int(g):03d}.png"
                  for o, g in zip(m.original_file, m.grain_id)]
    df = df.merge(m[["fname", "diameter_px", "diameter_um", "touches_border", "solidity",
                     "laplacian_variance"]], on="fname", how="left")
    n_missing = int(df.diameter_px.isna().sum())
    if n_missing:
        raise SystemExit(f"{n_missing} granos no tienen fila en {metadata_csv}.")
    df["log_d"] = np.log(np.maximum(df.diameter_px * UM_PER_PX, 1e-6))  # size_features.py
    return df


def train_stats(df: pd.DataFrame, factorial: Path) -> pd.DataFrame:
    pool = df[df.usage == "train"]
    rows = []
    for sd in sorted(factorial.glob("seed_*")):
        runs = sorted(sd.glob("densenet121_gray_size_split_v4_*"))
        if not runs:
            continue
        val = {os.path.basename(p) for p in pd.read_csv(runs[0] / "val_predictions.csv").image_path}
        tr = pool[~pool.fname.isin(val)]
        rows.append({"seed": int(sd.name.split("_")[1]), "n_train": len(tr), "n_val": len(val),
                     "mean_log_um": tr.log_d.mean(), "sd_log_um": tr.log_d.std(ddof=0),
                     "exp_mean_um": np.exp(tr.log_d.mean())})
    return pd.DataFrame(rows).sort_values("seed")


def global_stats(df: pd.DataFrame) -> pd.Series:
    d = df.diameter_um
    q = d.quantile([.01, .05, .25, .75, .95, .99])
    return pd.Series({
        "n": len(d), "mean": d.mean(), "median": d.median(), "sd": d.std(),
        "min": d.min(), **{f"p{round(k * 100)}": v for k, v in q.items()}, "max": d.max(),
        "skew_raw": stats.skew(d), "skew_log": stats.skew(df.log_d),
        "excess_kurtosis_raw": stats.kurtosis(d), "excess_kurtosis_log": stats.kurtosis(df.log_d),
    })


def per_class(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("cls").diameter_um
    pc = pd.DataFrame({"n": g.size(), "n_glass": df.groupby("cls").glass.nunique(),
                       "median": g.median(), "q25": g.quantile(.25), "q75": g.quantile(.75),
                       "p95": g.quantile(.95), "max": g.max()})
    pc["iqr"] = pc.q75 - pc.q25
    return pc.sort_values("median", ascending=False)


def tail_tables(df: pd.DataFrame, thr: float):
    top = df[df.diameter_um > thr]
    tc = top.cls.value_counts().rename("n_top").to_frame()
    tc["pct_of_top"] = 100 * tc.n_top / len(top)
    tc["n_class"] = df.cls.value_counts()
    tc["pct_of_class"] = 100 * tc.n_top / tc.n_class
    tc["class_pct_of_dataset"] = 100 * tc.n_class / len(df)
    tc["n_glass_top"] = top.groupby("cls").glass.nunique()
    tc["glasses"] = top.groupby("cls").glass.apply(
        lambda s: "; ".join(f"{k} ({v})" for k, v in s.value_counts().items()))
    gl = top.groupby(["glass", "cls"]).size().rename("n_top").reset_index()
    gl["n_glass_total"] = gl.glass.map(df.glass.value_counts())
    gl["pct_of_glass"] = 100 * gl.n_top / gl.n_glass_total
    return tc, gl.sort_values("n_top", ascending=False)


def quality(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    big = df.diameter_um > thr
    q25 = df.groupby("cls").diameter_um.transform(lambda s: s.quantile(.25))
    q75 = df.groupby("cls").diameter_um.transform(lambda s: s.quantile(.75))
    far = df.diameter_um > q75 + 3 * (q75 - q25)
    two = df.cls.isin([c for c, _, _ in HIGHLIGHT[:2]])
    other_tail_cls = df[big & ~two].cls.unique()
    same_other = df.cls.isin(other_tail_cls)
    groups = [
        ("top 1 %", big),
        ("resto (99 %)", ~big),
        ("top 1 %, Dicliptera y Salvia", big & two),
        ("resto de Dicliptera y Salvia", ~big & two),
        ("top 1 %, otras clases", big & ~two),
        ("resto de esas otras clases", ~big & same_other),
        ("atípicos dentro de su clase (> Q3 + 3 RIC)", far),
    ]
    rows = []
    for name, mask in groups:
        sub = df[mask]
        rows.append({"grupo": name, "n": len(sub),
                     "touches_border_pct": 100 * sub.touches_border.mean(),
                     "solidity_median": sub.solidity.median(),
                     "solidity_p10": sub.solidity.quantile(.10),
                     "solidity_lt_0_90_pct": 100 * (sub.solidity < 0.90).mean(),
                     "laplacian_median": sub.laplacian_variance.median()})
    out = pd.DataFrame(rows)
    out.attrs["far_in_top"] = int((far & big).sum())
    out.attrs["mw_solidity_p"] = stats.mannwhitneyu(df[big].solidity, df[~big].solidity).pvalue
    out.attrs["mw_laplacian_p"] = stats.mannwhitneyu(df[big].laplacian_variance,
                                                     df[~big].laplacian_variance).pvalue
    return out


def histogram(df: pd.DataFrame, thr: float, out: Path) -> None:
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    hl = [c for c, _, _ in HIGHLIGHT]
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
        for ax, col, xlab, cut in ((axes[0], "diameter_um", "Diámetro equivalente (µm)", thr),
                                   (axes[1], "log_d", "ln(diámetro en µm)", np.log(thr))):
            bins = np.linspace(df[col].min(), df[col].max(), 70)
            data = [df[~df.cls.isin(hl)][col]] + [df[df.cls == c][col] for c in hl]
            ax.hist(data, bins=bins, stacked=True,
                    color=[REST_COLOR] + [c for _, _, c in HIGHLIGHT],
                    label=[f"otras {df.cls.nunique() - len(hl)} clases"]
                    + [lbl for _, lbl, _ in HIGHLIGHT],
                    edgecolor="white", linewidth=0.3)
            ax.axvline(cut, color="#444444", lw=0.9, ls="--")
            ax.text(cut, ax.get_ylim()[1] * 0.97, " p99", ha="left", va="top", fontsize=8,
                    color="#444444")
            ax.set_xlabel(xlab)
            ax.xaxis.set_major_formatter(comma)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
            ax.grid(axis="y", color="#E5E5E5", lw=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Granos")
        axes[0].set_title("(a) Escala original", loc="left", fontsize=9.5, fontweight="bold")
        axes[1].set_title("(b) Después del logaritmo", loc="left", fontsize=9.5,
                          fontweight="bold")
        axes[0].legend(frameon=False, fontsize=8, loc="center right")
        fig.tight_layout()
        fig.savefig(out, dpi=300)
        fig.savefig(out.with_suffix(".pdf"))
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dictionary-csv", default=os.path.join("clasificacion", "data", "muestras_diccionario.csv"))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--metadata-csv", default=os.path.join("clasificacion", "data", "metadata.csv"))
    ap.add_argument("--factorial-dir", default=str(Path("results") / "clasificacion" / "main_factorial"))
    args = ap.parse_args()
    factorial = Path(args.factorial_dir)
    out_dir = factorial / "analysis" / "size_distribution"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_grains(args.dictionary_csv, args.data_dir, args.metadata_csv)
    print(f"{len(df)} granos, {df.cls.nunique()} clases, {df.glass.nunique()} vidrios")

    ts = train_stats(df, factorial)
    ts.to_csv(out_dir / "train_stats_by_seed.csv", index=False)
    print("\nEstandarización del tamaño, entrenamiento de cada semilla:\n", ts.round(4).to_string(index=False))

    gs = global_stats(df)
    gs.to_csv(out_dir / "global.csv", header=["value"])
    print("\ndiameter_um global:\n", gs.round(4).to_string())

    pc = per_class(df)
    pc.to_csv(out_dir / "per_class.csv")
    print("\nPor clase (µm):\n", pc.round(2).to_string())

    thr = df.diameter_um.quantile(TAIL_Q)
    tc, gl = tail_tables(df, thr)
    tc.to_csv(out_dir / "top1_by_class.csv")
    gl.to_csv(out_dir / "top1_by_glass.csv", index=False)
    print(f"\nTop 1 % (> {thr:.2f} µm, n = {int((df.diameter_um > thr).sum())}):\n",
          tc.round(2).to_string())
    print(gl.round(2).to_string(index=False))

    qa = quality(df, thr)
    qa.to_csv(out_dir / "tail_quality.csv", index=False)
    print("\nCalidad de la segmentación:\n", qa.round(4).to_string(index=False))
    print(f"atípicos de su clase que también están en el 1 % superior global: {qa.attrs['far_in_top']}; "
          f"Mann-Whitney cola contra resto: solidity p = {qa.attrs['mw_solidity_p']:.2e}, "
          f"laplacian p = {qa.attrs['mw_laplacian_p']:.2e}")

    histogram(df, thr, out_dir / "hist_diametro.png")
    print(f"\nTablas y hist_diametro.png/.pdf en {out_dir}")


if __name__ == "__main__":
    main()
