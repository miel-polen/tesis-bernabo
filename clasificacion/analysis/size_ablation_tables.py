"""Tablas y figuras del control del tamaño con varias semillas (sección 4.2.6).

Lee los size_ablation_fixed_summary.csv que deja experiments/size_ablation.py
(uno por semilla) y calcula:

  - la exactitud de test de cada condición entre semillas (media y desvío);
  - el efecto pareado dentro de cada semilla, Δ = exactitud(con tamaño) -
    exactitud(sin tamaño), con IC 95 % basado en t. Como la validación depende
    de la semilla, la variación entre semillas es la principal fuente de
    incertidumbre;
  - las mismas tablas en Markdown;
  - dos figuras: barras de exactitud y diferencias pareadas con su intervalo.

Las condiciones se identifican por size_mode, así que se pueden juntar varias
representaciones del tamaño en una misma llamada.

Uso:
  python -m clasificacion.analysis.size_ablation_tables \
      --runs "results/clasificacion/size_ablation/seed_*" \
      --out-dir results/clasificacion/size_ablation/tables

  # con nombres para las condiciones (size_mode=etiqueta, se puede repetir)
  python -m clasificacion.analysis.size_ablation_tables \
      --runs "results/clasificacion/size_ablation/seed_*" \
      --label calibrated="Tamaño físico" --label scalar="Escalar de área"
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

SUMMARY_NAME = "size_ablation_fixed_summary.csv"


def _load_summaries(patterns):
    frames = []
    for pattern in patterns:
        for d in sorted(glob.glob(pattern)):
            path = os.path.join(d, SUMMARY_NAME) if os.path.isdir(d) else d
            if not os.path.isfile(path):
                continue
            df = pd.read_csv(path)
            if "seed" not in df.columns:  # si falta la columna, la semilla sale del nombre de la carpeta
                m = re.search(r"seed(\d+)", os.path.basename(os.path.dirname(path)))
                df["seed"] = int(m.group(1)) if m else -1
            df["source_dir"] = os.path.dirname(path)
            frames.append(df)
    if not frames:
        raise SystemExit(f"No hay ningún {SUMMARY_NAME} en {patterns}")
    return pd.concat(frames, ignore_index=True)


def _as_bool(series):
    return series.astype(str).str.lower().isin(["true", "1"])


def _t_ci(values, alpha=0.05):
    """IC de la media con t de Student. Devuelve (media, inferior, superior, desvío)."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    n = len(v)
    mean, std = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return mean, float("nan"), float("nan"), 0.0
    half = stats.t.ppf(1 - alpha / 2, n - 1) * std / np.sqrt(n)
    return mean, mean - half, mean + half, std


def analyze(df, labels):
    df = df.copy()
    df["is_size"] = _as_bool(df["use_pollen_size"])
    # la condición es la representación del tamaño que entra a la red
    df["condition"] = df.apply(
        lambda r: labels.get(str(r["size_mode"]), str(r["size_mode"]))
        if r["is_size"] else "Sin metadato", axis=1)

    # Exactitud por condición entre semillas. Se deja una fila por (condición,
    # semilla): la corrida sin tamaño es la misma para todos los size_mode de una
    # semilla, y contarla varias veces achicaría el intervalo.
    dedup = (df.groupby(["condition", "seed"], as_index=False)["test_acc"].mean())
    acc_rows = []
    for cond, g in dedup.groupby("condition"):
        mean, lo, hi, std = _t_ci(g["test_acc"] * 100)
        acc_rows.append({"condition": cond, "n_seeds": len(g),
                         "acc_mean": mean, "acc_std": std,
                         "ci_low": lo, "ci_high": hi})
    acc = pd.DataFrame(acc_rows).sort_values("acc_mean", ascending=False)

    # efecto pareado contra la corrida sin tamaño de la misma semilla
    delta_rows = []
    for (src, mode), g in df.groupby(["source_dir", "size_mode"]):
        sz = g[g["is_size"]]
        no = g[~g["is_size"]]
        if sz.empty or no.empty:
            continue
        cond = labels.get(str(mode), str(mode))
        delta_rows.append({
            "condition": cond, "seed": int(sz["seed"].iloc[0]),
            "acc_size": float(sz["test_acc"].iloc[0]) * 100,
            "acc_nosize": float(no["test_acc"].iloc[0]) * 100,
            "delta_pp": (float(sz["test_acc"].iloc[0]) - float(no["test_acc"].iloc[0])) * 100,
        })
    per_seed = pd.DataFrame(delta_rows).sort_values(["condition", "seed"])

    eff_rows = []
    for cond, g in per_seed.groupby("condition"):
        mean, lo, hi, std = _t_ci(g["delta_pp"])
        eff_rows.append({"condition": cond, "n_seeds": len(g), "delta_mean": mean,
                         "delta_std": std, "ci_low": lo, "ci_high": hi,
                         "significant_0.05": bool(lo > 0 or hi < 0) if len(g) > 1 else False})
    effects = pd.DataFrame(eff_rows).sort_values("delta_mean", ascending=False)
    return acc, per_seed, effects


def _markdown(acc, effects):
    out = ["Exactitud de test según la representación del metadato "
           "(media ± DE entre semillas).", "",
           "| Condición | Acc. test | DE | IC95 | *n* |", "|---|---:|---:|---|---:|"]
    for _, r in acc.iterrows():
        ci = (f"[{r.ci_low:.2f} ; {r.ci_high:.2f}]"
              if np.isfinite(r.ci_low) else "-")
        out.append(f"| {r.condition} | {r.acc_mean:.2f} % | {r.acc_std:.2f} | {ci} | {int(r.n_seeds)} |")
    out += ["", "Efecto pareado del metadato (Δ = con - sin, por semilla).", "",
            "| Comparación | Δ accuracy | DE | IC95 | Resultado |", "|---|---:|---:|---|---|"]
    for _, r in effects.iterrows():
        ci = (f"[{r.ci_low:+.2f} ; {r.ci_high:+.2f}]" if np.isfinite(r.ci_low) else "-")
        verdict = "significativo" if r["significant_0.05"] else "no significativo"
        out.append(f"| {r.condition} - sin metadato | {r.delta_mean:+.2f} pp | "
                   f"{r.delta_std:.2f} | {ci} | {verdict} |")
    return "\n".join(out)


def _figures(acc, effects, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("Aviso: no está matplotlib; no se hacen las figuras.")
        return
    os.makedirs(out_dir, exist_ok=True)
    palette = ["#9aa0a6", "#1a73e8", "#e8710a", "#d93025", "#8430ce"]

    # accuracy bars
    a = acc.copy()
    fig, ax = plt.subplots(figsize=(1.7 * len(a) + 2.2, 4.3))
    x = np.arange(len(a))
    tops = []
    for i, (_, r) in enumerate(a.iterrows()):
        yerr = ([[r.acc_mean - r.ci_low], [r.ci_high - r.acc_mean]]
                if np.isfinite(r.ci_low) else None)
        ax.bar(x[i], r.acc_mean, color=palette[i % len(palette)], width=0.62,
               yerr=yerr, capsize=6, ecolor="#333")
        tops.append(r.ci_high if np.isfinite(r.ci_high) else r.acc_mean)
    base = a[a.condition == "Sin metadato"]["acc_mean"]
    if len(base):
        ax.axhline(float(base.iloc[0]), ls="--", lw=1, color="#9aa0a6", zorder=0)

    # el eje y se ajusta a los datos; desde 0 no se verían diferencias de menos de 1 pp
    lows = [r.ci_low if np.isfinite(r.ci_low) else r.acc_mean for _, r in a.iterrows()]
    lo, hi = min(lows), max(tops)
    pad = max(1.5, 0.25 * (hi - lo))
    ax.set_ylim(max(0.0, lo - pad), min(100.0, hi + pad * 1.6))
    for i, (_, r) in enumerate(a.iterrows()):
        ax.text(x[i], tops[i] + pad * 0.28, f"{r.acc_mean:.2f}", ha="center",
                fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(a["condition"], fontsize=8.5)
    ax.set_ylabel("Exactitud en test (%)")
    ax.set_title("Exactitud en test según la representación del metadato\n"
                 "(media ± IC95 entre semillas)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_size_accuracy_bars.png"), dpi=150)
    plt.close(fig)

    # paired-difference forest plot
    e = effects.copy()
    fig, ax = plt.subplots(figsize=(7.6, 1.0 * len(e) + 2.0))
    y = np.arange(len(e))[::-1]
    for i, (_, r) in enumerate(e.iterrows()):
        col = "#188038" if r["significant_0.05"] else "#5f6368"
        if np.isfinite(r.ci_low):
            ax.plot([r.ci_low, r.ci_high], [y[i], y[i]], color=col, lw=2)
        ax.plot(r.delta_mean, y[i], "o", color=col, ms=8)
        xtext = r.ci_high if np.isfinite(r.ci_high) else r.delta_mean
        ax.text(xtext + 0.4, y[i], f"{r.delta_mean:+.2f} pp", va="center",
                fontsize=8.5, color=col)
    ax.axvline(0, ls="--", lw=1, color="#d93025")
    ax.set_yticks(y); ax.set_yticklabels([f"{c} - sin metadato" for c in e["condition"]],
                                         fontsize=8.5)
    ax.set_xlabel("Diferencia de exactitud (pp), IC 95 % entre semillas")
    ax.set_title("Efecto pareado del metadato morfométrico", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_size_forest.png"), dpi=150)
    plt.close(fig)
    print(f"Figuras: {out_dir}/fig_size_accuracy_bars.png y fig_size_forest.png")


def main():
    ap = argparse.ArgumentParser(description="Tablas del control del tamaño con varias semillas.")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="Patrones de las carpetas con size_ablation_fixed_summary.csv")
    ap.add_argument("--label", action="append", default=[],
                    help="size_mode=Etiqueta (se puede repetir)")
    ap.add_argument("--out-dir", default=os.path.join("results", "clasificacion", "size_ablation", "tables"))
    args = ap.parse_args()

    labels = dict(l.split("=", 1) for l in args.label) if args.label else {}
    labels.setdefault("calibrated", "Tamaño físico (d_eq µm)")
    labels.setdefault("scalar", "Escalar de área")

    df = _load_summaries(args.runs)
    acc, per_seed, effects = analyze(df, labels)

    os.makedirs(args.out_dir, exist_ok=True)
    per_seed.to_csv(os.path.join(args.out_dir, "size_ablation_per_seed.csv"), index=False)
    acc.to_csv(os.path.join(args.out_dir, "size_ablation_by_condition.csv"), index=False)
    effects.to_csv(os.path.join(args.out_dir, "size_ablation_effects.csv"), index=False)

    print("\n=== Por semilla ===")
    print(per_seed.to_string(index=False,
                             float_format=lambda v: f"{v:.2f}"))
    md = _markdown(acc, effects)
    print("\n=== Tablas en Markdown ===\n")
    print(md)
    with open(os.path.join(args.out_dir, "size_ablation_tables.md"), "w",
              encoding="utf-8") as f:
        f.write(md + "\n")
    _figures(acc, effects, args.out_dir)
    print(f"\nListo, archivos en {args.out_dir}")


if __name__ == "__main__":
    main()
