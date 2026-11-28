#!/usr/bin/env python3
"""Revisión visual del vidrio de test de Mentha pulegium (296) frente a sus vidrios de entrenamiento.

Mentha pulegium es la peor clase del factorial (recall ~3 %). Este script sirve
para mirar si los recortes del vidrio 296 se parecen a la Mentha de los vidrios
de entrenamiento (158 y 208), a otra especie o a suciedad. No se reentrena nada:
las predicciones salen de los test_predictions.csv de las cinco corridas de
DenseNet-121 en gris sin tamaño.

Subcomandos
  prepare     (no necesita las imágenes) Sortea 100 de los 376 recortes de test
              del vidrio 296 (semilla 42) y escribe mentha_296_review.csv con: número
              en la planilla, ruta del recorte, diámetro en µm (de metadata.csv),
              clase predicha por voto mayoritario entre las 5 semillas (los empates
              se resuelven por la mayor probabilidad media), cantidad de votos,
              probabilidad media de esa clase, probabilidad media de Mentha y una
              columna revision vacía para completar con M (Mentha), O (otra especie)
              o R (suciedad, no es polen).

  sheets      (necesita los recortes) Arma dos planillas PNG de 10 x 10, con cada
              recorte en su resolución original y su número arriba a la izquierda:
                mentha_296_test.png          los 100 recortes del CSV, del 1 al 100
                mentha_158_208_train.png     50 recortes al azar de 158 (filas 1-5)
                                             y 50 de 208 (filas 6-10), semilla 42,
                                             separados por una línea
              --crops-dir es la carpeta con una subcarpeta por vidrio (296,
              296_002, ...), la misma de las rutas de las predicciones (full_data,
              es decir, la variante crops_raw).

  summarize   Con la columna revision completa: proporción de M, O y R, recall de
              Mentha sobre los M y sobre los 100, y la distribución de la clase
              predicha en cada grupo. Escribe mentha_296_review_summary.csv.

Uso:
  python -m clasificacion.analysis.mentha_296_review prepare
  python -m clasificacion.analysis.mentha_296_review sheets --crops-dir RUTA/full_data
  python -m clasificacion.analysis.mentha_296_review summarize
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "results" / "clasificacion" / "main_factorial"
OUT_DIR = BASE / "analysis" / "mentha_296"
CSV_NAME = "mentha_296_review.csv"
MENTHA = "Lamiaceae_Mentha pulegium"
TEST_GLASS = "296"
TRAIN_GLASSES = ["158", "208"]
SEED = 42
N_TEST, N_TRAIN_EACH = 100, 50
REVISION_CODES = {"M": "Mentha", "O": "otra especie", "R": "residuo/no polen"}


# prepare
def _load_votes(base: Path) -> pd.DataFrame:
    paths = sorted(glob.glob(str(base / "seed_*" / "densenet121_gray_nosize_*" / "test_predictions.csv")))
    if len(paths) != 5:
        sys.exit(f"Expected 5 DenseNet-121 gray nosize runs, found {len(paths)}")
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype={"glass_id": str})
        df = df[df.glass_id == TEST_GLASS]
        frames.append(df.assign(run=Path(p).parent.parent.name))
    allp = pd.concat(frames, ignore_index=True)
    n_per_run = allp.groupby("run").size()
    if n_per_run.nunique() != 1:
        sys.exit(f"Runs disagree on the number of glass-{TEST_GLASS} crops: {n_per_run.to_dict()}")
    prob_cols = [c for c in allp.columns if c.startswith("prob_")]

    rows = []
    for img, g in allp.groupby("image_path", sort=True):
        votes = g.pred_label.value_counts()
        mean_prob = g[prob_cols].mean()
        top = votes[votes == votes.max()].index
        # Empate (por ejemplo 2-2-1): gana la clase empatada con mayor probabilidad media.
        winner = max(top, key=lambda c: mean_prob[f"prob_{c}"])
        rows.append({
            "image_path": img,
            "true_label": g.true_label.iloc[0],
            "pred_vote": winner,
            "n_votes": int(votes[winner]),
            "n_seeds": len(g),
            "mean_prob_pred": float(mean_prob[f"prob_{winner}"]),
            "mean_prob_mentha": float(mean_prob[f"prob_{MENTHA}"]),
        })
    return pd.DataFrame(rows)


def cmd_prepare(args) -> None:
    votes = _load_votes(BASE)
    print(f"{len(votes)} recortes del vidrio {TEST_GLASS} en las predicciones de test")
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(votes), size=N_TEST, replace=False)
    sample = votes.iloc[pick].reset_index(drop=True)

    meta = pd.read_csv(REPO_ROOT / "clasificacion" / "data" / "metadata.csv")
    meta["fname"] = [f"{Path(o).stem}_grain_{int(g):03d}.png"
                     for o, g in zip(meta.original_file, meta.grain_id)]
    diam = meta.set_index("fname")["diameter_um"]
    sample["fname"] = sample.image_path.map(lambda s: Path(s).name)
    missing = ~sample.fname.isin(diam.index)
    if missing.any():
        print(f"Aviso: {missing.sum()} recortes sin fila en metadata; el diámetro queda vacío")
    sample["diameter_um"] = sample.fname.map(diam)

    sample.insert(0, "n", np.arange(1, N_TEST + 1))
    sample["revision"] = ""
    cols = ["n", "image_path", "diameter_um", "pred_vote", "n_votes", "n_seeds",
            "mean_prob_pred", "mean_prob_mentha", "revision"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / CSV_NAME
    if out.exists() and not args.force:
        old = pd.read_csv(out, dtype={"revision": str}).fillna({"revision": ""})
        if (old.revision.str.strip() != "").any():
            sys.exit(f"{out} already has revisions filled in; pass --force to overwrite.")
    sample[cols].to_csv(out, index=False)
    print(f"Escrito {out}")
    print(sample.pred_vote.value_counts().to_string())


# sheets
def _font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _resolve(crops_dir: Path, image_path: str) -> Path:
    """Pasa una ruta del servidor (<...>/full_data/<carpeta>/<archivo>) a crops_dir."""
    p = Path(image_path)
    return crops_dir / p.parent.name / p.name


def _glass_files(crops_dir: Path, glass: str) -> list[Path]:
    """Todos los recortes de un vidrio: carpetas <vidrio> y <vidrio>_NNN juntas."""
    pat = re.compile(rf"^{re.escape(glass)}(_\d+)?$")
    files = []
    for d in sorted(crops_dir.iterdir()):
        if d.is_dir() and pat.match(d.name):
            files += sorted(d.glob("*.png"))
    return files


def _contact_sheet(paths: list[Path], labels: list[str], out: Path,
                   split_after_row: int | None = None, header: str | None = None) -> None:
    from PIL import Image, ImageDraw
    imgs = [Image.open(p).convert("RGB") if p is not None else None for p in paths]
    cw = max(i.width for i in imgs if i is not None)
    ch = max(i.height for i in imgs if i is not None)
    gap, cols = 4, 10
    rows = int(np.ceil(len(imgs) / cols))
    head_h = 44 if header else 0
    sep = 12 if split_after_row else 0
    W = cols * cw + (cols + 1) * gap
    H = head_h + rows * ch + (rows + 1) * gap + sep
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(max(14, cw // 9))
    if header:
        draw.text((gap, 8), header, fill="black", font=_font(26))
    for k, (img, lab) in enumerate(zip(imgs, labels)):
        r, c = divmod(k, cols)
        if img is None:
            continue
        y0 = head_h + gap + r * (ch + gap) + (sep if split_after_row and r >= split_after_row else 0)
        x0 = gap + c * (cw + gap)
        # resolución original, centrado en la celda (en crops_raw todos son de 256 x 256)
        sheet.paste(img, (x0 + (cw - img.width) // 2, y0 + (ch - img.height) // 2))
        tb = draw.textbbox((0, 0), lab, font=font)
        draw.rectangle([x0, y0, x0 + tb[2] - tb[0] + 8, y0 + tb[3] - tb[1] + 8], fill="black")
        draw.text((x0 + 4 - tb[0], y0 + 4 - tb[1]), lab, fill="white", font=font)
    if split_after_row:
        y = head_h + gap + split_after_row * (ch + gap) + sep // 2 - 1
        draw.rectangle([0, y - 2, W, y + 2], fill=(200, 0, 0))
    sheet.save(out)
    print(f"Escrito {out} ({W} x {H} px, celda {cw} x {ch})")


def cmd_sheets(args) -> None:
    crops_dir = Path(args.crops_dir)
    csv = OUT_DIR / CSV_NAME
    if not csv.is_file():
        sys.exit(f"{csv} not found: run `prepare` first.")
    sample = pd.read_csv(csv)
    test_paths = [_resolve(crops_dir, p) for p in sample.image_path]
    missing = [p for p in test_paths if not p.is_file()]
    if missing:
        sys.exit(f"{len(missing)} crops not found under {crops_dir}, e.g. {missing[0]}")
    _contact_sheet(test_paths, [str(n) for n in sample.n], OUT_DIR / "mentha_296_test.png",
                   header=f"Mentha pulegium, vidrio {TEST_GLASS} (test): {N_TEST} recortes al azar (semilla {SEED})")

    train_paths, labels, rows_used = [], [], []
    for glass in TRAIN_GLASSES:
        files = _glass_files(crops_dir, glass)
        if not files:
            sys.exit(f"No crops for glass {glass} under {crops_dir}")
        rng = np.random.default_rng(SEED)
        k = min(N_TRAIN_EACH, len(files))
        if k < N_TRAIN_EACH:
            print(f"Aviso: el vidrio {glass} tiene sólo {len(files)} recortes; se usan todos")
        pick = sorted(rng.choice(len(files), size=k, replace=False))
        chosen = [files[i] for i in pick]
        train_paths += chosen
        rows_used.append({"glass": glass, "n_available": len(files), "n_used": k})
        labels += [str(len(labels) + 1 + i) for i in range(k)]
        # completar la fila para que el segundo vidrio empiece en una fila nueva
        while len(train_paths) % 10:
            train_paths.append(None); labels.append("")  # celda vacía
    pd.DataFrame({"n": labels, "path": [str(p) for p in train_paths]}).query("n != ''").to_csv(
        OUT_DIR / "mentha_158_208_train_files.csv", index=False)
    first_rows = int(np.ceil(rows_used[0]["n_used"] / 10))
    _contact_sheet(train_paths, labels, OUT_DIR / "mentha_158_208_train.png",
                   split_after_row=first_rows,
                   header=f"Mentha pulegium, entrenamiento: vidrio {TRAIN_GLASSES[0]} (arriba) "
                          f"y {TRAIN_GLASSES[1]} (abajo), semilla {SEED}")
    print(pd.DataFrame(rows_used).to_string(index=False))


# summarize
def cmd_summarize(args) -> None:
    csv = OUT_DIR / CSV_NAME
    df = pd.read_csv(csv, dtype={"revision": str}).fillna({"revision": ""})
    df["revision"] = df.revision.str.strip().str.upper()
    empty = df.revision == ""
    bad = ~df.revision.isin(list(REVISION_CODES) + [""])
    if bad.any():
        sys.exit(f"Invalid codes in `revision` (use M, O, R): rows {df.n[bad].tolist()}")
    if empty.any():
        print(f"Aviso: {empty.sum()} recortes sin revisar (filas {df.n[empty].tolist()}); "
              "quedan afuera de los números por grupo.")
    rev = df[~empty]
    n = len(rev)

    rows = []
    for code, name in REVISION_CODES.items():
        g = rev[rev.revision == code]
        rows.append({"metric": f"share_{code}", "group": name, "n": len(g),
                     "value_pct": 100 * len(g) / n if n else np.nan})
    gm = rev[rev.revision == "M"]
    rows.append({"metric": "mentha_recall_on_M", "group": "M", "n": len(gm),
                 "value_pct": 100 * (gm.pred_vote == MENTHA).mean() if len(gm) else np.nan})
    # "todos" es la muestra entera, revisada o no; no depende de la revisión
    rows.append({"metric": "mentha_recall_on_all", "group": "todos", "n": len(df),
                 "value_pct": 100 * (df.pred_vote == MENTHA).mean()})
    summary = pd.DataFrame(rows)

    dist = (rev.groupby("revision").pred_vote.value_counts().rename("n").reset_index())
    dist["pct_of_group"] = 100 * dist.n / dist.groupby("revision").n.transform("sum")
    tot = df.pred_vote.value_counts().rename("n").reset_index().assign(revision="todos")
    tot["pct_of_group"] = 100 * tot.n / len(df)
    dist = pd.concat([dist, tot], ignore_index=True)[["revision", "pred_vote", "n", "pct_of_group"]]

    summary.to_csv(OUT_DIR / "mentha_296_review_summary.csv", index=False)
    dist.to_csv(OUT_DIR / "mentha_296_review_pred_by_group.csv", index=False)
    print(summary.round(2).to_string(index=False))
    print()
    print(dist.round(2).to_string(index=False))
    print(f"\nEscritos {OUT_DIR / 'mentha_296_review_summary.csv'} y mentha_296_review_pred_by_group.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("sheets"); s.add_argument("--crops-dir", required=True)
    s.set_defaults(fn=cmd_sheets)
    m = sub.add_parser("summarize"); m.set_defaults(fn=cmd_summarize)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
