"""
Diagnóstico de la segmentación sobre una sola fotografía.

Corre el pipeline paso a paso, guarda las imágenes intermedias (corregida,
binaria y contornos aprobados/rechazados) y un informe con el motivo de cada
rechazo. Sirve para ajustar los umbrales cuando se detectan pocos granos o se
cuela suciedad.

Uso:
  python -m segmentacion.diagnose_image ruta/a/imagen.tiff
  python -m segmentacion.diagnose_image data/zips/full_dataset/d326_007.tiff --output-dir results/diagnosis
  python -m segmentacion.diagnose_image data/zips/full_dataset/d326_004.tiff --extract-all  # guarda todos los contornos
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


# Hay que fijar los umbrales en config antes de usar segmentation, que los lee de ahí
def _setup_config(args):
    import segmentacion.config as config
    config.MIN_CONTOUR_AREA = getattr(args, "min_area", config.MIN_CONTOUR_AREA)
    config.MAX_CONTOUR_AREA = getattr(args, "max_area", config.MAX_CONTOUR_AREA)
    config.MIN_CIRCULARITY = getattr(args, "min_circularity", config.MIN_CIRCULARITY)
    config.MIN_SOLIDITY = getattr(args, "min_solidity", config.MIN_SOLIDITY)
    config.MIN_EXTENT = getattr(args, "min_extent", config.MIN_EXTENT)


def _compute_solidity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area < 1e-6:
        return 0.0
    return float(area / hull_area)


def _compute_circularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    return 4 * np.pi * area / (perimeter ** 2)


def _reason_to_short(reason: str) -> str:
    """Etiqueta corta del motivo de rechazo, para el nombre de archivo."""
    if not reason:
        return "ok"
    if "area" in reason.lower() and ("< MIN" in reason or "> MAX" in reason):
        return "area"
    if "circularity" in reason.lower():
        return "circ"
    if "solidity" in reason.lower():
        return "sol"
    if "extent" in reason.lower():
        return "ext"
    return "rej"


def diagnose(
    image_path: Path,
    output_dir: Path,
    relax: bool = False,
    extract_all: bool = False,
    extract_min_area: int = 500,
) -> None:
    """Diagnostica una imagen y guarda los pasos intermedios en output_dir/{foto}."""
    from segmentacion.segmentation import (
        load_image,
        normalize_illumination,
        preprocess_for_detection,
        extract_grain_image,
        mask_background,
        resize_to_output_size,
    )
    from segmentacion import config

    stem = image_path.stem
    out = output_dir / stem
    out.mkdir(parents=True, exist_ok=True)

    print(f"Diagnosticando {image_path.name} -> {out}")

    original = load_image(image_path)
    corrected = normalize_illumination(original)
    binary = preprocess_for_detection(corrected)

    cv2.imwrite(str(out / "01_corrected.png"), corrected)
    cv2.imwrite(str(out / "02_binary.png"), binary)

    # Todos los contornos, antes de filtrar
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Mismos filtros y en el mismo orden que find_pollen_contours, anotando
    # el primero que falla
    results = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = w * h

        circularity = _compute_circularity(contour)
        solidity = _compute_solidity(contour)
        extent = area / bbox_area if bbox_area > 0 else 0

        passed = True
        reason = ""

        if area < config.MIN_CONTOUR_AREA:
            passed = False
            reason = f"area {area:.0f} < MIN {config.MIN_CONTOUR_AREA}"
        elif area > config.MAX_CONTOUR_AREA:
            passed = False
            reason = f"area {area:.0f} > MAX {config.MAX_CONTOUR_AREA}"
        elif circularity < config.MIN_CIRCULARITY:
            passed = False
            reason = f"circularity {circularity:.3f} < {config.MIN_CIRCULARITY}"
        elif solidity < config.MIN_SOLIDITY:
            passed = False
            reason = f"solidity {solidity:.3f} < {config.MIN_SOLIDITY}"
        elif extent < config.MIN_EXTENT:
            passed = False
            reason = f"extent {extent:.3f} < {config.MIN_EXTENT}"

        results.append({
            "idx": i + 1,
            "area": area,
            "circularity": circularity,
            "solidity": solidity,
            "extent": extent,
            "passed": passed,
            "reason": reason,
            "contour": contour,
        })

    # Verde: aprobado; rojo: rechazado
    overlay = corrected.copy()
    for r in results:
        color = (0, 255, 0) if r["passed"] else (0, 0, 255)
        cv2.drawContours(overlay, [r["contour"]], -1, color, 2)
    cv2.imwrite(str(out / "03_contours_overlay.png"), overlay)

    white_frac = np.sum(binary == 255) / binary.size
    report_lines = [
        f"Imagen: {image_path.name}",
        f"Fracción blanca de la binaria: {white_frac:.2%}",
        f"Contornos antes de filtrar: {len(contours)}",
        f"Contornos aprobados: {sum(1 for r in results if r['passed'])}",
        f"Contornos rechazados: {sum(1 for r in results if not r['passed'])}",
        "",
        "Rechazos por motivo:",
    ]
    reasons = {}
    for r in results:
        if not r["passed"] and r["reason"]:
            key = r["reason"].split(" < ")[0] if " < " in r["reason"] else r["reason"]
            reasons[key] = reasons.get(key, 0) + 1
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        report_lines.append(f"  {k}: {v}")

    report_lines.extend(["", "Detalle de los rechazados:"])
    for r in results:
        if not r["passed"]:
            report_lines.append(
                f"  #{r['idx']} area={r['area']:.0f} circ={r['circularity']:.3f} "
                f"sol={r['solidity']:.3f} ext={r['extent']:.3f} -> {r['reason']}"
            )

    report_lines.extend(["", "Detalle de los aprobados:"])
    for r in results:
        if r["passed"]:
            report_lines.append(
                f"  #{r['idx']} area={r['area']:.0f} circ={r['circularity']:.3f} "
                f"sol={r['solidity']:.3f} ext={r['extent']:.3f}"
            )

    report_text = "\n".join(report_lines)
    report_path = out / "report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"\nInforme guardado en {report_path}")

    if extract_all:
        _extract_all_contours(
            results=results,
            corrected=corrected,
            out=out,
            extract_min_area=extract_min_area,
        )


def _extract_all_contours(
    results: list,
    corrected: np.ndarray,
    out: Path,
    extract_min_area: int,
) -> None:
    """Guarda como PNG cada contorno con área >= extract_min_area, aprobado o
    no, y un CSV con sus medidas."""
    from segmentacion.segmentation import extract_grain_image, mask_background, resize_to_output_size

    subset = [r for r in results if r["area"] >= extract_min_area]
    if not subset:
        print(f"Ningún contorno tiene área >= {extract_min_area}; no se extrae nada.")
        return

    extract_dir = out / "extracted_all"
    extract_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for grain_id, r in enumerate(subset, start=1):
        status = "PASS" if r["passed"] else "REJ"
        tag = "PASS" if r["passed"] else f"REJ_{_reason_to_short(r['reason'])}"
        filename = f"grain_{grain_id:03d}_{tag}.png"

        crop, bbox, x1, y1 = extract_grain_image(corrected, r["contour"])
        masked = mask_background(crop, r["contour"], x1, y1)
        final = resize_to_output_size(masked)
        out_path = extract_dir / filename
        cv2.imwrite(str(out_path), final)

        rows.append({
            "grain_id": grain_id,
            "area": round(r["area"], 2),
            "circularity": round(r["circularity"], 4),
            "solidity": round(r["solidity"], 4),
            "extent": round(r["extent"], 4),
            "status": status,
            "reason": r["reason"] if not r["passed"] else "",
            "filename": filename,
        })

    csv_path = out / "extracted_all.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["grain_id", "area", "circularity", "solidity", "extent", "status", "reason", "filename"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(subset)} contornos extraídos -> {extract_dir}")
    print(f"CSV: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Diagnóstico de la segmentación sobre una fotografía"
    )
    parser.add_argument("image", type=Path, help="Ruta a la imagen TIFF")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/diagnosis"),
                        help="Carpeta donde se guardan los resultados")
    parser.add_argument("--min-area", type=int, default=1000)
    parser.add_argument("--max-area", type=int, default=100000)
    parser.add_argument("--min-circularity", type=float, default=0.4)
    parser.add_argument("--min-solidity", type=float, default=0.85)
    parser.add_argument("--min-extent", type=float, default=0.5)
    parser.add_argument("--relax", action="store_true",
                        help="Usa los umbrales relajados")
    parser.add_argument("--extract-all", action="store_true",
                        help="Guarda como PNG todos los contornos por encima de un área baja")
    parser.add_argument("--extract-min-area", type=int, default=500,
                        help="Área mínima para --extract-all (por defecto 500)")
    args = parser.parse_args()

    if args.relax:
        args.min_circularity = 0.3
        args.min_solidity = 0.75
        args.min_extent = 0.4
        print("Umbrales relajados: circularidad=0.3, solidez=0.75, extent=0.4")

    _setup_config(args)

    if not args.image.exists():
        print(f"Error: no existe la imagen {args.image}", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnose(
        args.image,
        args.output_dir,
        relax=args.relax,
        extract_all=args.extract_all,
        extract_min_area=args.extract_min_area,
    )


if __name__ == "__main__":
    main()
