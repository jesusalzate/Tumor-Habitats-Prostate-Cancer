#!/usr/bin/env python3
"""Render post-registration T2W/ADC/HBV overlays on the exact common grid."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

from render_phase2_qc_overlays import robust_display, selected_slices


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "habitats"
    / "prostate_mri_habitats_v1"
    / "phase3_registration"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=PHASE3_DIR / "registration_metrics.csv")
    parser.add_argument("--output-dir", type=Path, default=PHASE3_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def resolve(relative: Any) -> Path | None:
    if pd.isna(relative) or not str(relative).strip():
        return None
    path = Path(str(relative))
    return path if path.is_absolute() else PROJECT_ROOT / path


def draw_contours(axis: Any, lesion: np.ndarray, gland: np.ndarray | None) -> None:
    if gland is not None and gland.any():
        axis.contour(gland.astype(float), levels=[0.5], colors=["lime"], linewidths=0.8)
    if lesion.any():
        axis.contour(lesion.astype(float), levels=[0.5], colors=["red"], linewidths=1.2)


def render_case(row: dict[str, Any], overlay_dir_text: str, overwrite: bool) -> dict[str, Any]:
    overlay_dir = Path(overlay_dir_text)
    output = overlay_dir / f"{row['case_id']}.png"
    base = {
        "case_id": row["case_id"],
        "protocol_role": row["protocol_role"],
        "split_role": row["split_role"],
        "annotation_variant": row["annotation_variant"],
        "overlay_path": str(output.relative_to(PROJECT_ROOT)),
        "render_ok": False,
        "error": "",
    }
    if output.is_file() and not overwrite:
        return {**base, "render_ok": True}
    try:
        images = {
            modality: sitk.GetArrayFromImage(
                sitk.ReadImage(str(resolve(row[f"output_{modality}_path"])))
            )
            for modality in ["t2w", "adc", "hbv"]
        }
        lesion = sitk.GetArrayFromImage(
            sitk.ReadImage(str(resolve(row["output_lesion_path"])))
        ) > 0
        gland_path = resolve(row.get("output_gland_path"))
        gland = (
            sitk.GetArrayFromImage(sitk.ReadImage(str(gland_path))) > 0
            if gland_path is not None and gland_path.is_file()
            else None
        )
        slices = selected_slices(lesion, maximum=3)
        figure, axes = plt.subplots(len(slices), 4, figsize=(13, 3.4 * len(slices)), squeeze=False)
        for row_index, z_index in enumerate(slices):
            displays = {
                name: robust_display(array[z_index], lesion[z_index])
                for name, array in images.items()
            }
            panels = [
                (displays["t2w"], "T2W común", "gray"),
                (displays["adc"], "ADC registrado", "gray"),
                (displays["hbv"], "HBV registrado", "gray"),
                (
                    np.stack(
                        [displays["t2w"], displays["adc"], displays["hbv"]], axis=-1
                    ),
                    "Fusión RGB T2W/ADC/HBV",
                    None,
                ),
            ]
            for axis, (panel, title, cmap) in zip(axes[row_index], panels):
                axis.imshow(panel, cmap=cmap, origin="lower")
                draw_contours(
                    axis,
                    lesion[z_index],
                    gland[z_index] if gland is not None else None,
                )
                axis.set_title(f"{title} · z={z_index}")
                axis.axis("off")
        figure.suptitle(
            f"{row['case_id']} · cobertura={float(row['lesion_inside_multimodal_fov_fraction']):.3f} · "
            f"ΔMI ADC={float(row['adc_metric_improvement']):.3f} · "
            f"ΔMI HBV={float(row['hbv_metric_improvement']):.3f}",
            fontsize=11,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp.png")
        figure.savefig(temporary, dpi=130, bbox_inches="tight")
        plt.close(figure)
        os.replace(temporary, output)
        return {**base, "render_ok": True, "slices_z": ";".join(map(str, slices))}
    except Exception as exc:
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.metrics).sort_values("case_id")
    metrics = metrics.loc[metrics["success"].astype(bool)]
    if args.limit is not None:
        metrics = metrics.head(max(0, int(args.limit)))
    records = metrics.to_dict(orient="records")
    results: list[dict[str, Any]] = []
    overlay_dir = args.output_dir / "overlays_post_registration"
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [
            executor.submit(render_case, row, str(overlay_dir), bool(args.overwrite))
            for row in records
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Phase-3 overlays"):
            results.append(future.result())
    frame = pd.DataFrame.from_records(results).sort_values("case_id").reset_index(drop=True)
    temporary = args.output_dir / "postregistration_visual_review_queue.csv.tmp"
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, args.output_dir / "postregistration_visual_review_queue.csv")
    print(
        {
            "requested": len(frame),
            "rendered": int(frame["render_ok"].astype(bool).sum()),
            "errors": int((~frame["render_ok"].astype(bool)).sum()),
        }
    )


if __name__ == "__main__":
    main()
