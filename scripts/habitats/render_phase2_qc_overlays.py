#!/usr/bin/env python3
"""Render outcome-blinded, pre-registration QC montages for every selected case."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.environ.get("PICAI_DATA_ROOT", "/projects/ceib/data_picai"))
DEFAULT_PHASE1_DIR = (
    PROJECT_ROOT / "artifacts" / "habitats" / "prostate_mri_habitats_v1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-manifest", type=Path, default=DEFAULT_PHASE1_DIR / "case_manifest.csv")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PHASE1_DIR / "phase2_qc")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, help="Deterministic smoke-test limit")
    return parser.parse_args()


def robust_display(array: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    valid = np.isfinite(values)
    if roi is not None and roi.shape == values.shape and (valid & roi).any():
        sample = values[valid & roi]
    elif (valid & (values != 0)).any():
        sample = values[valid & (values != 0)]
    else:
        sample = values[valid]
    output = np.zeros_like(values, dtype=np.float32)
    if not len(sample):
        return output
    low, high = np.percentile(sample, [1, 99])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return output
    output[valid] = np.clip((values[valid] - low) / (high - low), 0, 1)
    return output


def resample_to_reference(image: sitk.Image, reference: sitk.Image, label: bool) -> sitk.Image:
    return sitk.Resample(
        image,
        reference,
        sitk.Transform(),
        sitk.sitkNearestNeighbor if label else sitk.sitkLinear,
        0,
        sitk.sitkUInt8 if label else sitk.sitkFloat32,
    )


def selected_slices(lesion: np.ndarray, maximum: int = 3) -> list[int]:
    areas = np.asarray(lesion, dtype=bool).sum(axis=(1, 2))
    positive = np.flatnonzero(areas > 0)
    if not len(positive):
        return [int(lesion.shape[0] // 2)]
    ranked = sorted(positive.tolist(), key=lambda index: (-int(areas[index]), index))[:maximum]
    return sorted(ranked)


def render_case(case: dict[str, Any], data_root: str, overlay_dir: str, overwrite: bool) -> dict[str, Any]:
    output_path = Path(overlay_dir) / f"{case['case_id']}.png"
    base = {
        "cohort_id": case["cohort_id"],
        "case_id": case["case_id"],
        "protocol_role": case["protocol_role"],
        "split_role": case["split_role"],
        "annotation_variant": case["annotation_variant"],
        "overlay_path": str(output_path.relative_to(PROJECT_ROOT)),
        "render_ok": False,
        "slices_z": "",
        "review_status": "unreviewed",
        "reviewer": "",
        "review_notes": "",
        "error": "",
    }
    if output_path.exists() and not overwrite:
        base["render_ok"] = True
        base["error"] = "existing_not_overwritten"
        return base
    try:
        root = Path(data_root)
        t2w = sitk.ReadImage(str(root / str(case["t2w_path"])))
        adc = sitk.ReadImage(str(root / str(case["adc_path"])))
        hbv = sitk.ReadImage(str(root / str(case["hbv_path"])))
        lesion = sitk.ReadImage(str(root / str(case["lesion_mask_path"])))
        lesion_t2w = resample_to_reference(lesion, t2w, label=True)
        gland_t2w = None
        if pd.notna(case.get("whole_gland_path")) and str(case.get("whole_gland_path")).strip():
            gland = sitk.ReadImage(str(root / str(case["whole_gland_path"])))
            gland_t2w = resample_to_reference(gland, t2w, label=True)

        images = {
            "T2W (native reference)": t2w,
            "ADC (physical resample, pre-registration)": resample_to_reference(
                adc, t2w, label=False
            ),
            "HBV (physical resample, pre-registration)": resample_to_reference(
                hbv, t2w, label=False
            ),
        }
        lesion_array = sitk.GetArrayFromImage(lesion_t2w) > 0
        gland_array = (
            sitk.GetArrayFromImage(gland_t2w) > 0 if gland_t2w is not None else None
        )
        slices = selected_slices(lesion_array)
        displayed = {
            name: robust_display(sitk.GetArrayFromImage(image), gland_array)
            for name, image in images.items()
        }

        figure, axes = plt.subplots(
            len(slices),
            3,
            figsize=(12, 4 * len(slices)),
            squeeze=False,
            constrained_layout=True,
        )
        for row_index, z_index in enumerate(slices):
            for column_index, (name, array) in enumerate(displayed.items()):
                axis = axes[row_index, column_index]
                axis.imshow(array[z_index], cmap="gray", vmin=0, vmax=1, origin="lower")
                if gland_array is not None and gland_array[z_index].any():
                    axis.contour(
                        gland_array[z_index].astype(float),
                        levels=[0.5],
                        colors=["#00ff66"],
                        linewidths=0.8,
                        origin="lower",
                    )
                if lesion_array[z_index].any():
                    axis.contour(
                        lesion_array[z_index].astype(float),
                        levels=[0.5],
                        colors=["#ff304f"],
                        linewidths=1.2,
                        origin="lower",
                    )
                axis.set_title(f"{name}\nz={z_index}", fontsize=9)
                axis.axis("off")
        figure.suptitle(
            f"{case['case_id']} | {case['annotation_variant']} | QC ciego pre-registro",
            fontsize=11,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=120, facecolor="white")
        plt.close(figure)
        base["render_ok"] = True
        base["slices_z"] = ";".join(str(value) for value in slices)
        return base
    except Exception as exc:
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base


def main() -> None:
    args = parse_args()
    cases = pd.read_csv(args.case_manifest)
    selected = cases.loc[
        cases["metadata_eligible"].astype(bool)
        & cases["protocol_role"].isin(["primary", "external_technical"])
    ].sort_values("case_id")
    if args.limit is not None:
        selected = selected.head(max(0, int(args.limit)))
    records = selected.to_dict(orient="records")
    overlay_dir = args.output_dir / "overlays_pre_registration"
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [
            executor.submit(
                render_case,
                record,
                str(args.data_root),
                str(overlay_dir),
                bool(args.overwrite),
            )
            for record in records
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="QC overlays"):
            results.append(future.result())
    frame = pd.DataFrame.from_records(results).sort_values("case_id").reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dir / "visual_review_queue.csv.tmp"
    frame.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, args.output_dir / "visual_review_queue.csv")
    print(
        {
            "requested": len(frame),
            "rendered": int(frame["render_ok"].astype(bool).sum()),
            "errors": int((~frame["render_ok"].astype(bool)).sum()),
            "review_status": "unreviewed",
        }
    )


if __name__ == "__main__":
    main()
