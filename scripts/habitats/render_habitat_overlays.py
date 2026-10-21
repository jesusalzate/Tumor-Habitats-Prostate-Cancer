#!/usr/bin/env python3
"""Render habitat maps over T2W/ADC/HBV for visual inspection and figures.

Each lesion becomes one row: T2W, ADC and HBV with the lesion contour, then
Panel A and Panel B habitat labels over T2W, then the Panel A assignment
uncertainty. Images come from the phase 3 common grid (not z-scored).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

try:
    from .build_phase5_feature_panels import resolve_project_path
except ImportError:
    from build_phase5_feature_panels import resolve_project_path


HABITAT_COLORS = ["#D85A30", "#7F77DD", "#1D9E75"]
# Labels are ordered by ascending ADC centroid in both panels (phase 6 canonical order);
# the extra profile text describes the panel A centroids.
PANEL_A_NAMES = [
    "H1 ADC más bajo (A: HBV alto)",
    "H2 ADC intermedio (A: HBV bajo)",
    "H3 ADC más alto (A: T2W alto)",
]
DEFAULT_MAPS = "artifacts/habitats/prostate_mri_habitats_v1_3/phase7_habitat_maps/habitat_maps.h5"
DEFAULT_CASES = "artifacts/habitats/prostate_mri_habitats_v1/phase3_registration/cases"


def read(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def window(image: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    values = image[mask] if mask.any() else image.ravel()
    return float(np.percentile(values, 1)), float(np.percentile(values, 99))


def lesion_volume(index: np.ndarray, shape, labels: np.ndarray | None = None) -> np.ndarray:
    volume = np.zeros(shape, dtype=np.uint8)
    values = labels if labels is not None else 1
    volume[index[:, 0], index[:, 1], index[:, 2]] = values
    return volume


def render_lesion(axes, case_id: str, lesion_id: str, maps: h5py.File,
                  cases_dir: Path, title: str, margin_voxels: int = 22) -> None:
    lesion = maps["cases"][case_id]["lesions"][lesion_id]
    index = np.asarray(lesion["index_zyx"], dtype=np.int64)
    folder = cases_dir / case_id
    images = {m: read(folder / f"{m}_common.nii.gz").astype(np.float32) for m in ("t2w", "adc", "hbv")}
    gland = read(folder / "whole_gland_mask_common.nii.gz") > 0
    shape = images["t2w"].shape
    mask = lesion_volume(index, shape) > 0
    z = int(np.bincount(index[:, 0]).argmax())
    rows, cols = np.nonzero(mask[z])
    r0 = max(int(rows.min()) - margin_voxels, 0)
    r1 = min(int(rows.max()) + margin_voxels + 1, shape[1])
    c0 = max(int(cols.min()) - margin_voxels, 0)
    c1 = min(int(cols.max()) + margin_voxels + 1, shape[2])
    crop = (z, slice(r0, r1), slice(c0, c1))

    habitat = {}
    for panel in ("panel_a", "panel_b"):
        if panel in lesion["panels"]:
            labels = np.asarray(lesion["panels"][panel]["raw_labels"], dtype=np.uint8)
            habitat[panel] = lesion_volume(index, shape, labels)[crop]
    uncertainty = np.full(shape, np.nan, dtype=np.float32)
    uncertainty[index[:, 0], index[:, 1], index[:, 2]] = lesion["panels"]["panel_a"]["uncertainty"][:]

    cmap = ListedColormap(HABITAT_COLORS)
    for ax, modality in zip(axes[:3], ("t2w", "adc", "hbv")):
        low, high = window(images[modality][z], gland[z])
        ax.imshow(images[modality][crop], cmap="gray", vmin=low, vmax=high)
        ax.contour(mask[crop], levels=[0.5], colors="#EF9F27", linewidths=1.0)
        ax.set_title(modality.upper(), fontsize=9)
    t2_low, t2_high = window(images["t2w"][z], gland[z])
    for ax, panel, label in ((axes[3], "panel_a", "Hábitats panel A"),
                             (axes[4], "panel_b", "Hábitats panel B")):
        ax.imshow(images["t2w"][crop], cmap="gray", vmin=t2_low, vmax=t2_high)
        if panel in habitat:
            overlay = np.ma.masked_equal(habitat[panel], 0)
            ax.imshow(overlay, cmap=cmap, vmin=1, vmax=3, alpha=0.75, interpolation="nearest")
            ax.set_title(label, fontsize=9)
        else:
            ax.set_title(f"{label}: no elegible", fontsize=9)
        ax.contour(mask[crop], levels=[0.5], colors="white", linewidths=0.6)
    ax = axes[5]
    ax.imshow(images["t2w"][crop], cmap="gray", vmin=t2_low, vmax=t2_high)
    shown = ax.imshow(np.ma.masked_invalid(uncertainty[crop]), cmap="magma", vmin=0, vmax=1,
                      interpolation="nearest")
    ax.set_title("Incertidumbre A", fontsize=9)
    plt.colorbar(shown, ax=ax, fraction=0.046, pad=0.02)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel(title, fontsize=8, rotation=0, ha="right", va="center", labelpad=8)


def legend_handles() -> list[Patch]:
    return [Patch(color=c, label=n) for c, n in zip(HABITAT_COLORS, PANEL_A_NAMES)] + [
        Patch(facecolor="none", edgecolor="#EF9F27", label="Contorno de la lesión")]


def representative_cases(table: pd.DataFrame, per_group: int) -> pd.DataFrame:
    """Cases closest to the median H1 fraction of each ISUP group (lesions >= 0.5 ml)."""
    table = table[table["ha_lesion_volume_ml"] >= 0.5].copy()
    table["isup_group"] = np.where(table["case_ISUP"] >= 4, "ISUP 4–5",
                                   np.where(table["case_ISUP"] == 3, "ISUP 3", "ISUP 2"))
    chosen = []
    for group in ("ISUP 2", "ISUP 3", "ISUP 4–5"):
        part = table[table["isup_group"] == group].copy()
        part["distance"] = (part["ha_h1_fraction"] - part["ha_h1_fraction"].median()).abs()
        chosen.append(part.sort_values(["distance", "case_id"]).head(per_group))
    return pd.concat(chosen)


def render_figure(rows: pd.DataFrame, maps: h5py.File, cases_dir: Path, figure=None):
    fig, axes = plt.subplots(len(rows), 6, figsize=(15, 2.6 * len(rows) + 0.6), squeeze=False)
    for axes_row, row in zip(axes, rows.itertuples()):
        title = f"{row.case_id.replace('picai__', '')}\n{row.label}"
        render_lesion(axes_row, row.case_id, row.lesion_id, maps, cases_dir, title)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", default=DEFAULT_MAPS)
    parser.add_argument("--cases-dir", default=DEFAULT_CASES)
    parser.add_argument("--case-table", required=True,
                        help="CSV with case_id, lesion_id, case_ISUP, ha_h1_fraction, ha_lesion_volume_ml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--gallery", action="store_true", help="Also write a PDF with every case")
    parser.add_argument("--case-id", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.case_table)
    cases_dir = resolve_project_path(args.cases_dir)
    with h5py.File(resolve_project_path(args.maps), "r") as maps:
        if args.case_id:
            rows = table[table["case_id"].isin(args.case_id)].copy()
        else:
            rows = representative_cases(table, args.per_group)
        rows["label"] = [f"ISUP {int(i)} · H1 {h:.0%}" for i, h in zip(rows["case_ISUP"], rows["ha_h1_fraction"])]
        fig = render_figure(rows, maps, cases_dir)
        name = "habitat_overlays_selected" if args.case_id else "habitat_overlays_representative"
        fig.savefig(args.output_dir / f"{name}.png", dpi=200)
        plt.close(fig)
        print(f"Wrote {args.output_dir / (name + '.png')} with {len(rows)} lesions")

        if args.gallery:
            ordered = table.sort_values(["case_ISUP", "case_id"]).copy()
            ordered["label"] = [f"ISUP {int(i)} · H1 {h:.0%}" for i, h in
                                zip(ordered["case_ISUP"], ordered["ha_h1_fraction"])]
            with PdfPages(args.output_dir / "habitat_overlays_gallery.pdf") as pdf:
                for start in range(0, len(ordered), 5):
                    fig = render_figure(ordered.iloc[start:start + 5], maps, cases_dir)
                    pdf.savefig(fig)
                    plt.close(fig)
            print(f"Wrote gallery with {len(ordered)} lesions")


if __name__ == "__main__":
    main()
