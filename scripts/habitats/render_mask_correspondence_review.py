#!/usr/bin/env python3
"""PDF to review lesion masks over T2W, ADC and HBV on the common (post-resampling) grid.

Selects development cases with good and poor mask-to-DWI correspondence from
lesion_dwi_offsets.csv. One page per case: up to three slices through the
lesion, lesion contour in orange; for cases with a consistent ADC/HBV offset
the shifted contour is drawn dashed in cyan. ISUP is never shown or used.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.backends.backend_pdf import PdfPages
from scipy import ndimage

try:
    from .build_phase5_feature_panels import resolve_project_path
except ImportError:
    from build_phase5_feature_panels import resolve_project_path


BASE = "artifacts/habitats/prostate_mri_habitats_v1"
CATEGORIES = {
    "buena": "Buena correspondencia",
    "baja": "Baja correspondencia (contraste DWI bajo)",
    "desplazada": "Desplazamiento consistente ADC=HBV",
}


def read(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def select_cases(per_group: int) -> pd.DataFrame:
    offsets = pd.read_csv(resolve_project_path(f"{BASE}/lesion_dwi_offset/lesion_dwi_offsets.csv"))
    manifest = pd.read_csv(resolve_project_path(f"{BASE}/case_manifest.csv"))
    excluded = set(pd.read_csv(resolve_project_path(f"{BASE}/registration_review_exclusions.csv"))["case_id"])
    table = offsets.merge(manifest[["case_id", "split_role", "annotation_variant"]], on="case_id")
    table = table[(table["split_role"] == "development") & ~table["case_id"].isin(excluded)
                  & (table["lesion_voxels"] >= 100)].copy()
    table["consistent_shift"] = (
        (table["adc_offset_mm"] >= 3) & (table["hbv_offset_mm"] >= 3)
        & (table["adc_hbv_offset_disagreement_mm"] <= 3)
        & (table["adc_contrast_gain"] >= 0.25) & (table["hbv_contrast_gain"] >= 0.25)
    )

    def balanced(part: pd.DataFrame, ascending: bool) -> pd.DataFrame:
        part = part.sort_values("joint_contrast_at_zero", ascending=ascending)
        half = per_group // 2
        picks = [part[part["annotation_variant"] == v].head(half)
                 for v in ("legacy_resampled", "pooch25")]
        chosen = pd.concat(picks)
        rest = part[~part["case_id"].isin(chosen["case_id"])].head(per_group - len(chosen))
        return pd.concat([chosen, rest])

    good = balanced(table[~table["consistent_shift"]], ascending=False).assign(category="buena")
    poor = balanced(table[~table["consistent_shift"] & (table["joint_contrast_at_zero"] < 1.5)],
                    ascending=True).assign(category="baja")
    shifted = (table[table["consistent_shift"]]
               .sort_values("joint_contrast_gain", ascending=False)
               .head(per_group).assign(category="desplazada"))
    return pd.concat([good, poor, shifted], ignore_index=True)


def page(pdf: PdfPages, row: pd.Series, cases_dir: Path, margin: int = 25) -> None:
    folder = cases_dir / row.case_id
    images = {m: read(folder / f"{m}_common.nii.gz") for m in ("t2w", "adc", "hbv")}
    mask = read(folder / "lesion_mask_common.nii.gz") > 0
    gland = read(folder / "whole_gland_mask_common.nii.gz") > 0
    shifted = None
    if row.category == "desplazada":
        shift = (row.joint_dz_slices, row.joint_dy_vox, row.joint_dx_vox)
        shifted = ndimage.shift(mask.astype(np.uint8), shift, order=0) > 0

    per_slice = mask.sum(axis=(1, 2))
    center = int(per_slice.argmax())
    slices = [z for z in (center - 1, center, center + 1) if 0 <= z < len(per_slice) and per_slice[z] > 0]
    zz, yy, xx = np.nonzero(mask)
    r0, r1 = max(int(yy.min()) - margin, 0), min(int(yy.max()) + margin + 1, mask.shape[1])
    c0, c1 = max(int(xx.min()) - margin, 0), min(int(xx.max()) + margin + 1, mask.shape[2])

    fig, axes = plt.subplots(len(slices), 3, figsize=(11, 3.4 * len(slices) + 1.4), squeeze=False,
                             layout="constrained")
    for axes_row, z in zip(axes, slices):
        for ax, modality in zip(axes_row, ("t2w", "adc", "hbv")):
            reference = images[modality][z][gland[z]] if gland[z].any() else images[modality][z].ravel()
            low, high = np.percentile(reference, [1, 99])
            ax.imshow(images[modality][z, r0:r1, c0:c1], cmap="gray", vmin=low, vmax=high)
            ax.contour(mask[z, r0:r1, c0:c1], levels=[0.5], colors="#EF9F27", linewidths=1.2)
            if shifted is not None and shifted[z].any():
                ax.contour(shifted[z, r0:r1, c0:c1], levels=[0.5], colors="#5DCAA5",
                           linewidths=1.0, linestyles="--")
            ax.set_title(f"{modality.upper()} · corte {z}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    header = (f"{row.review_id}  ·  {row.case_id}  ·  {row.annotation_variant}\n"
              f"Grupo: {CATEGORIES[row.category]}  ·  contraste DWI de la máscara = "
              f"{row.joint_contrast_at_zero:.2f}  ·  {int(row.lesion_voxels)} vóxeles")
    if shifted is not None:
        header += (f"\nDesplazamiento estimado: {row.joint_offset_mm:.1f} mm "
                   f"(dz={row.joint_dz_slices}, dy={row.joint_dy_vox}, dx={row.joint_dx_vox}); "
                   "naranja = máscara, cian discontinuo = máscara desplazada")
    fig.suptitle(header, fontsize=10, x=0.02, ha="left")
    pdf.savefig(fig)
    plt.close(fig)


def cover(pdf: PdfPages, cases: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    counts = cases["category"].value_counts()
    text = [
        "Revisión de máscaras de lesión sobre T2W, ADC y HBV",
        "",
        "Imágenes de la rejilla común 1×1×3 mm (fase 3, después del remuestreo) que usan los análisis.",
        "Solo casos PI-CAI de desarrollo que pasaron la revisión visual de corregistro; sin ISUP.",
        "Contorno naranja: máscara de lesión. Ventana de intensidad: percentiles 1–99 de la glándula.",
        "Contraste DWI de la máscara: (ADC del anillo − ADC dentro) + (HBV dentro − HBV del anillo),",
        "en unidades de dispersión robusta de la glándula; < 1,5 se considera baja correspondencia.",
        "",
    ] + [f"{CATEGORIES[k]}: {counts.get(k, 0)} casos" for k in CATEGORIES] + [
        "",
        "Plantilla para anotar: mask_correspondence_review_template.csv (misma carpeta).",
    ]
    fig.text(0.06, 0.92, "\n".join(text), va="top", fontsize=12, linespacing=1.6)
    pdf.savefig(fig)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-group", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path(f"{BASE}/lesion_dwi_offset"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = resolve_project_path(args.output_dir)
    cases_dir = resolve_project_path(f"{BASE}/phase3_registration/cases")
    cases = select_cases(args.per_group)
    cases["review_id"] = [f"R{i + 1:02d}" for i in range(len(cases))]
    with PdfPages(output_dir / "mask_correspondence_review.pdf") as pdf:
        cover(pdf, cases)
        for _, row in cases.iterrows():
            page(pdf, row, cases_dir)
    template = cases[["review_id", "case_id", "annotation_variant", "category", "joint_contrast_at_zero"]].copy()
    template["mask_matches_t2w"] = ""
    template["mask_matches_adc_hbv"] = ""
    template["comment"] = ""
    template.to_csv(output_dir / "mask_correspondence_review_template.csv", index=False)
    print(cases.groupby(["category", "annotation_variant"]).size().to_string())
    print(f"Wrote {output_dir / 'mask_correspondence_review.pdf'}")


if __name__ == "__main__":
    main()
