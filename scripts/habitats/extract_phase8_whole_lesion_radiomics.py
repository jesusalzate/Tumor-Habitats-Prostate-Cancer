#!/usr/bin/env python3
"""Extract whole-lesion radiomics of each development index lesion for phase 8."""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

try:
    from .build_phase5_feature_panels import require, resolve_project_path
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase8_clinical_validation_v1.yaml"
)
MODALITIES = ("t2w", "adc", "hbv")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def select_index_lesions(descriptors: pd.DataFrame) -> pd.DataFrame:
    """Largest panel A lesion per development case; ties broken by lesion_id."""
    panel_a = descriptors[
        (descriptors["panel"] == "panel_a")
        & (descriptors["split_role"] == "development")
    ]
    ordered = panel_a.sort_values(
        ["case_id", "lesion_volume_ml", "lesion_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    return ordered.drop_duplicates("case_id", keep="first").reset_index(drop=True)


def build_extractor(settings: dict[str, Any], with_shape: bool):
    from radiomics import featureextractor

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=float(settings["bin_width"]),
        force2D=bool(settings["force_2d"]),
        force2Ddimension=int(settings["force_2d_dimension"]),
        normalize=bool(settings["normalize"]),
        label=1,
        additionalInfo=False,
    )
    extractor.disableAllFeatures()
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    for feature_class in settings["feature_classes"]:
        extractor.enableFeatureClassByName(feature_class)
    if with_shape:
        extractor.enableFeatureClassByName("shape")
    return extractor


def crop_box(index_zyx: np.ndarray, shape: tuple[int, ...], pad: int):
    low = np.maximum(index_zyx.min(axis=0) - pad, 0)
    high = np.minimum(index_zyx.max(axis=0) + pad + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high))


def extract_case(
    case_id: str,
    lesion_id: str,
    phase4_path: str,
    phase5_path: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    with h5py.File(phase5_path, "r") as panels:
        lesion = panels["cases"][case_id]["lesions"][lesion_id]
        index_zyx = np.asarray(lesion["index_zyx"], dtype=np.int64)
    with h5py.File(phase4_path, "r") as container:
        group = container["cases"][case_id]
        spacing = tuple(float(v) for v in group.attrs["spacing_xyz_mm"])
        shape = group["t2w"].shape
        box = crop_box(index_zyx, shape, int(settings["crop_padding_voxels"]))
        images = {m: np.asarray(group[m][box], dtype=np.float32) for m in MODALITIES}
    offset = np.asarray([s.start for s in box])
    mask = np.zeros(images["t2w"].shape, dtype=np.uint8)
    local = index_zyx - offset
    mask[local[:, 0], local[:, 1], local[:, 2]] = 1
    mask_image = sitk.GetImageFromArray(mask)
    mask_image.SetSpacing(spacing)

    row: dict[str, Any] = {"case_id": case_id, "lesion_id": lesion_id}
    for modality in MODALITIES:
        image = sitk.GetImageFromArray(images[modality])
        image.SetSpacing(spacing)
        with_shape = modality == settings["shape_from_modality"]
        extractor = build_extractor(settings, with_shape)
        result = extractor.execute(image, mask_image)
        for name, value in result.items():
            if not name.startswith("original_"):
                continue
            column = (
                f"wl_{name}"
                if name.startswith("original_shape_")
                else f"wl_{modality}_{name}"
            )
            row[column] = float(np.asarray(value))
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-cases", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    settings = config["whole_lesion_radiomics"]
    output_dir = args.output_dir or resolve_project_path(
        config["storage"]["output_directory"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / settings["output"]
    require(
        args.overwrite or not output.exists(),
        f"{output} exists; use --overwrite to replace it",
    )

    descriptors = pd.read_csv(
        resolve_project_path(config["inputs"]["phase7_descriptors"])
    )
    index = select_index_lesions(descriptors)
    require(
        set(index["split_role"]) == {"development"},
        "Locked test or external cases reached phase 8",
    )
    if args.max_cases:
        index = index.head(args.max_cases)

    phase4 = str(resolve_project_path(config["inputs"]["phase4_container"]))
    phase5 = str(resolve_project_path(config["inputs"]["phase5_container"]))
    workers = args.workers or int(config["execution"]["workers"])
    started = time.time()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                extract_case, r.case_id, r.lesion_id, phase4, phase5, settings
            ): r.case_id
            for r in index.itertuples()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if done % 25 == 0 or done == len(futures):
                print(
                    f"{done}/{len(futures)} lesions "
                    f"({time.time() - started:.0f} s)",
                    flush=True,
                )

    table = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    feature_columns = [c for c in table.columns if c.startswith("wl_")]
    finite = np.isfinite(table[feature_columns].to_numpy(dtype=float)).mean()
    require(finite > 0.99, f"Whole-lesion radiomics finite fraction {finite:.4f}")
    temporary = output.with_suffix(".tmp.csv")
    table.to_csv(temporary, index=False)
    temporary.replace(output)
    print(
        f"Wrote {output}: {len(table)} lesions x {len(feature_columns)} features, "
        f"finite fraction {finite:.6f}"
    )


if __name__ == "__main__":
    main()
