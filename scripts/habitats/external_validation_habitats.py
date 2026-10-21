#!/usr/bin/env python3
"""Phase 9: external validation of the frozen Panel A habitats on public TCIA/IDC data.

Subcommands
-----------
inventory      Query the IDC REST API for the candidate collections and write
               per-collection counts, sequences, sizes and licences.
fetch          Download the non-DCE series of a collection from the public IDC
               bucket (HTTPS, no credentials). Refuses more than --max-gb.
repeatability  QIN-PROSTATE-Repeatability test-retest: phase 3/4 replica on each
               visit, frozen Panel A assignment, phenotype agreement between visits.

The frozen phase 6 model is applied as is (no refit). No outcome data are used and the
PI-CAI locked test split is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")
# The module-provided OpenSSL lacks the site CA chain; the system bundle has it.
if Path("/etc/pki/tls/certs/ca-bundle.crt").is_file():
    os.environ.setdefault("SSL_CERT_FILE", "/etc/pki/tls/certs/ca-bundle.crt")

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "artifacts/habitats/external_validation"
RAW_ROOT = OUTPUT_ROOT / "raw"
MODEL_PATH = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1_3/phase6_habitat_discovery/habitat_models.h5"
IDC_API = "https://api.imaging.datacommons.cancer.gov/v3"
BUCKET_URL = "https://idc-open-data.s3.amazonaws.com"
COLLECTIONS = ("qin_prostate_repeatability", "prostate_fused_mri_pathology", "prostate_mri")


# --------------------------------------------------------------------------- IDC access
def idc_get(path: str) -> dict:
    with urllib.request.urlopen(f"{IDC_API}{path}", timeout=120) as response:
        return json.load(response)


def idc_sql(query: str) -> pd.DataFrame:
    request = urllib.request.Request(
        f"{IDC_API}/sql",
        data=json.dumps({"sql": query, "max_rows": 10000}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.load(response)
    if payload.get("truncated"):
        raise RuntimeError("IDC SQL result truncated")
    return pd.DataFrame(payload["rows"], columns=payload["columns"])


def collection_series(collection: str) -> pd.DataFrame:
    return idc_sql(
        "SELECT i.PatientID, i.StudyDate, i.StudyInstanceUID, i.Modality, i.SeriesDescription, "
        "i.SeriesNumber, i.SeriesInstanceUID, i.series_aws_url, i.instanceCount, i.series_size_MB, "
        "i.license_short_name, i.Manufacturer, i.ManufacturerModelName, m.MagneticFieldStrength, "
        "m.PixelSpacing_row_mm, m.SliceThickness, m.ReceiveCoilName, "
        "s.segmented_SeriesInstanceUID, s.SegmentedPropertyType_CodeMeanings AS segments "
        "FROM index i LEFT JOIN mr_index m USING(SeriesInstanceUID) "
        "LEFT JOIN seg_index s USING(SeriesInstanceUID) "
        f"WHERE i.collection_id = '{collection}' ORDER BY 1, 2, 4, 5"
    )


def cmd_inventory(args: argparse.Namespace) -> None:
    out = args.output_dir / "inventory"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"idc_version": idc_get("/version"), "collections": {}}
    for collection in COLLECTIONS:
        detail = idc_get(f"/collections/{collection}")
        series = collection_series(collection)
        series.to_csv(out / f"{collection}_series.csv", index=False)
        by_description = (
            series.groupby(["Modality", "SeriesDescription"])
            .agg(series=("SeriesInstanceUID", "size"), patients=("PatientID", "nunique"),
                 size_mb=("series_size_MB", "sum"))
            .reset_index()
            .sort_values("series", ascending=False)
        )
        by_description.to_csv(out / f"{collection}_series_descriptions.csv", index=False)
        non_dce = series[~series.SeriesDescription.str.contains("DCE|vibe|dyn", case=False, na=False)]
        summary["collections"][collection] = {
            key: detail.get(key)
            for key in ("collection_name", "patients", "studies", "series", "size_TB",
                        "modalities", "licenses", "description")
        } | {
            "size_GB_total": round(float(series.series_size_MB.sum()) / 1024, 3),
            "size_GB_without_dce": round(float(non_dce.series_size_MB.sum()) / 1024, 3),
        }
    (out / "collections_inventory.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: {kk: v[kk] for kk in ("patients", "size_GB_total", "size_GB_without_dce")}
                      for k, v in summary["collections"].items()}, indent=2))


def list_bucket(prefix: str) -> list[tuple[str, int]]:
    objects, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET_URL}/?{urllib.parse.urlencode(query)}", timeout=120) as r:
            root = ET.fromstring(r.read())
        ns = {"s3": root.tag.split("}")[0].strip("{")}
        for item in root.findall("s3:Contents", ns):
            objects.append((item.find("s3:Key", ns).text, int(item.find("s3:Size", ns).text)))
        if root.findtext("s3:IsTruncated", namespaces=ns) != "true":
            return objects
        token = root.findtext("s3:NextContinuationToken", namespaces=ns)


def safe_name(value: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in str(value)).strip("_")


def cmd_fetch(args: argparse.Namespace) -> None:
    series = collection_series(args.collection)
    exclude = series.SeriesDescription.str.contains(args.exclude_regex, case=False, na=False, regex=True)
    series = series[~exclude]
    if args.include_regex:
        series = series[series.SeriesDescription.str.contains(args.include_regex, case=False, na=False)]
    size_gb = float(series.series_size_MB.sum()) / 1024
    print(f"{args.collection}: {len(series)} series, {size_gb:.2f} GB")
    if size_gb > args.max_gb:
        raise SystemExit(f"Refusing to download {size_gb:.1f} GB > --max-gb {args.max_gb}")
    root = args.raw_root / args.collection
    rows, jobs = [], []
    for _, row in series.iterrows():
        target = (root / safe_name(row.PatientID) / safe_name(row.StudyDate)
                  / f"{row.Modality}_{safe_name(row.SeriesDescription)}_{row.SeriesInstanceUID[-8:]}")
        target.mkdir(parents=True, exist_ok=True)
        prefix = row.series_aws_url.replace("s3://idc-open-data/", "").rstrip("*")
        jobs += [(key, size, target / Path(key).name) for key, size in list_bucket(prefix)]
        rows.append(row.to_dict() | {"local_path": str(target.relative_to(PROJECT_ROOT))})

    def download(job: tuple[str, int, Path]) -> None:
        key, size, path = job
        if path.exists() and path.stat().st_size == size:
            return
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(f"{BUCKET_URL}/{key}", path.with_suffix(".part"))
                path.with_suffix(".part").rename(path)
                return
            except OSError:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Download failed: {key}")

    with ThreadPoolExecutor(args.threads) as pool:
        for done, _ in enumerate(pool.map(download, jobs), 1):
            if done % 2000 == 0:
                print(f"{done}/{len(jobs)} files", flush=True)
    pd.DataFrame(rows).to_csv(root / "local_series.csv", index=False)
    print(f"Saved to {root}")


# --------------------------------------------------------------------------- DICOM readers
def dicom_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.dcm"))


def diffusion_b_value(ds) -> float:
    if (0x0018, 0x9087) in ds:
        return float(ds[0x0018, 0x9087].value)
    if (0x0043, 0x1039) in ds:  # GE private: first value, sometimes offset by 1e9
        return float(ds[0x0043, 0x1039].value[0]) % 1e9
    raise ValueError("No diffusion b-value in DICOM header")


def image_from_files(files: list[Path]):
    import pydicom
    import SimpleITK as sitk

    headers = [(pydicom.dcmread(str(f), stop_before_pixels=True), f) for f in files]
    first = headers[0][0]
    row, col = np.array(first.ImageOrientationPatient[:3], float), np.array(first.ImageOrientationPatient[3:], float)
    normal = np.cross(row, col)
    ordered = sorted(headers, key=lambda h: float(np.dot(normal, np.array(h[0].ImagePositionPatient, float))))
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(f) for _, f in ordered])
    return reader.Execute()


def read_series(folder: Path):
    return image_from_files(dicom_files(folder))


def read_high_b(folder: Path):
    import pydicom

    groups: dict[float, list[Path]] = {}
    for f in dicom_files(folder):
        groups.setdefault(diffusion_b_value(pydicom.dcmread(str(f), stop_before_pixels=True)), []).append(f)
    b_max = max(groups)
    return image_from_files(groups[b_max]), b_max, sorted(groups)


def read_seg(path: Path, reference) -> dict[str, np.ndarray]:
    """Decode a DICOM SEG onto the grid of the image it segments (zyx boolean arrays)."""
    import pydicom

    ds = pydicom.dcmread(str(path))
    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    names = {int(s.SegmentNumber): str(s.SegmentedPropertyTypeCodeSequence[0].CodeMeaning)
             for s in ds.SegmentSequence}
    size = reference.GetSize()
    masks = {name: np.zeros(size[::-1], bool) for name in names.values()}
    if frames.shape[1:] != (size[1], size[0]):
        raise ValueError(f"{path}: SEG frame shape {frames.shape[1:]} differs from reference")
    for frame, group in zip(frames, ds.PerFrameFunctionalGroupsSequence):
        segment = int(group.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        position = [float(v) for v in group.PlanePositionSequence[0].ImagePositionPatient]
        index = reference.TransformPhysicalPointToContinuousIndex(position)
        if abs(index[0]) > 0.5 or abs(index[1]) > 0.5:
            raise ValueError(f"{path}: SEG frame origin is not on the reference grid {index}")
        k = int(round(index[2]))
        if not 0 <= k < size[2]:
            raise ValueError(f"{path}: SEG frame outside reference volume")
        masks[names[segment]][k] |= frame > 0
    return masks


def mask_image(array: np.ndarray, reference):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.CopyInformation(reference)
    return image


# --------------------------------------------------------------------------- per-visit pipeline
def visit_series(local: pd.DataFrame) -> dict[tuple[str, str], dict[str, Path]]:
    """Map (patient, study date) to the folders of T2W, ADC, DWI and their SEGs."""
    roles = {
        ("MR", "T2 Weighted Axial"): "t2w",
        ("MR", "Apparent Diffusion Coefficient"): "adc",
        ("MR", "DWI"): "dwi",
        ("SEG", "T2 Weighted Axial Segmentations"): "seg_t2w",
        ("SEG", "Apparent Diffusion Coefficient Segmentations"): "seg_adc",
    }
    visits: dict[tuple[str, str], dict[str, Path]] = {}
    for _, row in local.iterrows():
        role = roles.get((row.Modality, row.SeriesDescription))
        if role is None:
            continue
        entry = visits.setdefault((row.PatientID, str(row.StudyDate)), {})
        if role in entry:
            raise ValueError(f"Duplicate {role} for {row.PatientID} {row.StudyDate}")
        entry[role] = PROJECT_ROOT / row.local_path
    return visits


def process_visit(key: tuple[str, str], paths: dict[str, Path], phase4: dict) -> dict:
    """Phase 3 (identity resampling to the 1x1x3 mm T2W grid) and phase 4 replica, then
    frozen Panel A assignment of every multimodal-valid voxel."""
    import SimpleITK as sitk

    from preprocess_phase4_modalities import n4_correct_t2w, robust_clip_and_normalize
    from reconstruct_phase7_habitat_maps import assign_habitats, load_models
    from register_phase3_multimodal import (availability_on_common, make_common_reference,
                                            physical_identity_transform, resample_image, resample_label)

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    t2w = sitk.Cast(read_series(paths["t2w"]), sitk.sitkFloat32)
    adc = sitk.Cast(read_series(paths["adc"]), sitk.sitkFloat32)
    hbv, b_max, b_values = read_high_b(paths["dwi"])
    hbv = sitk.Cast(hbv, sitk.sitkFloat32)
    seg_t2w = read_seg(dicom_files(paths["seg_t2w"])[0], t2w)
    seg_adc = read_seg(dicom_files(paths["seg_adc"])[0], adc)

    reference = make_common_reference(t2w, [1.0, 1.0, 3.0])
    identity = physical_identity_transform(t2w)
    common = {
        "t2w": resample_image(t2w, reference, identity),
        "adc": resample_image(adc, reference, identity),
        "hbv": resample_image(hbv, reference, identity),
    }
    gland_image = resample_label(mask_image(seg_t2w["Prostate"], t2w), reference)
    valid = np.ones(reference.GetSize()[::-1], bool)
    for image in (t2w, adc, hbv):
        valid &= sitk.GetArrayFromImage(availability_on_common(image, reference, identity)) > 0
    gland = sitk.GetArrayFromImage(gland_image) > 0
    lesions = {}
    for source, segs, native in (("t2w_contour", seg_t2w, t2w), ("adc_contour", seg_adc, adc)):
        if "Lesion" in segs and segs["Lesion"].any():
            lesions[source] = sitk.GetArrayFromImage(resample_label(mask_image(segs["Lesion"], native), reference)) > 0
    pz = sitk.GetArrayFromImage(resample_label(mask_image(seg_t2w["Peripheral zone of the prostate"], t2w),
                                               reference)) > 0

    t2w_n4, n4_metrics = n4_correct_t2w(common["t2w"], gland_image, phase4["modalities"]["t2w"])
    sources = {"t2w": t2w_n4, "adc": common["adc"], "hbv": common["hbv"]}
    roi = gland & valid
    normalized, stats = {}, {}
    for modality, image in sources.items():
        array = sitk.GetArrayFromImage(image).astype(np.float32)
        clip = tuple(float(v) for v in phase4["modalities"][modality]["clip_percentiles"])
        normalized[modality], stats[modality] = robust_clip_and_normalize(array, roi, valid, clip)

    model = load_models(MODEL_PATH)["panel_a"]
    assert model["selected_feature_names"] == ["t2w_intensity", "adc_intensity", "hbv_intensity"]
    labels_volume = np.zeros(valid.shape, np.uint8)
    uncertainty_volume = np.zeros(valid.shape, np.float32)
    idx = np.nonzero(valid)
    labels, uncertainty, _ = assign_habitats(
        np.column_stack([normalized[m][idx].astype(np.float64) for m in ("t2w", "adc", "hbv")]), model)
    labels_volume[idx] = labels
    uncertainty_volume[idx] = uncertainty
    return {
        "patient": key[0], "date": key[1], "reference": reference,
        "t2w_n4": sitk.GetArrayFromImage(t2w_n4), "adc_raw": sitk.GetArrayFromImage(common["adc"]),
        "normalized": normalized, "labels": labels_volume, "uncertainty": uncertainty_volume,
        "valid": valid, "gland": gland, "pz": pz, "lesions": {k: v & valid for k, v in lesions.items()},
        "meta": {
            "patient": key[0], "date": key[1], "hbv_b_value": b_max, "dwi_b_values": str(b_values),
            "t2w_spacing": str(t2w.GetSpacing()), "adc_spacing": str(adc.GetSpacing()),
            "gland_voxels": int(roi.sum()), "adc_gland_median_raw": stats["adc"]["raw_roi_p50"],
            "adc_gland_p995_raw": stats["adc"]["raw_roi_p995"],
            "hbv_gland_median_raw": stats["hbv"]["raw_roi_p50"],
            "dwi_qc_pass": bool(stats["adc"]["raw_roi_p50"] >= ADC_GLAND_MEDIAN_MINIMUM),
            "n4_correction_p50": n4_metrics["n4_correction_factor_p50"],
            "gland_h1_fraction": float((labels_volume[roi] == 1).mean()),
            "gland_h2_fraction": float((labels_volume[roi] == 2).mean()),
            "gland_h3_fraction": float((labels_volume[roi] == 3).mean()),
        },
    }


def array_image(array: np.ndarray, reference):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image


def register_retest(fixed: dict, moving: dict):
    """Rigid retest-to-test registration of the N4 T2W, gland-masked Mattes MI, initialised
    at the gland centroids. The optimised transform is kept only if it improves gland Dice."""
    import SimpleITK as sitk

    f_img = array_image(fixed["t2w_n4"].astype(np.float32), fixed["reference"])
    m_img = array_image(moving["t2w_n4"].astype(np.float32), moving["reference"])
    f_gland = array_image(fixed["gland"].astype(np.uint8), fixed["reference"])
    m_gland = array_image(moving["gland"].astype(np.uint8), moving["reference"])
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(f_gland)
    f_c = np.array(stats.GetCentroid(1))
    stats.Execute(m_gland)
    m_c = np.array(stats.GetCentroid(1))
    initial = sitk.Euler3DTransform()
    initial.SetCenter(tuple(f_c))
    initial.SetTranslation(tuple(m_c - f_c))

    def gland_dice(transform) -> float:
        warped = sitk.GetArrayFromImage(sitk.Resample(m_gland, f_gland, transform, sitk.sitkNearestNeighbor, 0)) > 0
        return float(2 * (warped & fixed["gland"]).sum() / (warped.sum() + fixed["gland"].sum()))

    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.25, 42)
    method.SetMetricFixedMask(sitk.BinaryDilate(f_gland, [8, 8, 3]))
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 300, relaxationFactor=0.5)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(sitk.Euler3DTransform(initial), inPlace=False)
    optimized = method.Execute(f_img, m_img)
    dice_initial, dice_optimized = gland_dice(initial), gland_dice(optimized)
    chosen = optimized if dice_optimized >= dice_initial else initial
    return chosen, {"gland_dice_centroid": dice_initial, "gland_dice_rigid": dice_optimized,
                    "transform_used": "rigid_mi" if chosen is optimized else "gland_centroid",
                    "gland_dice": max(dice_initial, dice_optimized)}


def warp(array: np.ndarray, moving: dict, fixed: dict, transform, nearest: bool) -> np.ndarray:
    import SimpleITK as sitk

    image = array_image(array.astype(np.uint8 if nearest else np.float32), moving["reference"])
    out = sitk.Resample(image, fixed["reference"], transform,
                        sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear, 0)
    return sitk.GetArrayFromImage(out)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else np.nan


def lesion_phenotype(visit: dict, mask: np.ndarray, labels=None, uncertainty=None, adc=None, hbv=None,
                     gland=None, adc_raw=None) -> dict:
    from analyze_contour_robustness import phenotype

    spacing_zyx = tuple(reversed(visit["reference"].GetSpacing()))
    labels = visit["labels"] if labels is None else labels
    row = phenotype(mask, labels, visit["uncertainty"] if uncertainty is None else uncertainty,
                    visit["normalized"]["adc"] if adc is None else adc,
                    visit["normalized"]["hbv"] if hbv is None else hbv,
                    visit["gland"] & visit["valid"] if gland is None else gland, spacing_zyx)
    adc_raw = visit["adc_raw"] if adc_raw is None else adc_raw
    voxel_ml = float(np.prod(spacing_zyx)) / 1000
    row["adc_median_raw"] = float(np.median(adc_raw[mask])) if mask.any() else np.nan
    for h in (2, 3):
        row[f"h{h}_volume_ml"] = float(((labels == h) & mask).sum() * voxel_ml)
    row["pz_fraction"] = float(visit["pz"][mask].mean()) if mask.any() else np.nan
    return row


def compare_patient(patient: str, test: dict, retest: dict) -> tuple[list[dict], dict]:
    transform, reg = register_retest(test, retest)
    rows, agreement = [], {"patient": patient} | reg
    labels_on_test = warp(retest["labels"], retest, test, transform, nearest=True)
    valid_on_test = warp(retest["valid"], retest, test, transform, nearest=True) > 0
    mapped = {
        "labels": labels_on_test,
        "uncertainty": warp(retest["uncertainty"], retest, test, transform, nearest=False),
        "adc": warp(retest["normalized"]["adc"], retest, test, transform, nearest=False),
        "hbv": warp(retest["normalized"]["hbv"], retest, test, transform, nearest=False),
        "adc_raw": warp(retest["adc_raw"], retest, test, transform, nearest=False),
        "gland": (warp(retest["gland"], retest, test, transform, nearest=True) > 0) & valid_on_test,
    }
    for source in ("adc_contour", "t2w_contour"):
        if source not in test["lesions"] or source not in retest["lesions"]:
            continue
        m_test = test["lesions"][source]
        m_retest_native = retest["lesions"][source]
        m_retest = (warp(m_retest_native, retest, test, transform, nearest=True) > 0) & valid_on_test
        # (a) Independent contours: each visit with its own contour, native grid.
        rows.append({"patient": patient, "contour": source, "design": "independent_contours", "visit": "test"}
                    | lesion_phenotype(test, m_test))
        rows.append({"patient": patient, "contour": source, "design": "independent_contours", "visit": "retest"}
                    | lesion_phenotype(retest, m_retest_native))
        # (b) Fixed contour: the test contour on both visits (retest data warped to test).
        fixed_mask = m_test & valid_on_test
        rows.append({"patient": patient, "contour": source, "design": "fixed_test_contour", "visit": "test"}
                    | lesion_phenotype(test, fixed_mask))
        rows.append({"patient": patient, "contour": source, "design": "fixed_test_contour", "visit": "retest"}
                    | lesion_phenotype(test, fixed_mask, **mapped))
        overlap = m_test & m_retest
        a, b = test["labels"][fixed_mask], labels_on_test[fixed_mask]
        agreement |= {
            f"{source}_lesion_dice": dice(m_test, m_retest),
            **{f"{source}_h{h}_dice_independent": dice(m_test & (test["labels"] == h),
                                                       m_retest & (labels_on_test == h)) for h in (1, 2, 3)},
            **{f"{source}_h{h}_dice_fixed": dice(a == h, b == h) for h in (1, 2, 3)},
            f"{source}_voxel_agreement_fixed": float((a == b).mean()) if a.size else np.nan,
            f"{source}_kappa_fixed": cohen_kappa(a, b),
            f"{source}_overlap_voxels": int(overlap.sum()),
        }
    return rows, agreement


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return np.nan
    observed = float((a == b).mean())
    expected = float(sum((a == h).mean() * (b == h).mean() for h in (1, 2, 3)))
    return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def run_patient(job: tuple[str, list, dict]) -> tuple[list[dict], dict | None, list[dict]]:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    patient, visits, phase4 = job
    processed = [process_visit(key, paths, phase4) for key, paths in sorted(visits)]
    meta = [v["meta"] | {"visit": ("test", "retest")[i], "lesion_sources": ",".join(sorted(v["lesions"]))}
            for i, v in enumerate(processed)]
    if len(processed) != 2 or not (set(processed[0]["lesions"]) & set(processed[1]["lesions"])):
        return [], None, meta
    rows, agreement = compare_patient(patient, processed[0], processed[1])
    render_patient(processed, Path(phase4["_qc_dir"]) / f"{patient}.png")
    return rows, agreement, meta


def render_patient(visits: list[dict], path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    colors = ListedColormap(["#d62728", "#2ca02c", "#1f77b4"])
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8))
    for row, visit in enumerate(visits):
        lesion = visit["lesions"].get("adc_contour", next(iter(visit["lesions"].values()), None))
        z = int(np.argmax(lesion.sum(axis=(1, 2)))) if lesion is not None and lesion.any() else visit["gland"].shape[0] // 2
        ys, xs = np.nonzero(visit["gland"][z] | (lesion[z] if lesion is not None else False))
        crop = (slice(max(ys.min() - 10, 0), ys.max() + 10), slice(max(xs.min() - 10, 0), xs.max() + 10)) if ys.size else (slice(None), slice(None))
        for col, (title, image) in enumerate((("T2W (N4, z)", visit["normalized"]["t2w"]),
                                              ("ADC (z)", visit["normalized"]["adc"]),
                                              ("Habitats in lesion", visit["normalized"]["t2w"]))):
            ax = axes[row, col]
            ax.imshow(image[z][crop], cmap="gray", vmin=-3, vmax=3)
            if col == 2 and lesion is not None:
                overlay = np.ma.masked_where(~lesion[z], visit["labels"][z])[crop]
                ax.imshow(overlay, cmap=colors, vmin=1, vmax=3, alpha=0.75, interpolation="nearest")
            if lesion is not None:
                ax.contour(lesion[z][crop], levels=[0.5], colors="yellow", linewidths=0.8)
            ax.contour(visit["gland"][z][crop], levels=[0.5], colors="cyan", linewidths=0.6)
            ax.set_title(f"{visit['patient']} {visit['date']} — {title}", fontsize=8)
            ax.axis("off")
    fig.suptitle("H1 red, H2 green, H3 blue; yellow = ADC-contour lesion, cyan = gland", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- statistics
def icc_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    from analyze_contour_robustness import icc_a1

    point = icc_a1(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(np.r_[x[i], y[i]]) > 0:
            boots.append(icc_a1(x[i], y[i]))
    low, high = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return point, float(low), float(high)


LOG_DESCRIPTORS = ("volume_ml", "h1_volume_ml", "h2_volume_ml", "h3_volume_ml")
SUMMARY_DESCRIPTORS = ("h1_volume_ml", "h1_fraction", "volume_ml", "h2_fraction", "h3_fraction",
                       "h2_volume_ml", "h3_volume_ml", "entropy", "mean_uncertainty",
                       "h1_border_distance_mm", "h1_components", "dwi_contrast", "adc_median_raw")
LOG_OFFSET_ML = 0.01
# DWI quality gate: a whole-gland median ADC below this (x1e-6 mm2/s) indicates a failed
# b=1400 acquisition (noise-floor-limited signal), seen on visual review of PCAMPMRI-00001.
ADC_GLAND_MEDIAN_MINIMUM = 600.0


def agreement_table(phenotypes: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (analysis_set, contour, design), group in phenotypes.groupby(["analysis_set", "contour", "design"]):
        wide = group.pivot(index="patient", columns="visit")
        for d in SUMMARY_DESCRIPTORS:
            if (d, "test") not in wide:
                continue
            x, y = wide[(d, "test")].astype(float), wide[(d, "retest")].astype(float)
            ok = (x.notna() & y.notna()).values
            x, y = x.values[ok], y.values[ok]
            if len(x) < 3:
                continue
            icc, low, high = icc_ci(x, y)
            diff = y - x
            row = {"analysis_set": analysis_set, "contour": contour, "design": design, "descriptor": d, "n": int(len(x)),
                   "median_test": float(np.median(x)), "median_retest": float(np.median(y)),
                   "mean_difference": float(diff.mean()),
                   "loa_low": float(diff.mean() - 1.96 * diff.std(ddof=1)),
                   "loa_high": float(diff.mean() + 1.96 * diff.std(ddof=1)),
                   "within_subject_sd": float(np.sqrt((diff ** 2).mean() / 2)),
                   "repeatability_coefficient": float(2.77 * np.sqrt((diff ** 2).mean() / 2)),
                   "icc_a1": icc, "icc_ci_low": low, "icc_ci_high": high}
            if d in LOG_DESCRIPTORS:
                lx, ly = np.log(x + LOG_OFFSET_ML), np.log(y + LOG_OFFSET_ML)
                sw = np.sqrt(((ly - lx) ** 2).mean() / 2)
                icc_l, low_l, high_l = icc_ci(lx, ly)
                row |= {"icc_log": icc_l, "icc_log_ci_low": low_l, "icc_log_ci_high": high_l,
                        "wcv_percent": float(100 * np.sqrt(np.exp(sw ** 2) - 1)),
                        "rc_percent": float(100 * (np.exp(2.77 * sw) - 1))}
            out.append(row)
    return pd.DataFrame(out)


def cmd_repeatability(args: argparse.Namespace) -> None:
    import sys
    from concurrent.futures import ProcessPoolExecutor

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    out = args.output_dir
    (out / "qc").mkdir(parents=True, exist_ok=True)
    local = pd.read_csv(args.raw_root / "qin_prostate_repeatability" / "local_series.csv")
    visits = visit_series(local)
    phase4 = yaml.safe_load((PROJECT_ROOT / "configs/habitats/phase4_preprocessing_v1.yaml").read_text())
    phase4["_qc_dir"] = str(out / "qc")
    by_patient: dict[str, list] = {}
    for key, paths in visits.items():
        by_patient.setdefault(key[0], []).append((key, paths))
    jobs = [(p, v, phase4) for p, v in sorted(by_patient.items())]
    rows, agreements, metas = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for patient_rows, agreement, meta in pool.map(run_patient, jobs):
            rows += patient_rows
            metas += meta
            if agreement:
                agreements.append(agreement)
            print(f"done {meta[0]['patient']}: lesion pair={'yes' if agreement else 'no'}", flush=True)
    metas = pd.DataFrame(metas)
    passing = set(metas.groupby("patient").dwi_qc_pass.all().loc[lambda x: x].index)
    phenotypes = pd.DataFrame(rows)
    phenotypes["dwi_qc_pass_both_visits"] = phenotypes.patient.isin(passing)
    phenotypes.to_csv(out / "visit_phenotypes.csv", index=False)
    spatial = pd.DataFrame(agreements)
    spatial["dwi_qc_pass_both_visits"] = spatial.patient.isin(passing)
    spatial.to_csv(out / "spatial_agreement.csv", index=False)
    metas.to_csv(out / "visit_metadata.csv", index=False)
    summary = agreement_table(pd.concat([
        phenotypes.assign(analysis_set="primary_dwi_qc_pass")[phenotypes.dwi_qc_pass_both_visits],
        phenotypes.assign(analysis_set="sensitivity_all_pairs")]))
    summary.to_csv(out / "repeatability_agreement.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "collection": "qin_prostate_repeatability", "patients": len(by_patient),
        "patients_with_lesion_both_visits": len(agreements), "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "model_refit": False, "outcomes_used": False, "log_offset_ml": LOG_OFFSET_ML,
        "adc_gland_median_minimum": ADC_GLAND_MEDIAN_MINIMUM,
        "patients_dwi_qc_pass_both_visits": sorted(passing & set(spatial.patient)),
        "spatial_medians_primary": spatial[spatial.dwi_qc_pass_both_visits]
        .drop(columns=["patient", "transform_used", "dwi_qc_pass_both_visits"]).median().to_dict(),
    }, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
        print(spatial.drop(columns=["transform_used"]).set_index("patient").T.round(2))


# --------------------------------------------------------------------------- CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory")
    inventory.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--collection", required=True, choices=COLLECTIONS)
    fetch.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    fetch.add_argument("--exclude-regex", default=r"DCE|vibe|localizer|HASTE|FLASH|POST")
    fetch.add_argument("--include-regex", default="")
    fetch.add_argument("--max-gb", type=float, default=20.0)
    fetch.add_argument("--threads", type=int, default=8)
    rep = sub.add_parser("repeatability")
    rep.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    rep.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "qin_repeatability")
    rep.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    {"inventory": cmd_inventory, "fetch": cmd_fetch, "repeatability": cmd_repeatability}[args.command](args)


if __name__ == "__main__":
    main()
