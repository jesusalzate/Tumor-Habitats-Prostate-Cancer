#!/usr/bin/env python3
"""Register eligible development/external cases and create the common phase-3 grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_ROOT = PROJECT_ROOT / "artifacts" / "habitats" / "prostate_mri_habitats_v1"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "habitats" / "phase3_registration_v1_2.yaml"
DEFAULT_DATA_ROOT = Path(os.environ.get("PICAI_DATA_ROOT", "/projects/ceib/data_picai"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case-manifest", type=Path, default=PHASE_ROOT / "case_manifest.csv")
    parser.add_argument(
        "--phase2-flags", type=Path, default=PHASE_ROOT / "phase2_qc" / "case_qc_flags.csv"
    )
    parser.add_argument(
        "--phase2-reviews",
        type=Path,
        default=PHASE_ROOT / "phase2_qc" / "blinded_visual_review_queue.csv",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PHASE_ROOT / "phase3_registration")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case-id", action="append", help="Run only selected case_id; repeatable")
    parser.add_argument("--limit", type=int, help="Deterministic smoke-test limit")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.10g")
    os.replace(temporary, path)


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def select_eligible_cases(
    manifest: pd.DataFrame,
    flags: pd.DataFrame,
    reviews: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    review_columns = reviews[["case_id", "review_status", "review_decision"]].copy()
    selected = manifest.merge(
        flags[["case_id", "hard_fail", "review_required", "registration_strategy"]],
        on="case_id",
        how="inner",
        validate="one_to_one",
    ).merge(review_columns, on="case_id", how="left", validate="one_to_one")
    selected["hard_fail"] = bool_series(selected["hard_fail"])
    selected["review_required"] = bool_series(selected["review_required"])
    accepted = set(config["selection"]["accepted_visual_decisions"])
    review_ok = (~selected["review_required"]) | selected["review_decision"].isin(accepted)
    scope = (
        (selected["protocol_role"].eq("primary") & selected["split_role"].eq("development"))
        | selected["protocol_role"].eq("external_technical")
    )
    eligible = selected.loc[scope & ~selected["hard_fail"] & review_ok].copy()
    if eligible["split_role"].eq("locked_test").any():
        raise AssertionError("Locked-test case entered phase 3")
    development_count = int(
        (eligible["protocol_role"].eq("primary") & eligible["split_role"].eq("development")).sum()
    )
    external_count = int(eligible["protocol_role"].eq("external_technical").sum())
    if development_count != int(config["selection"]["expected_development_cases"]):
        raise AssertionError(f"Expected 339 eligible development cases, found {development_count}")
    if external_count != int(config["selection"]["expected_external_cases"]):
        raise AssertionError(f"Expected 101 external cases, found {external_count}")
    return eligible.sort_values("case_id").reset_index(drop=True)


def resolve_path(data_root: Path, relative: Any) -> Path | None:
    if pd.isna(relative) or not str(relative).strip():
        return None
    path = Path(str(relative))
    return path if path.is_absolute() else data_root / path


def make_common_reference(fixed: sitk.Image, spacing: list[float]) -> sitk.Image:
    target_spacing = tuple(float(value) for value in spacing)
    size = tuple(
        int(math.ceil((old_size - 1) * old_spacing / new_spacing) + 1)
        for old_size, old_spacing, new_spacing in zip(
            fixed.GetSize(), fixed.GetSpacing(), target_spacing
        )
    )
    reference = sitk.Image(size, sitk.sitkFloat32)
    reference.SetSpacing(target_spacing)
    reference.SetOrigin(fixed.GetOrigin())
    reference.SetDirection(fixed.GetDirection())
    return reference


def geometry_exact(first: sitk.Image, second: sitk.Image) -> bool:
    return (
        first.GetSize() == second.GetSize()
        and first.GetSpacing() == second.GetSpacing()
        and first.GetOrigin() == second.GetOrigin()
        and first.GetDirection() == second.GetDirection()
    )


def binary_mask_on(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    resampled = sitk.Resample(
        sitk.Cast(mask > 0, sitk.sitkUInt8),
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return sitk.Cast(resampled > 0, sitk.sitkUInt8)


def metric_value(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
    fixed_mask: sitk.Image | None,
    bins: int,
) -> float:
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(bins))
    method.SetInterpolator(sitk.sitkLinear)
    if fixed_mask is not None:
        method.SetMetricFixedMask(fixed_mask)
    method.SetInitialTransform(transform)
    try:
        return float(method.MetricEvaluate(fixed, moving))
    except RuntimeError:
        return float("nan")


def physical_identity_transform(
    fixed: sitk.Image, fixed_mask: sitk.Image | None = None
) -> sitk.Euler3DTransform:
    transform = sitk.Euler3DTransform()
    if fixed_mask is not None and int(sitk.GetArrayViewFromImage(fixed_mask).sum()) > 0:
        statistics = sitk.LabelShapeStatisticsImageFilter()
        statistics.Execute(sitk.Cast(fixed_mask > 0, sitk.sitkUInt8))
        center = statistics.GetCentroid(1)
    else:
        center_index = tuple((size - 1) / 2.0 for size in fixed.GetSize())
        center = fixed.TransformContinuousIndexToPhysicalPoint(center_index)
    transform.SetCenter(center)
    return transform


def register_rigid(
    fixed: sitk.Image,
    moving: sitk.Image,
    fixed_mask: sitk.Image | None,
    settings: dict[str, Any],
) -> tuple[sitk.Transform, dict[str, Any]]:
    identity = physical_identity_transform(fixed, fixed_mask)
    pre_metric = metric_value(
        fixed, moving, identity, fixed_mask, int(settings["histogram_bins"])
    )
    initial = physical_identity_transform(fixed, fixed_mask)
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(
        numberOfHistogramBins=int(settings["histogram_bins"])
    )
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(
        float(settings["sampling_fraction"]), int(settings["random_seed"])
    )
    if fixed_mask is not None:
        method.SetMetricFixedMask(fixed_mask)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(settings["learning_rate"]),
        minStep=float(settings["minimum_step"]),
        numberOfIterations=int(settings["iterations"]),
        relaxationFactor=float(settings["relaxation_factor"]),
        gradientMagnitudeTolerance=float(settings["gradient_tolerance"]),
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([int(value) for value in settings["shrink_factors"]])
    method.SetSmoothingSigmasPerLevel([float(value) for value in settings["smoothing_sigmas_mm"]])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(initial, inPlace=False)
    result = method.Execute(fixed, moving)
    post_metric = metric_value(
        fixed, moving, result, fixed_mask, int(settings["histogram_bins"])
    )
    return result, {
        "pre_metric": pre_metric,
        "post_metric": post_metric,
        "metric_improvement": pre_metric - post_metric,
        "optimizer_metric": float(method.GetMetricValue()),
        "optimizer_iterations": int(method.GetOptimizerIteration()),
        "optimizer_stop_condition": method.GetOptimizerStopConditionDescription(),
    }


def lesion_coverage_for_transform(
    lesion_common: sitk.Image,
    moving: sitk.Image,
    reference: sitk.Image,
    transform: sitk.Transform,
) -> float:
    lesion = sitk.GetArrayViewFromImage(lesion_common) > 0
    if not lesion.any():
        return float("nan")
    available = sitk.GetArrayViewFromImage(
        availability_on_common(moving, reference, transform)
    ) > 0
    return float((lesion & available).sum() / lesion.sum())


def select_candidate_transform(
    candidate: sitk.Transform,
    candidate_metrics: dict[str, Any],
    identity: sitk.Transform,
    moving_images: list[sitk.Image],
    lesion_common: sitk.Image,
    reference: sitk.Image,
    acceptance: dict[str, Any],
) -> tuple[sitk.Transform, dict[str, Any]]:
    candidate_coverages = [
        lesion_coverage_for_transform(lesion_common, moving, reference, candidate)
        for moving in moving_images
    ]
    identity_coverages = [
        lesion_coverage_for_transform(lesion_common, moving, reference, identity)
        for moving in moving_images
    ]
    details = transform_details(candidate)
    minimum_improvement = float(
        acceptance["minimum_full_resolution_metric_improvement"]
    )
    minimum_coverage = float(acceptance["minimum_lesion_fov_fraction"])
    reasons: list[str] = []
    if not np.isfinite(float(candidate_metrics["metric_improvement"])):
        reasons.append("nonfinite_metric_improvement")
    elif float(candidate_metrics["metric_improvement"]) <= minimum_improvement:
        reasons.append("metric_not_improved")
    if not bool(details["parameters_finite"]):
        reasons.append("nonfinite_transform_parameters")
    if not candidate_coverages or min(candidate_coverages) < minimum_coverage:
        reasons.append("candidate_reduces_lesion_coverage")
    accepted = not reasons
    selected = candidate if accepted else identity
    selected_metrics = dict(candidate_metrics)
    selected_metrics.update(
        {
            "candidate_post_metric": candidate_metrics["post_metric"],
            "candidate_metric_improvement": candidate_metrics["metric_improvement"],
            "candidate_minimum_lesion_coverage": min(candidate_coverages),
            "identity_minimum_lesion_coverage": min(identity_coverages),
            "transform_selection": "optimized_rigid" if accepted else "physical_identity_fallback",
            "transform_fallback_reasons": ";".join(reasons),
        }
    )
    if not accepted:
        selected_metrics["post_metric"] = selected_metrics["pre_metric"]
        selected_metrics["metric_improvement"] = 0.0
    return selected, selected_metrics


def transform_details(transform: sitk.Transform) -> dict[str, Any]:
    leaf = transform
    if transform.GetName() == "CompositeTransform":
        composite = sitk.CompositeTransform(transform)
        leaf = composite.GetNthTransform(composite.GetNumberOfTransforms() - 1)
    parameters = np.asarray(leaf.GetParameters(), dtype=float)
    fixed_parameters = np.asarray(leaf.GetFixedParameters(), dtype=float)
    rotation = parameters[:3] if len(parameters) >= 6 else np.full(3, np.nan)
    translation = parameters[3:6] if len(parameters) >= 6 else np.full(3, np.nan)
    return {
        "transform_name": leaf.GetName(),
        "transform_parameters": ";".join(f"{value:.10g}" for value in parameters),
        "transform_fixed_parameters": ";".join(
            f"{value:.10g}" for value in fixed_parameters
        ),
        "rotation_x_deg": float(np.degrees(rotation[0])),
        "rotation_y_deg": float(np.degrees(rotation[1])),
        "rotation_z_deg": float(np.degrees(rotation[2])),
        "translation_x_mm": float(translation[0]),
        "translation_y_mm": float(translation[1]),
        "translation_z_mm": float(translation[2]),
        "parameters_finite": bool(np.isfinite(parameters).all()),
    }


def availability_on_common(
    moving: sitk.Image, reference: sitk.Image, transform: sitk.Transform
) -> sitk.Image:
    available = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
    available.CopyInformation(moving)
    available = available + 1
    return sitk.Resample(
        available,
        reference,
        transform,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def resample_image(
    image: sitk.Image, reference: sitk.Image, transform: sitk.Transform
) -> sitk.Image:
    return sitk.Resample(
        sitk.Cast(image, sitk.sitkFloat32),
        reference,
        transform,
        sitk.sitkLinear,
        0.0,
        sitk.sitkFloat32,
    )


def resample_label(image: sitk.Image, reference: sitk.Image) -> sitk.Image:
    return sitk.Resample(
        sitk.Cast(image, sitk.sitkUInt8),
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )


def atomic_write_image(image: sitk.Image, path: Path, compression: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".nii.gz"):
        temporary = path.with_name(path.name[:-7] + ".tmp.nii.gz")
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
    sitk.WriteImage(image, str(temporary), bool(compression))
    os.replace(temporary, path)


def atomic_write_transform(transform: sitk.Transform, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp" + path.suffix)
    sitk.WriteTransform(transform, str(temporary))
    os.replace(temporary, path)


def prefixed(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def identity_metrics(
    fixed: sitk.Image,
    moving: sitk.Image,
    identity: sitk.Transform,
    fixed_mask: sitk.Image | None,
    common_lesion: sitk.Image,
    reference: sitk.Image,
    bins: int,
    selection: str,
    stop_condition: str,
) -> dict[str, Any]:
    metric = metric_value(fixed, moving, identity, fixed_mask, bins)
    coverage = lesion_coverage_for_transform(
        common_lesion, moving, reference, identity
    )
    return {
        "pre_metric": metric,
        "post_metric": metric,
        "metric_improvement": 0.0,
        "optimizer_metric": float("nan"),
        "optimizer_iterations": 0,
        "optimizer_stop_condition": stop_condition,
        "candidate_post_metric": float("nan"),
        "candidate_metric_improvement": float("nan"),
        "candidate_minimum_lesion_coverage": coverage,
        "identity_minimum_lesion_coverage": coverage,
        "transform_selection": selection,
        "transform_fallback_reasons": "",
    }


def relative(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def process_case(
    case: dict[str, Any],
    config: dict[str, Any],
    data_root_text: str,
    output_dir_text: str,
    overwrite: bool,
) -> dict[str, Any]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(
        int(config["rigid_registration"]["threads_per_registration"])
    )
    data_root = Path(data_root_text)
    output_dir = Path(output_dir_text)
    case_dir = output_dir / "cases" / str(case["case_id"])
    marker = case_dir / "metrics.json"
    if marker.is_file() and not overwrite:
        return json.loads(marker.read_text(encoding="utf-8"))
    primary_mode = str(
        config["rigid_registration"].get("execution_mode", "optimize_and_select")
    )
    applied_strategy = (
        "physical_identity_resample_to_match"
        if case["protocol_role"] == "external_technical"
        or primary_mode == "identity_resample_to_match"
        else case["registration_strategy"]
    )
    base: dict[str, Any] = {
        "cohort_id": case["cohort_id"],
        "patient_key": case["patient_key"],
        "case_id": case["case_id"],
        "protocol_role": case["protocol_role"],
        "split_role": case["split_role"],
        "cv_fold": case.get("cv_fold"),
        "annotation_variant": case["annotation_variant"],
        "registration_strategy": applied_strategy,
        "registration_routing_hint": case["registration_strategy"],
        "success": False,
        "error": "",
    }
    try:
        paths = {
            name: resolve_path(data_root, case.get(column))
            for name, column in {
                "t2w": "t2w_path",
                "adc": "adc_path",
                "hbv": "hbv_path",
                "lesion": "lesion_mask_path",
                "gland": "whole_gland_path",
                "zonal": "zonal_path",
            }.items()
        }
        required = ["t2w", "adc", "hbv", "lesion"]
        missing = [name for name in required if paths[name] is None or not paths[name].is_file()]
        if missing:
            raise FileNotFoundError(f"Missing phase-3 inputs: {missing}")
        fixed = sitk.Cast(sitk.ReadImage(str(paths["t2w"])), sitk.sitkFloat32)
        adc = sitk.Cast(sitk.ReadImage(str(paths["adc"])), sitk.sitkFloat32)
        hbv = sitk.Cast(sitk.ReadImage(str(paths["hbv"])), sitk.sitkFloat32)
        lesion_native = sitk.ReadImage(str(paths["lesion"]))
        gland_native = (
            sitk.ReadImage(str(paths["gland"]))
            if paths["gland"] is not None and paths["gland"].is_file()
            else None
        )
        zonal_native = (
            sitk.ReadImage(str(paths["zonal"]))
            if paths["zonal"] is not None and paths["zonal"].is_file()
            else None
        )
        gland_fixed = binary_mask_on(gland_native, fixed) if gland_native is not None else None
        identity = physical_identity_transform(fixed, gland_fixed)
        settings = config["rigid_registration"]
        acceptance = settings["transform_acceptance"]
        reference = make_common_reference(fixed, config["common_grid"]["spacing_mm"])
        common_lesion = resample_label(lesion_native, reference)
        if (
            case["protocol_role"] == "external_technical"
            or primary_mode == "identity_resample_to_match"
        ):
            adc_transform = identity
            hbv_transform = identity
            external = case["protocol_role"] == "external_technical"
            selection = (
                "physical_identity_external"
                if external
                else "physical_identity_primary"
            )
            stop_condition = (
                "identity_external_common_native_geometry"
                if external
                else "identity_primary_resample_to_match_v1_2"
            )
            metric_mask = None if external else gland_fixed
            adc_metrics = identity_metrics(
                fixed,
                adc,
                identity,
                metric_mask,
                common_lesion,
                reference,
                settings["histogram_bins"],
                selection,
                stop_condition,
            )
            hbv_metrics = identity_metrics(
                fixed,
                hbv,
                identity,
                metric_mask,
                common_lesion,
                reference,
                settings["histogram_bins"],
                selection,
                stop_condition,
            )
        else:
            if gland_fixed is None or int(sitk.GetArrayViewFromImage(gland_fixed).sum()) == 0:
                raise ValueError("PI-CAI rigid registration requires a nonempty prostate mask")
            adc_candidate, adc_candidate_metrics = register_rigid(
                fixed, adc, gland_fixed, settings
            )
            shared_moving = (
                [adc, hbv]
                if case["registration_strategy"] != "separate_adc_and_hbv_registration"
                else [adc]
            )
            adc_transform, adc_metrics = select_candidate_transform(
                adc_candidate,
                adc_candidate_metrics,
                identity,
                shared_moving,
                common_lesion,
                reference,
                acceptance,
            )
            if case["registration_strategy"] == "separate_adc_and_hbv_registration":
                hbv_candidate, hbv_candidate_metrics = register_rigid(
                    fixed, hbv, gland_fixed, settings
                )
                hbv_transform, hbv_metrics = select_candidate_transform(
                    hbv_candidate,
                    hbv_candidate_metrics,
                    identity,
                    [hbv],
                    common_lesion,
                    reference,
                    acceptance,
                )
            else:
                hbv_transform = adc_transform
                pre_hbv = metric_value(fixed, hbv, identity, gland_fixed, settings["histogram_bins"])
                post_hbv = metric_value(
                    fixed, hbv, hbv_transform, gland_fixed, settings["histogram_bins"]
                )
                hbv_metrics = {
                    "pre_metric": pre_hbv,
                    "post_metric": post_hbv,
                    "metric_improvement": pre_hbv - post_hbv,
                    "optimizer_metric": float("nan"),
                    "optimizer_iterations": 0,
                    "optimizer_stop_condition": "shared_adc_selected_transform",
                    "candidate_post_metric": float("nan"),
                    "candidate_metric_improvement": float("nan"),
                    "candidate_minimum_lesion_coverage": lesion_coverage_for_transform(
                        common_lesion, hbv, reference, hbv_transform
                    ),
                    "identity_minimum_lesion_coverage": lesion_coverage_for_transform(
                        common_lesion, hbv, reference, identity
                    ),
                    "transform_selection": adc_metrics["transform_selection"],
                    "transform_fallback_reasons": adc_metrics["transform_fallback_reasons"],
                }

        common_t2w = resample_image(fixed, reference, identity)
        common_adc = resample_image(adc, reference, adc_transform)
        common_hbv = resample_image(hbv, reference, hbv_transform)
        common_gland = resample_label(gland_native, reference) if gland_native is not None else None
        common_zonal = resample_label(zonal_native, reference) if zonal_native is not None else None
        t2_available = availability_on_common(fixed, reference, identity)
        adc_available = availability_on_common(adc, reference, adc_transform)
        hbv_available = availability_on_common(hbv, reference, hbv_transform)
        valid = sitk.Cast(
            (t2_available > 0) & (adc_available > 0) & (hbv_available > 0),
            sitk.sitkUInt8,
        )
        lesion_array = sitk.GetArrayViewFromImage(common_lesion) > 0
        valid_array = sitk.GetArrayViewFromImage(valid) > 0
        lesion_voxels = int(lesion_array.sum())
        covered_voxels = int((lesion_array & valid_array).sum())
        coverage = float(covered_voxels / lesion_voxels) if lesion_voxels else float("nan")

        outputs = {
            "t2w": case_dir / "t2w_common.nii.gz",
            "adc": case_dir / "adc_common.nii.gz",
            "hbv": case_dir / "hbv_common.nii.gz",
            "lesion": case_dir / "lesion_mask_common.nii.gz",
            "valid": case_dir / "multimodal_valid_mask.nii.gz",
            "adc_transform": case_dir / "adc_to_t2w.tfm",
            "hbv_transform": case_dir / "hbv_to_t2w.tfm",
        }
        if common_gland is not None:
            outputs["gland"] = case_dir / "whole_gland_mask_common.nii.gz"
        if common_zonal is not None:
            outputs["zonal"] = case_dir / "zonal_mask_common.nii.gz"
        atomic_write_image(common_t2w, outputs["t2w"])
        atomic_write_image(common_adc, outputs["adc"])
        atomic_write_image(common_hbv, outputs["hbv"])
        atomic_write_image(common_lesion, outputs["lesion"])
        atomic_write_image(valid, outputs["valid"])
        if common_gland is not None:
            atomic_write_image(common_gland, outputs["gland"])
        if common_zonal is not None:
            atomic_write_image(common_zonal, outputs["zonal"])
        atomic_write_transform(adc_transform, outputs["adc_transform"])
        atomic_write_transform(hbv_transform, outputs["hbv_transform"])

        result = {
            **base,
            "success": True,
            "common_size": ";".join(str(value) for value in reference.GetSize()),
            "common_spacing_mm": ";".join(f"{value:.10g}" for value in reference.GetSpacing()),
            "common_origin": ";".join(f"{value:.10g}" for value in reference.GetOrigin()),
            "common_direction": ";".join(f"{value:.10g}" for value in reference.GetDirection()),
            "exact_geometry_all_outputs": all(
                geometry_exact(reference, image)
                for image in [common_t2w, common_adc, common_hbv, common_lesion, valid]
            ),
            "common_lesion_voxel_count": lesion_voxels,
            "common_lesion_covered_voxel_count": covered_voxels,
            "lesion_inside_multimodal_fov_fraction": coverage,
            "output_finite_t2w": bool(np.isfinite(sitk.GetArrayViewFromImage(common_t2w)).all()),
            "output_finite_adc": bool(np.isfinite(sitk.GetArrayViewFromImage(common_adc)).all()),
            "output_finite_hbv": bool(np.isfinite(sitk.GetArrayViewFromImage(common_hbv)).all()),
            **prefixed("adc", adc_metrics),
            **prefixed("hbv", hbv_metrics),
            **prefixed("adc", transform_details(adc_transform)),
            **prefixed("hbv", transform_details(hbv_transform)),
            **{f"output_{name}_path": relative(path) for name, path in outputs.items()},
        }
        atomic_json(result, marker)
        return result
    except Exception as exc:
        return {**base, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = pd.read_csv(args.case_manifest)
    flags = pd.read_csv(args.phase2_flags)
    reviews = pd.read_csv(args.phase2_reviews)
    cases = select_eligible_cases(manifest, flags, reviews, config)
    if args.case_id:
        requested = set(args.case_id)
        cases = cases.loc[cases["case_id"].isin(requested)]
        missing = requested - set(cases["case_id"])
        if missing:
            raise ValueError(f"Requested cases are not phase-3 eligible: {sorted(missing)}")
    if args.limit is not None:
        cases = cases.head(max(0, int(args.limit)))
    scope = {
        "registration_protocol_id": config["registration_protocol"]["id"],
        "config_sha256": sha256_file(args.config),
        "selected_case_count": int(len(cases)),
        "development_case_count": int(cases["split_role"].eq("development").sum()),
        "external_case_count": int(cases["protocol_role"].eq("external_technical").sum()),
        "locked_test_case_count": int(cases["split_role"].eq("locked_test").sum()),
        "outcomes_used": False,
    }
    if args.dry_run:
        print(json.dumps(scope, indent=2, ensure_ascii=False))
        return
    records = cases.to_dict(orient="records")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [
            executor.submit(
                process_case,
                record,
                config,
                str(args.data_root),
                str(args.output_dir),
                bool(args.overwrite),
            )
            for record in records
        ]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Phase-3 registration"):
            results.append(future.result())
    frame = pd.DataFrame.from_records(results).sort_values("case_id").reset_index(drop=True)
    atomic_csv(frame, args.output_dir / "registration_metrics.csv")
    summary = {
        **scope,
        "success_count": int(bool_series(frame["success"]).sum()),
        "failure_count": int((~bool_series(frame["success"])).sum()),
        "registration_metrics_sha256": sha256_file(args.output_dir / "registration_metrics.csv"),
    }
    atomic_json(summary, args.output_dir / "registration_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["failure_count"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
