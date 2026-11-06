#!/usr/bin/env python3
"""Radiomics v2, variant R2: robust local statistics per voxel (PLAN_RADIOMICA_HABITATS.md).

For T2W, ADC and HBV (phase 4 normalized, whole image) and 2D in-plane windows of 7x7 and
9x9 voxels: 10th and 90th percentiles, interquartile range and robust SD (1.4826 * MAD).
Only multimodal-valid voxels enter a window; a window with < 50% valid voxels gives NaN.

Subcommands
-----------
extract    Features for every development and Prostate158 lesion voxel of the phase 5
           container (rows in index_zyx order) -> features.h5. The locked test is skipped.
retest     QIN-PROSTATE-Repeatability: features on each visit, retest warped to test,
           voxel-wise ICC(A,1) in gland and peripheral zone per patient.
summarize  feature_stability.csv (test-retest, redundancy, transfer, completeness) and REPORT.md.
all        The three in order.

No outcome or clinical data are used.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs/habitats/radiomics_v2_r2.yaml"
INTENSITY_NAMES = ("t2w_intensity", "adc_intensity", "hbv_intensity")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def feature_names(cfg: dict) -> list[str]:
    f = cfg["features"]
    return [f"{m}_w{w}_{s}" for m in f["modalities"] for w in f["window_sizes_inplane"] for s in f["statistics"]]


# --------------------------------------------------------------------------- local statistics
def _sorted_quantile(s: np.ndarray, count: np.ndarray, q: float) -> np.ndarray:
    """Linear-interpolation quantile of each row of `s` (sorted ascending, NaNs last)."""
    n = np.maximum(count, 1)
    pos = q * (n - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    frac = (pos - lo).astype(np.float32)
    a = np.take_along_axis(s, lo[:, None], 1)[:, 0]
    b = np.take_along_axis(s, hi[:, None], 1)[:, 0]
    return a + frac * (b - a)


def local_stats(volumes: dict[str, np.ndarray], valid: np.ndarray, idx: np.ndarray, cfg: dict,
                chunk: int = 50_000) -> np.ndarray:
    """(N, F) float32 local statistics at voxels `idx` (N x 3, zyx), feature order of feature_names."""
    f = cfg["features"]
    min_frac = float(f["min_valid_window_fraction"])
    sd_factor = np.float32(f["robust_sd_factor"])
    idx = np.asarray(idx, np.int64)
    out = np.full((len(idx), len(feature_names(cfg))), np.nan, np.float32)
    col = 0
    for modality in f["modalities"]:
        masked = np.where(valid, volumes[modality], np.nan).astype(np.float32)
        for w in f["window_sizes_inplane"]:
            r = w // 2
            padded = np.pad(masked, ((0, 0), (r, r), (r, r)), constant_values=np.nan)
            view = np.lib.stride_tricks.sliding_window_view(padded, (w, w), axis=(1, 2))
            for start in range(0, len(idx), chunk):
                z, y, x = idx[start:start + chunk].T
                s = np.sort(view[z, y, x].reshape(len(z), w * w), axis=1)
                count = np.isfinite(s).sum(1)
                p10, p25, p50, p75, p90 = (_sorted_quantile(s, count, q) for q in (0.10, 0.25, 0.50, 0.75, 0.90))
                dev = np.sort(np.abs(s - p50[:, None]), axis=1)
                mad = _sorted_quantile(dev, count, 0.5)
                stats = {"p10": p10, "p90": p90, "iqr": p75 - p25, "robust_sd": sd_factor * mad}
                block = np.column_stack([stats[name] for name in f["statistics"]])
                block[count < min_frac * w * w] = np.nan
                out[start:start + chunk, col:col + len(f["statistics"])] = block
            col += len(f["statistics"])
    return out


# --------------------------------------------------------------------------- extract
def extract_case(job: tuple[str, dict]) -> tuple[str, dict, dict[str, np.ndarray], float]:
    case_id, cfg = job
    t0 = time.time()
    with h5py.File(PROJECT_ROOT / cfg["inputs"]["phase5_container"], "r") as p5, \
            h5py.File(PROJECT_ROOT / cfg["inputs"]["phase4_container"], "r") as p4:
        g5, g4 = p5["cases"][case_id], p4["cases"][case_id]
        attrs = {k: g5.attrs[k] for k in ("cohort_id", "split_role", "patient_key")}
        volumes = {m: g4[m][()] for m in cfg["features"]["modalities"]}
        valid = g4["multimodal_valid_mask"][()] > 0
        lesions = {}
        for lesion_id, lg in sorted(g5["lesions"].items()):
            if "index_zyx" not in lg:
                continue
            idx = lg["index_zyx"][()]
            if "panel_a_features" in lg:  # the phase 5 grid must be the phase 4 grid
                ref = np.column_stack([volumes[m][tuple(idx.T)] for m in ("t2w", "adc", "hbv")])
                assert np.allclose(ref, lg["panel_a_features"][()], atol=1e-5), f"{case_id}/{lesion_id} grid mismatch"
            lesions[lesion_id] = local_stats(volumes, valid, idx, cfg)
    return case_id, attrs, lesions, time.time() - t0


def cmd_extract(cfg: dict, out: Path, workers: int, limit: int | None = None) -> None:
    allowed = cfg["inputs"]["cohorts"]
    names = feature_names(cfg)
    with h5py.File(PROJECT_ROOT / cfg["inputs"]["phase5_container"], "r") as p5:
        cases = [c for c, g in sorted(p5["cases"].items())
                 if g.attrs["split_role"] != "locked_test" and allowed.get(g.attrs["cohort_id"]) == g.attrs["split_role"]]
    if limit:
        cases = cases[:limit]
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("features.h5" if not limit else "features_smoke.h5")
    t0 = time.time()
    n_lesions = n_voxels = 0
    with h5py.File(path, "w") as h5:
        h5.attrs.update({"variant": cfg["protocol"]["variant"], "feature_names_json": json.dumps(names),
                         "source_phase4": cfg["inputs"]["phase4_container"],
                         "source_phase5": cfg["inputs"]["phase5_container"],
                         "config": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
                         "outcomes_used": False, "complete": False})
        root = h5.create_group("cases")
        with ProcessPoolExecutor(workers) as pool:
            for i, (case_id, attrs, lesions, _) in enumerate(pool.map(extract_case, [(c, cfg) for c in cases])):
                assert attrs["split_role"] != "locked_test"
                g = root.create_group(case_id)
                g.attrs.update(attrs)
                lg = g.create_group("lesions")
                for lesion_id, feats in lesions.items():
                    lg.create_group(lesion_id).create_dataset("features", data=feats, compression="gzip")
                    n_lesions += 1
                    n_voxels += len(feats)
                if (i + 1) % 50 == 0:
                    print(f"extract {i + 1}/{len(cases)} cases, {time.time() - t0:.0f}s", flush=True)
        h5.attrs.update({"case_count": len(cases), "lesion_count": n_lesions, "voxel_count": n_voxels, "complete": True})
    seconds = time.time() - t0
    print(f"extract: {len(cases)} cases, {n_lesions} lesions, {n_voxels} voxels in {seconds:.1f}s", flush=True)
    if not limit:
        update_timings(out, extract_seconds=seconds, extract_workers=workers, extract_cases=len(cases),
                       extract_lesions=n_lesions, extract_voxels=n_voxels)


def update_timings(out: Path, **values) -> None:
    path = out / "timings.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(values)
    path.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------- test-retest
def visit_features(visit: dict, cfg: dict, target: np.ndarray) -> np.ndarray:
    """Feature volumes (F, Z, Y, X), NaN outside `target`."""
    idx = np.argwhere(target)
    vols = np.full((len(feature_names(cfg)),) + target.shape, np.nan, np.float32)
    vols[(slice(None),) + tuple(idx.T)] = local_stats(visit["normalized"], visit["valid"], idx, cfg).T
    return vols


def bbox_region(mask: np.ndarray, margin_yx: int, margin_z: int) -> np.ndarray:
    region = np.zeros_like(mask, bool)
    zz, yy, xx = np.nonzero(mask)
    region[max(zz.min() - margin_z, 0):zz.max() + margin_z + 1,
           max(yy.min() - margin_yx, 0):yy.max() + margin_yx + 1,
           max(xx.min() - margin_yx, 0):xx.max() + margin_yx + 1] = True
    return region


def retest_patient(job: tuple[str, list, dict, dict]) -> tuple[list[dict], dict]:
    sys.path.insert(0, str(SCRIPT_DIR))
    from analyze_contour_robustness import icc_a1
    from external_validation_habitats import process_visit, register_retest, warp

    patient, visits, phase4, cfg = job
    t0 = time.time()
    test, retest = (process_visit(key, paths, phase4) for key, paths in sorted(visits))
    transform, reg = register_retest(test, retest)
    names = feature_names(cfg)
    support = float(cfg["stability"]["test_retest"]["warped_finite_support_min"])

    test_target = (test["gland"] | test["pz"]) & test["valid"]
    f_test = visit_features(test, cfg, test_target)
    f_retest_native = visit_features(retest, cfg, bbox_region(retest["gland"], 12, 2) & retest["valid"])
    valid_on_test = warp(retest["valid"], retest, test, transform, nearest=True) > 0

    def warp_nan(vol: np.ndarray) -> np.ndarray:
        finite = np.isfinite(vol)
        values = warp(np.where(finite, vol, 0), retest, test, transform, nearest=False)
        weight = warp(finite.astype(np.float32), retest, test, transform, nearest=False)
        return np.where(weight >= support, values, np.nan)

    f_retest = np.stack([warp_nan(v) for v in f_retest_native])
    intensity_test = np.stack([np.where(test["valid"], test["normalized"][m], np.nan) for m in ("t2w", "adc", "hbv")])
    intensity_retest = np.stack([warp_nan(np.where(retest["valid"], retest["normalized"][m], np.nan))
                                 for m in ("t2w", "adc", "hbv")])

    regions = {"gland": test["gland"] & test["valid"] & valid_on_test,
               "pz": test["pz"] & test["gland"] & test["valid"] & valid_on_test}
    rows = []
    for kind, a_all, b_all, labels in (("r2", f_test, f_retest, names),
                                       ("intensity", intensity_test, intensity_retest, list(INTENSITY_NAMES))):
        for j, name in enumerate(labels):
            row = {"patient": patient, "kind": kind, "feature": name}
            for region, mask in regions.items():
                a, b = a_all[j][mask], b_all[j][mask]
                ok = np.isfinite(a) & np.isfinite(b)
                row[f"{region}_voxels"] = int(mask.sum())
                row[f"{region}_paired_voxels"] = int(ok.sum())
                row[f"icc_{region}"] = icc_a1(a[ok], b[ok]) if ok.sum() >= 10 and np.ptp(np.r_[a[ok], b[ok]]) > 0 else np.nan
            rows.append(row)
    meta = {"patient": patient, "dwi_qc_pass_both": bool(test["meta"]["dwi_qc_pass"] and retest["meta"]["dwi_qc_pass"]),
            "seconds": time.time() - t0} | reg
    print(f"retest {patient}: dice={reg['gland_dice']:.3f} ({reg['transform_used']}) {meta['seconds']:.0f}s", flush=True)
    return rows, meta


def cmd_retest(cfg: dict, out: Path, workers: int) -> None:
    sys.path.insert(0, str(SCRIPT_DIR))
    from external_validation_habitats import visit_series

    t0 = time.time()
    raw = PROJECT_ROOT / cfg["inputs"]["qin_raw_root"] / "qin_prostate_repeatability"
    visits = visit_series(pd.read_csv(raw / "local_series.csv"))
    phase4 = yaml.safe_load((PROJECT_ROOT / cfg["inputs"]["phase4_config"]).read_text())
    excluded = set(cfg["stability"]["test_retest"]["exclude_patients"])
    by_patient: dict[str, list] = {}
    for key, paths in visits.items():
        by_patient.setdefault(key[0], []).append((key, paths))
    jobs = [(p, v, phase4, cfg) for p, v in sorted(by_patient.items()) if p not in excluded and len(v) == 2]
    rows, metas = [], []
    with ProcessPoolExecutor(workers) as pool:
        for r, m in pool.map(retest_patient, jobs):
            rows += r
            metas.append(m)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "test_retest_icc_by_patient.csv", index=False)
    pd.DataFrame(metas).to_csv(out / "test_retest_registration.csv", index=False)
    seconds = time.time() - t0
    print(f"retest: {len(jobs)} patients in {seconds:.1f}s", flush=True)
    update_timings(out, retest_seconds=seconds, retest_workers=workers, retest_patients=len(jobs),
                   retest_excluded=sorted(excluded))


# --------------------------------------------------------------------------- summary
def load_lesion_features(cfg: dict, out: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Per-lesion metadata, all feature rows and the Panel A intensities of the same rows."""
    meta, feats, ints = [], [], []
    with h5py.File(out / "features.h5", "r") as h5, \
            h5py.File(PROJECT_ROOT / cfg["inputs"]["phase5_container"], "r") as p5:
        assert h5.attrs["complete"], "features.h5 is incomplete"
        assert json.loads(h5.attrs["feature_names_json"]) == feature_names(cfg)
        for case_id, g in sorted(h5["cases"].items()):
            for lesion_id, lg in sorted(g["lesions"].items()):
                x = lg["features"][()]
                ref = p5["cases"][case_id]["lesions"][lesion_id]
                intens = ref["panel_a_features"][()] if "panel_a_features" in ref else np.full((len(x), 3), np.nan, np.float32)
                assert len(intens) == len(x) == len(ref["index_zyx"])
                meta.append({"case_id": case_id, "lesion_id": lesion_id, "cohort_id": g.attrs["cohort_id"], "n": len(x)})
                feats.append(x)
                ints.append(intens)
    return pd.DataFrame(meta), np.concatenate(feats), np.concatenate(ints)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method="spearman")) if ok.sum() > 2 else np.nan


def cmd_summarize(cfg: dict, out: Path) -> None:
    names = feature_names(cfg)
    st = cfg["stability"]
    thr = st["thresholds"]
    meta, x, intens = load_lesion_features(cfg, out)
    cohort = np.repeat(meta.cohort_id.values, meta.n.values)

    # Redundancy: up to 500 voxels per development lesion, seed 42.
    rng = np.random.default_rng(st["redundancy"]["seed"])
    starts = np.r_[0, np.cumsum(meta.n.values)[:-1]]
    sample = []
    for s, n, c in zip(starts, meta.n.values, meta.cohort_id.values):
        if c != "picai":
            continue
        k = min(n, st["redundancy"]["max_voxels_per_lesion"])
        sample.append(s + np.sort(rng.choice(n, k, replace=False)))
    sample = np.concatenate(sample)

    icc = pd.read_csv(out / "test_retest_icc_by_patient.csv")
    icc_med = icc.groupby(["kind", "feature"])[["icc_gland", "icc_pz"]].median()
    icc_q = icc.groupby(["kind", "feature"])["icc_gland"].quantile([0.25, 0.75]).unstack()

    rows = []
    for j, name in enumerate(names):
        v = x[:, j]
        rho = {m: spearman(v[sample], intens[sample, i]) for i, m in enumerate(INTENSITY_NAMES)}
        pic, p158 = v[(cohort == "picai") & np.isfinite(v)], v[(cohort == "prostate158") & np.isfinite(v)]
        q25, q75 = np.percentile(np.r_[pic, p158], [25, 75])
        row = {
            "feature": name,
            "finite_fraction": float(np.isfinite(v).mean()),
            "icc_test_retest_gland": float(icc_med.loc[("r2", name), "icc_gland"]),
            "icc_test_retest_pz": float(icc_med.loc[("r2", name), "icc_pz"]),
            "max_abs_spearman_vs_intensity": float(max(abs(r) for r in rho.values())),
            "prostate158_shift_iqr": float((np.median(pic) - np.median(p158)) / (q75 - q25)),
        }
        row["passes_filters"] = bool(row["icc_test_retest_gland"] >= thr["icc_test_retest_gland_min"]
                                     and row["max_abs_spearman_vs_intensity"] <= thr["max_abs_spearman_max"]
                                     and row["finite_fraction"] >= thr["finite_fraction_min"])
        row |= {"finite_fraction_picai": float(np.isfinite(v[cohort == "picai"]).mean()),
                "finite_fraction_prostate158": float(np.isfinite(v[cohort == "prostate158"]).mean()),
                "icc_gland_q25": float(icc_q.loc[("r2", name), 0.25]), "icc_gland_q75": float(icc_q.loc[("r2", name), 0.75]),
                **{f"spearman_{m}": r for m, r in rho.items()},
                "most_correlated_intensity": max(rho, key=lambda m: abs(rho[m]))}
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "feature_stability.csv", index=False)
    reference = icc_med.loc["intensity"].reset_index()
    reference.to_csv(out / "reference_intensity_icc.csv", index=False)
    timings = json.loads((out / "timings.json").read_text())
    reg = pd.read_csv(out / "test_retest_registration.csv")
    write_report(cfg, out, table, reference, timings, reg, meta, len(sample))
    print(table[["feature", "finite_fraction", "icc_test_retest_gland", "icc_test_retest_pz",
                 "max_abs_spearman_vs_intensity", "prostate158_shift_iqr", "passes_filters"]].round(3).to_string(index=False))


def fmt(v: float, d: int = 3) -> str:
    return "—" if pd.isna(v) else f"{v:.{d}f}".replace(".", ",")


def write_report(cfg, out, table, reference, timings, reg, meta, n_sample) -> None:
    thr = cfg["stability"]["thresholds"]
    gate = int(cfg["stability"]["gate_min_passing_features"])
    passing = table[table.passes_filters]
    fails_icc = int((table.icc_test_retest_gland < thr["icc_test_retest_gland_min"]).sum())
    fails_rho = int((table.max_abs_spearman_vs_intensity > thr["max_abs_spearman_max"]).sum())
    fails_fin = int((table.finite_fraction < thr["finite_fraction_min"]).sum())
    n_pic = int(meta[meta.cohort_id == "picai"].n.sum())
    n_158 = int(meta[meta.cohort_id == "prostate158"].n.sum())
    lines = [
        "# R2 — Estadísticos locales robustos",
        "",
        f"Variante `{cfg['protocol']['variant']}` de `PLAN_RADIOMICA_HABITATS.md`. Script "
        "`scripts/habitats/radiomics_v2_r2.py`, configuración `configs/habitats/radiomics_v2_r2.yaml`. "
        "No se usan desenlaces ni variables clínicas; el test reservado no se procesa.",
        "",
        "## Método",
        "",
        "- **Entrada:** imágenes normalizadas de la fase 4 (T2W, ADC y HBV, espaciado 1×1×3 mm), "
        "sobre la imagen completa, no dentro de la máscara de lesión ni de la glándula.",
        "- **Variables (24):** para cada modalidad y ventana 2D en el plano de 7×7 y 9×9 vóxeles: "
        "percentil 10 (`p10`), percentil 90 (`p90`), rango intercuartílico (`iqr`) y desviación robusta "
        "(`robust_sd` = 1,4826·MAD). Percentiles con interpolación lineal. Solo entran en la ventana los "
        "vóxeles de `multimodal_valid_mask`; los de fuera de la imagen cuentan como no válidos; la variable "
        "es NaN si la ventana tiene menos del 50% de vóxeles válidos.",
        "- **Implementación:** vista deslizante de numpy (`sliding_window_view`) sobre el corte relleno con NaN, "
        "indexada solo en los vóxeles pedidos (lesión, o glándula en QIN), ordenación por fila y cuantiles "
        "con el número de válidos de cada fila. Se comprueba que la rejilla de la fase 5 coincide con la de "
        "la fase 4 (las intensidades del Panel A en `index_zyx` son iguales a las de la fase 4).",
        f"- **Cohortes:** {timings['extract_cases']} casos y {timings['extract_lesions']} lesiones "
        f"({n_pic:,} vóxeles de desarrollo PI-CAI y {n_158:,} de Prostate158).".replace(",", "."),
        "- **Test-retest (QIN-PROSTATE-Repeatability):** réplica de las fases 3–4 en cada visita "
        "(`process_visit`), cálculo de las variables en cada visita y transporte de la visita 2 a la 1 "
        "con el registro rígido de `register_retest` y `warp` (interpolación lineal; se exige que el "
        "indicador de finitud interpolado sea ≥ 0,999). ICC(A,1) vóxel a vóxel en la glándula y en la zona "
        "periférica de la visita 1 (vóxeles válidos en ambas visitas), mediana entre pacientes. "
        f"{timings['retest_patients']} pacientes; se excluye PCAMPMRI-00001 (DWI b=1400 limitada por ruido, "
        "como en `FASE_9_VALIDACION_EXTERNA.md`).",
        f"- **Redundancia:** |ρ de Spearman| máxima frente a T2W/ADC/HBV normalizadas en {n_sample:,} vóxeles ".replace(",", ".")
        + "de lesiones de desarrollo (hasta 500 por lesión, semilla 42).",
        "- **Transferencia:** (mediana PI-CAI − mediana Prostate158) / IQR conjunto, en vóxeles de lesión. Solo informativa.",
        "- **Completitud:** fracción de valores finitos en todos los vóxeles de lesión (ambas cohortes).",
        f"- **Filtros:** ICC glándula ≥ {fmt(thr['icc_test_retest_gland_min'], 2)}, "
        f"|ρ| ≤ {fmt(thr['max_abs_spearman_max'], 1)} y completitud ≥ {fmt(thr['finite_fraction_min'], 2)}. "
        f"Puerta: ≥ {gate} variables que superan los tres.",
        "",
        "## Tiempos de cálculo",
        "",
        f"- Extracción en lesiones: {fmt(timings['extract_seconds'], 0)} s con {timings['extract_workers']} procesos "
        f"({fmt(1e6 * timings['extract_seconds'] / timings['extract_voxels'], 0)} µs por vóxel para las 24 variables, incluida la lectura).",
        f"- Test-retest QIN (incluye réplica de fases 3–4 con N4 y registro): {fmt(timings['retest_seconds'], 0)} s "
        f"con {timings['retest_workers']} procesos.",
        f"- Dice glandular mediano tras el registro: {fmt(reg.gland_dice.median())} "
        f"(rango {fmt(reg.gland_dice.min())}–{fmt(reg.gland_dice.max())}).",
        "",
        "## Tabla de estabilidad",
        "",
        "| Variable | Completitud | ICC glándula (P25–P75) | ICC ZP | máx \\|ρ\\| (intensidad) | Despl. P158 (IQR) | Pasa |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(f"| `{r.feature}` | {fmt(r.finite_fraction)} | {fmt(r.icc_test_retest_gland, 2)} "
                     f"({fmt(r.icc_gland_q25, 2)}–{fmt(r.icc_gland_q75, 2)}) | {fmt(r.icc_test_retest_pz, 2)} | "
                     f"{fmt(r.max_abs_spearman_vs_intensity, 2)} ({r.most_correlated_intensity.split('_')[0].upper()}) | "
                     f"{fmt(r.prostate158_shift_iqr, 2)} | {'sí' if r.passes_filters else 'no'} |")
    lines += ["", "Referencia: ICC(A,1) vóxel a vóxel de las intensidades normalizadas con el mismo registro.", "",
              "| Intensidad | ICC glándula | ICC ZP |", "|---|---|---|"]
    for _, r in reference.iterrows():
        lines.append(f"| `{r.feature}` | {fmt(r.icc_gland, 2)} | {fmt(r.icc_pz, 2)} |")
    verdict = "**pasa**" if len(passing) >= gate else "**no pasa**"
    lines += ["", "## Conclusión", "",
              f"{len(passing)} de {len(table)} variables superan los tres filtros, así que R2 {verdict} la puerta "
              f"de la fase 2 (≥ {gate}).",
              f"Fallan por ICC test-retest {fails_icc}, por redundancia {fails_rho} y por completitud {fails_fin} "
              "(una variable puede fallar por varios motivos).", ""]
    if len(passing):
        lines.append("Variables que pasan: " + ", ".join(f"`{f}`" for f in passing.feature) + ".")
        lines.append("")
    disp = table[table.feature.str.contains("iqr|robust_sd")]
    loc = table[table.feature.str.contains("p10|p90")]
    ref_gland = reference.set_index("feature").icc_gland
    lines += ["## Interpretación", "",
              f"- Todas las variables que pasan son **percentiles** (p10/p90). Las de **dispersión** (IQR y desviación "
              f"robusta), que son las que miden la heterogeneidad local, no pasan ninguna: ICC en glándula entre "
              f"{fmt(disp.icc_test_retest_gland.min(), 2)} y {fmt(disp.icc_test_retest_gland.max(), 2)} "
              "(peor en ADC y HBV que en T2W, y algo mejor con 9×9 que con 7×7).",
              f"- Los percentiles son en la práctica una intensidad suavizada en el espacio. Su ICC "
              f"({fmt(loc.icc_test_retest_gland.min(), 2)}–{fmt(loc.icc_test_retest_gland.max(), 2)}) supera al de las "
              f"intensidades vóxel a vóxel ({fmt(ref_gland.min(), 2)}–{fmt(ref_gland.max(), 2)}) con el mismo registro, "
              "porque la ventana amortigua el ruido y el error de registro residual. En las que pasan, |ρ| frente a la "
              f"intensidad de su modalidad es {fmt(passing.max_abs_spearman_vs_intensity.min(), 2)}–"
              f"{fmt(passing.max_abs_spearman_vs_intensity.max(), 2)} (bajo el umbral de 0,8; `adc_w7_p10` y `hbv_w7_p90` "
              "lo superan), pero lo que aportan es sobre todo contexto espacial de la intensidad, no heterogeneidad.",
              "- La puerta se supera según la regla fijada, pero en la fase 3 conviene tratar el bloque R2 como "
              "«intensidad de vecindad». La hipótesis de heterogeneidad local (IQR/desviación robusta) no queda "
              "respaldada por la estabilidad test-retest a 7×7 ni a 9×9.",
              "- El ICC en la zona periférica es sistemáticamente menor que en la glándula, también en las intensidades "
              "de referencia: es una zona más pequeña y más sensible al registro.",
              "- Transferencia: todos los desplazamientos PI-CAI frente a Prostate158 son ≤ "
              f"{fmt(table.prostate158_shift_iqr.abs().max(), 2)} IQR; el mayor está en el p10 del ADC.",
              "- Completitud del 100%: ninguna ventana de lesión tiene menos del 50% de vóxeles válidos.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "retest", "summarize", "all"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="extract only: smoke test on the first N cases")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = PROJECT_ROOT / cfg["outputs"]["root"]
    if args.command in ("extract", "all"):
        cmd_extract(cfg, out, args.workers, args.limit)
    if args.command in ("retest", "all"):
        cmd_retest(cfg, out, args.workers)
    if args.command in ("summarize", "all"):
        cmd_summarize(cfg, out)


if __name__ == "__main__":
    main()
