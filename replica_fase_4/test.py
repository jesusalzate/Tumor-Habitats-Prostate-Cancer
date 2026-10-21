"""
TEST DE REPLICACIÓN — FASE 4

T2W:
    1. Construcción de ROI estadístico
    2. Construcción de máscara de aplicación
    3. Validación geométrica
    4. N4 bias correction
    5. Clipping 0.5–99.5
    6. Robust z-score
    7. Validación numérica de la salida final

Este archivo NO implementa las operaciones de procesamiento.
Utiliza las funciones reutilizables del paquete preprocess/.

Importante:
    - normalization_roi = whole_gland & multimodal_valid
    - application_mask  = multimodal_valid
    - N4 utiliza whole_gland_mask
"""

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from preprocess.roi import build_normalization_roi
from preprocess.n4 import n4_bias_correction
from preprocess.clipping import clip_intensity
from preprocess.normalization import robust_zscore


# ============================================================
# CONFIGURACIÓN
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MANIFEST_PATH = (
    PROJECT_ROOT
    / "replica_fase_4"
    / "phase3_case_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "replica_fase_4"
    / "tmp_test"
)

RANDOM_SEED = 42
N_PATIENTS = 10

LOWER_PERCENTILE = 0.5
UPPER_PERCENTILE = 99.5

N4_SHRINK_FACTOR = 4
N4_ITERATIONS = (50, 50, 30, 20)


# ============================================================
# UTILIDADES
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_image(project_root, relative_path):
    path = project_root / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el archivo:\n{path}"
        )

    return sitk.ReadImage(str(path))


def binary_array(image):
    """
    Convierte una máscara SimpleITK a boolean NumPy.
    """
    return (
        np.asarray(
            sitk.GetArrayFromImage(image)
        )
        > 0
    )


def save_image(image, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    sitk.WriteImage(
        image,
        str(path),
        useCompression=True,
    )


# ============================================================
# SELECCIÓN DE CASOS
# ============================================================

def select_test_cases():
    """
    Selecciona N casos reproduciblemente.
    """

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"No existe el manifest:\n{MANIFEST_PATH}"
        )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    require(
        "case_id" in manifest.columns,
        "El manifest no contiene case_id.",
    )

    require(
        len(manifest) >= N_PATIENTS,
        f"El manifest contiene solamente "
        f"{len(manifest)} casos.",
    )

    selected = (
        manifest
        .sample(
            n=N_PATIENTS,
            random_state=RANDOM_SEED,
        )
        .sort_values("case_id")
        .reset_index(drop=True)
    )

    return selected


# ============================================================
# PASO 1 — CONSTRUCCIÓN DE MÁSCARAS
# ============================================================

def build_masks(selected_df):
    """
    Construye:

        normalization_roi:
            whole_gland & multimodal_valid

        application_mask:
            multimodal_valid
    """

    roi_images = {}
    roi_arrays = {}

    valid_arrays = {}
    gland_arrays = {}

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        gland = read_image(
            PROJECT_ROOT,
            row["gland_path"],
        )

        valid = read_image(
            PROJECT_ROOT,
            row["valid_path"],
        )

        gland_array = binary_array(
            gland
        )

        valid_array = binary_array(
            valid
        )

        # ----------------------------------------------------
        # ROI estadístico
        # ----------------------------------------------------

        roi = build_normalization_roi(
            whole_gland_mask=gland,
            multimodal_valid_mask=valid,
        )

        normalization_roi = binary_array(
            roi
        )

        require(
            normalization_roi.any(),
            f"{case_id}: "
            "el ROI de normalización está vacío.",
        )

        require(
            valid_array.any(),
            f"{case_id}: "
            "multimodal_valid_mask está vacío.",
        )

        roi_images[case_id] = roi
        roi_arrays[case_id] = normalization_roi

        valid_arrays[case_id] = valid_array
        gland_arrays[case_id] = gland_array

    return (
        roi_images,
        roi_arrays,
        valid_arrays,
        gland_arrays,
    )


# ============================================================
# PASO 2 — VALIDACIÓN GEOMÉTRICA
# ============================================================

def same_geometry(first, second):
    return (
        first.GetSize()
        == second.GetSize()
        and np.allclose(
            first.GetSpacing(),
            second.GetSpacing(),
            atol=1e-6,
            rtol=0,
        )
        and np.allclose(
            first.GetOrigin(),
            second.GetOrigin(),
            atol=1e-6,
            rtol=0,
        )
        and np.allclose(
            first.GetDirection(),
            second.GetDirection(),
            atol=1e-6,
            rtol=0,
        )
    )


def test_geometry(selected_df):
    """
    Comprueba geometría entre las entradas de cada caso.
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "VALIDACIÓN GEOMÉTRICA"
    )

    print(
        "=" * 60
    )

    all_passed = True

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        t2w = read_image(
            PROJECT_ROOT,
            row["t2w_path"],
        )

        adc = read_image(
            PROJECT_ROOT,
            row["adc_path"],
        )

        hbv = read_image(
            PROJECT_ROOT,
            row["hbv_path"],
        )

        lesion = read_image(
            PROJECT_ROOT,
            row["lesion_path"],
        )

        gland = read_image(
            PROJECT_ROOT,
            row["gland_path"],
        )

        valid = read_image(
            PROJECT_ROOT,
            row["valid_path"],
        )

        images = [
            adc,
            hbv,
            lesion,
            gland,
            valid,
        ]

        case_ok = all(
            same_geometry(
                t2w,
                image,
            )
            for image in images
        )

        if not case_ok:
            all_passed = False

        print(
            f"{case_id}: "
            f"{'PASS' if case_ok else 'FAIL'}"
        )

    if not all_passed:
        raise RuntimeError(
            "La validación geométrica falló."
        )

    print(
        "\n✓ GEOMETRÍA: TODOS LOS CASOS PASS"
    )


# ============================================================
# PASO 3A — N4 T2W
# ============================================================

def test_t2w_n4(
    selected_df,
):
    """
    Ejecuta N4 sobre T2W.

    N4 utiliza:

        whole_gland_mask

    y NO:

        multimodal_valid_mask
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "PASO 3A — T2W N4"
    )

    print(
        "=" * 60
    )

    output_dir = (
        OUTPUT_DIR
        / "t2w_n4"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    corrected_images = {}

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        t2w = read_image(
            PROJECT_ROOT,
            row["t2w_path"],
        )

        gland = read_image(
            PROJECT_ROOT,
            row["gland_path"],
        )

        print(
            f"\nCaso: {case_id}"
        )

        corrected = n4_bias_correction(
            image=t2w,
            roi=gland,
            shrink_factor=N4_SHRINK_FACTOR,
            iterations=N4_ITERATIONS,
        )

        require(
            same_geometry(
                t2w,
                corrected,
            ),
            f"{case_id}: "
            "N4 modificó la geometría.",
        )

        output_path = (
            output_dir
            / f"{case_id}_t2w_n4.nii.gz"
        )

        save_image(
            corrected,
            output_path,
        )

        corrected_images[
            case_id
        ] = corrected

        print(
            f"Salida: {output_path}"
        )

    return corrected_images


# ============================================================
# PASO 3B — CLIPPING
# ============================================================

def test_t2w_clipping(
    selected_df,
    t2w_n4_images,
    roi_arrays,
    valid_arrays,
):
    """
    Calcula los percentiles exclusivamente sobre:

        normalization_roi
            = gland & valid

    y aplica clipping sobre:

        application_mask
            = valid
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "PASO 3B — T2W CLIPPING"
    )

    print(
        "=" * 60
    )

    output_dir = (
        OUTPUT_DIR
        / "t2w_clipped"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    clipped_images = {}

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        clipped, p05, p995 = clip_intensity(
            image=t2w_n4_images[case_id],
            normalization_roi=roi_arrays[case_id],
            application_mask=valid_arrays[case_id],
            lower_percentile=LOWER_PERCENTILE,
            upper_percentile=UPPER_PERCENTILE,
        )

        output_path = (
            output_dir
            / f"{case_id}_t2w_clipped.nii.gz"
        )

        save_image(
            clipped,
            output_path,
        )

        clipped_images[
            case_id
        ] = clipped

        print(
            f"\nCaso: {case_id}"
        )

        print(
            f"P0.5:  {p05:.8f}"
        )

        print(
            f"P99.5: {p995:.8f}"
        )

    return clipped_images


# ============================================================
# PASO 3C — ROBUST Z-SCORE
# ============================================================

def test_t2w_robust_zscore(
    selected_df,
    t2w_clipped_images,
    roi_arrays,
    valid_arrays,
):
    """
    Calcula las estadísticas robustas sobre:

        normalization_roi

    y aplica la normalización sobre:

        application_mask
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "PASO 3C — T2W ROBUST Z-SCORE"
    )

    print(
        "=" * 60
    )

    output_dir = (
        OUTPUT_DIR
        / "t2w_normalized"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized_images = {}

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        (
            normalized,
            median,
            mad,
            scale,
            scale_method,
        ) = robust_zscore(
            image=t2w_clipped_images[case_id],
            normalization_roi=roi_arrays[case_id],
            application_mask=valid_arrays[case_id],
        )

        output_path = (
            output_dir
            / f"{case_id}_t2w_normalized.nii.gz"
        )

        save_image(
            normalized,
            output_path,
        )

        normalized_images[
            case_id
        ] = normalized

        print(
            f"\nCaso: {case_id}"
        )

        print(
            f"Mediana:          {median:.8f}"
        )

        print(
            f"MAD:              {mad:.8f}"
        )

        print(
            f"Escala robusta:    {scale:.8f}"
        )

        print(
            f"Método:            {scale_method}"
        )

    return normalized_images


# ============================================================
# PASO 3D — VALIDACIÓN FINAL
# ============================================================

def test_t2w_normalized_validation(
    selected_df,
    normalized_images,
    roi_arrays,
    valid_arrays,
):
    """
    Validación de la salida final T2W.

    Estadísticas:
        normalization_roi

    Aplicación:
        multimodal_valid_mask

    Fuera de valid:
        exactamente 0
    """

    print(
        "\n"
        + "=" * 60
    )

    print(
        "VALIDACIÓN FINAL — T2W"
    )

    print(
        "=" * 60
    )

    all_passed = True

    for _, row in selected_df.iterrows():

        case_id = row["case_id"]

        normalized_array = np.asarray(
            sitk.GetArrayFromImage(
                normalized_images[case_id]
            ),
            dtype=np.float64,
        )

        roi_array = roi_arrays[
            case_id
        ]

        valid_array = valid_arrays[
            case_id
        ]

        roi_values = (
            normalized_array[
                roi_array
            ]
        )

        outside_valid = (
            normalized_array[
                ~valid_array
            ]
        )

        # ----------------------------------------------------
        # Estadísticas sobre ROI
        # ----------------------------------------------------

        median = np.median(
            roi_values
        )

        absolute_deviations = np.abs(
            roi_values - median
        )

        mad = np.median(
            absolute_deviations
        )

        robust_scale = (
            1.4826 * mad
            if mad > 0
            else np.nan
        )

        # ----------------------------------------------------
        # Validaciones
        # ----------------------------------------------------

        all_finite = np.all(
            np.isfinite(
                normalized_array
            )
        )

        outside_valid_zero = np.all(
            outside_valid == 0
        )

        median_ok = np.isclose(
            median,
            0.0,
            atol=1e-5,
        )

        scale_ok = np.isclose(
            robust_scale,
            1.0,
            atol=1e-5,
        )

        case_passed = (
            median_ok
            and scale_ok
            and all_finite
            and outside_valid_zero
        )

        if not case_passed:
            all_passed = False

        status = (
            "PASS"
            if case_passed
            else "FAIL"
        )

        max_outside = (
            np.max(
                np.abs(
                    outside_valid
                )
            )
            if outside_valid.size > 0
            else 0.0
        )

        print(
            f"\nCaso: {case_id}"
        )

        print(
            f"Estado:                 {status}"
        )

        print(
            f"Voxeles ROI:            "
            f"{roi_values.size:,}"
        )

        print(
            f"Voxeles multimodal:     "
            f"{valid_array.sum():,}"
        )

        print(
            f"Voxeles fuera valid:    "
            f"{outside_valid.size:,}"
        )

        print(
            f"Mediana ROI:            "
            f"{median:.8f}"
        )

        print(
            f"MAD:                    "
            f"{mad:.8f}"
        )

        print(
            f"Escala robusta:         "
            f"{robust_scale:.8f}"
        )

        print(
            f"Todos finitos:          "
            f"{all_finite}"
        )

        print(
            f"Fuera valid = 0:        "
            f"{outside_valid_zero}"
        )

        print(
            f"Máximo |fuera valid|:   "
            f"{max_outside:.8e}"
        )

    print(
        "\n"
        + "=" * 60
    )

    if all_passed:

        print(
            "✓ VALIDACIÓN FINAL T2W: "
            "TODOS LOS CASOS PASS"
        )

    else:

        print(
            "✗ VALIDACIÓN FINAL T2W: "
            "UNO O MÁS CASOS FALLARON"
        )

    print(
        "=" * 60
    )

    if not all_passed:
        raise RuntimeError(
            "La validación final de T2W falló."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 60
    )

    print(
        "TEST DE REPLICACIÓN — FASE 4"
    )

    print(
        "T2W — PIPELINE MODULAR"
    )

    print(
        "=" * 60
    )

    print(
        f"Seed:       {RANDOM_SEED}"
    )

    print(
        f"Pacientes:  {N_PATIENTS}"
    )

    print(
        f"Manifest:   {MANIFEST_PATH}"
    )

    print(
        f"Output:     {OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # Selección
    # --------------------------------------------------------

    selected_df = select_test_cases()

    print(
        "\nCasos seleccionados:"
    )

    for case_id in selected_df[
        "case_id"
    ]:

        print(
            f"  - {case_id}"
        )

    # --------------------------------------------------------
    # Paso 1 — Máscaras
    # --------------------------------------------------------

    (
        roi_images,
        roi_arrays,
        valid_arrays,
        gland_arrays,
    ) = build_masks(
        selected_df
    )

    print(
        "\n✓ MÁSCARAS CONSTRUIDAS"
    )

    # --------------------------------------------------------
    # Paso 2 — Geometría
    # --------------------------------------------------------

    test_geometry(
        selected_df
    )

    print(
        "\n✓ PASO 1 Y PASO 2 COMPLETADOS"
    )

    # --------------------------------------------------------
    # Paso 3A — N4
    # --------------------------------------------------------

    t2w_n4_images = test_t2w_n4(
        selected_df
    )

    print(
        "\n✓ PASO 3A COMPLETADO"
    )

    # --------------------------------------------------------
    # Paso 3B — Clipping
    # --------------------------------------------------------

    t2w_clipped_images = test_t2w_clipping(
        selected_df,
        t2w_n4_images,
        roi_arrays,
        valid_arrays,
    )

    print(
        "\n✓ PASO 3B COMPLETADO"
    )

    # --------------------------------------------------------
    # Paso 3C — Robust z-score
    # --------------------------------------------------------

    t2w_normalized_images = test_t2w_robust_zscore(
        selected_df,
        t2w_clipped_images,
        roi_arrays,
        valid_arrays,
    )

    print(
        "\n✓ PASO 3C COMPLETADO"
    )

    # --------------------------------------------------------
    # Paso 3D — Validación final
    # --------------------------------------------------------

    test_t2w_normalized_validation(
        selected_df,
        t2w_normalized_images,
        roi_arrays,
        valid_arrays,
    )

    print(
        "\n✓ PASO 3D COMPLETADO"
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------
    print(
        "\n"
        + "=" * 60
    )
    print(
        "TEST FINALIZADO"
    )
    print(
        "=" * 60
    )
if __name__ == "__main__":
    main()