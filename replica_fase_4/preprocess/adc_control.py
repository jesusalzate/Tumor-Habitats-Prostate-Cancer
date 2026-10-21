"""Control numérico no excluyente para imágenes ADC.

El control se calcula sobre los valores ADC originales contenidos en la ROI de
normalización. Una distribución fuera de los límites configurados produce un
``warning``; no modifica la imagen ni excluye el caso.

Los errores de integridad (ROI vacía, geometría incompatible, NaN o infinito)
sí producen una excepción porque impiden calcular estadísticas válidas.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import SimpleITK as sitk


REQUIRED_LIMITS = (
    "roi_median_minimum",
    "roi_median_maximum",
    "roi_p995_minimum",
    "roi_p995_maximum",
)


def _validated_limits(settings: Mapping[str, Any]) -> dict[str, float]:
    """Extrae y valida los cuatro límites del control ADC."""

    raw_limits = settings.get("numerical_plausibility", settings)
    missing = [key for key in REQUIRED_LIMITS if key not in raw_limits]
    if missing:
        raise ValueError(
            "Faltan límites de plausibilidad ADC: " + ", ".join(missing)
        )

    limits = {key: float(raw_limits[key]) for key in REQUIRED_LIMITS}
    if not all(np.isfinite(value) for value in limits.values()):
        raise ValueError("Los límites de plausibilidad ADC deben ser finitos.")
    if limits["roi_median_minimum"] > limits["roi_median_maximum"]:
        raise ValueError("El límite mínimo de la mediana supera al máximo.")
    if limits["roi_p995_minimum"] > limits["roi_p995_maximum"]:
        raise ValueError("El límite mínimo de P99.5 supera al máximo.")
    return limits


def adc_plausibility(
    statistics: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> tuple[str, str]:
    """Clasifica estadísticas ADC ya calculadas sin excluir el caso.

    Esta función conserva la interfaz del pipeline canónico: usa
    ``raw_roi_p50`` y ``raw_roi_p995`` y devuelve ``(estado, razones)``.
    """

    limits = _validated_limits(settings)
    try:
        median = float(statistics["raw_roi_p50"])
        p995 = float(statistics["raw_roi_p995"])
    except KeyError as exc:
        raise ValueError(f"Falta la estadística ADC requerida: {exc.args[0]}") from exc

    if not np.isfinite(median) or not np.isfinite(p995):
        raise ValueError("La mediana y P99.5 del ADC deben ser finitos.")

    failures: list[str] = []
    if not limits["roi_median_minimum"] <= median <= limits["roi_median_maximum"]:
        failures.append("roi_median_outside_broad_plausibility_range")
    if not limits["roi_p995_minimum"] <= p995 <= limits["roi_p995_maximum"]:
        failures.append("roi_p995_outside_broad_plausibility_range")

    if failures:
        return "warning", ";".join(failures)
    return "numerically_plausible_scanner_scaled_adc", ""


def adc_numerical_control(
    image: sitk.Image,
    normalization_roi: np.ndarray,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """Calcula el control numérico sobre el ADC original.

    Parameters
    ----------
    image:
        Imagen ADC antes de clipping y normalización.
    normalization_roi:
        Máscara booleana NumPy ``whole_gland AND multimodal_valid`` en orden
        ``(z, y, x)``.
    settings:
        Diccionario con ``numerical_plausibility`` y sus cuatro límites, o el
        propio diccionario de límites.

    Returns
    -------
    dict
        Estadísticas originales, estado y razones del warning. La imagen no se
        modifica y un warning nunca lanza una excepción.
    """

    image_array = np.asarray(sitk.GetArrayFromImage(image), dtype=np.float64)
    roi = np.asarray(normalization_roi, dtype=bool)

    if roi.shape != image_array.shape:
        raise ValueError(
            "normalization_roi y ADC tienen formas incompatibles: "
            f"{roi.shape} != {image_array.shape}."
        )
    if not roi.any():
        raise ValueError("El normalization_roi no contiene ningún voxel.")

    roi_values = image_array[roi]
    if not np.isfinite(roi_values).all():
        raise ValueError("El ADC contiene NaN o infinito dentro del normalization_roi.")

    statistics = {
        "raw_roi_voxel_count": int(roi_values.size),
        "raw_roi_min": float(np.min(roi_values)),
        "raw_roi_p005": float(np.percentile(roi_values, 0.5)),
        "raw_roi_p50": float(np.median(roi_values)),
        "raw_roi_p995": float(np.percentile(roi_values, 99.5)),
        "raw_roi_max": float(np.max(roi_values)),
        "raw_roi_nonpositive_fraction": float(np.mean(roi_values <= 0)),
    }
    status, reasons = adc_plausibility(statistics, settings)
    return {
        **statistics,
        "adc_unit_status": status,
        "adc_unit_warning_reasons": reasons,
    }