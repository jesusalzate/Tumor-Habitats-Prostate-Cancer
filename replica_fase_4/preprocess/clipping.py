import numpy as np
import SimpleITK as sitk


def clip_intensity(
    image: sitk.Image,
    normalization_roi: np.ndarray,
    application_mask: np.ndarray,
    lower_percentile: float = 0.5,
    upper_percentile: float = 99.5,
):
    """
    Calcula los percentiles de intensidad exclusivamente sobre:

        normalization_roi

    y aplica el clipping exclusivamente sobre:

        application_mask

    Los voxels fuera de application_mask se mantienen en cero.

    Parameters
    ----------
    image : sitk.Image
        Imagen de entrada.

    normalization_roi : np.ndarray
        Máscara booleana utilizada exclusivamente para calcular
        los estadísticos de intensidad.

    application_mask : np.ndarray
        Máscara booleana que define dónde se aplica el clipping.

    lower_percentile : float
        Percentil inferior. Por defecto: 0.5.

    upper_percentile : float
        Percentil superior. Por defecto: 99.5.

    Returns
    -------
    clipped_image : sitk.Image
        Imagen con intensidades recortadas.

    lower_value : float
        Valor correspondiente al percentil inferior.

    upper_value : float
        Valor correspondiente al percentil superior.
    """

    # ---------------------------------------------------------
    # 1. Convertir imagen a NumPy
    # ---------------------------------------------------------

    image_array = sitk.GetArrayFromImage(image).astype(np.float64)

    # ---------------------------------------------------------
    # 2. Validar máscaras
    # ---------------------------------------------------------

    if normalization_roi.shape != image_array.shape:
        raise ValueError(
            "normalization_roi y la imagen tienen geometrías "
            "incompatibles."
        )

    if application_mask.shape != image_array.shape:
        raise ValueError(
            "application_mask y la imagen tienen geometrías "
            "incompatibles."
        )

    # ---------------------------------------------------------
    # 3. Obtener valores SOLO del ROI de normalización
    # ---------------------------------------------------------

    roi_values = image_array[normalization_roi]

    if roi_values.size == 0:
        raise ValueError(
            "El normalization_roi no contiene ningún voxel."
        )

    # ---------------------------------------------------------
    # 4. Validar valores finitos
    # ---------------------------------------------------------

    if not np.all(np.isfinite(roi_values)):
        raise ValueError(
            "El normalization_roi contiene valores no finitos."
        )

    # ---------------------------------------------------------
    # 5. Calcular percentiles SOLO sobre normalization_roi
    # ---------------------------------------------------------

    lower_value, upper_value = np.percentile(
        roi_values,
        [lower_percentile, upper_percentile],
    )

    if not np.isfinite(lower_value) or not np.isfinite(upper_value):
        raise ValueError(
            "Los límites de clipping no son finitos."
        )

    if upper_value <= lower_value:
        raise ValueError(
            "El límite superior del clipping debe ser mayor "
            "que el límite inferior."
        )

    # ---------------------------------------------------------
    # 6. Crear salida inicializada en cero
    # ---------------------------------------------------------

    clipped_array = np.zeros_like(
        image_array,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # 7. Aplicar clipping SOLO sobre application_mask
    # ---------------------------------------------------------

    clipped_array[application_mask] = np.clip(
        image_array[application_mask],
        lower_value,
        upper_value,
    )

    # ---------------------------------------------------------
    # 8. Reconstruir imagen SimpleITK
    # ---------------------------------------------------------

    clipped_image = sitk.GetImageFromArray(
        clipped_array
    )

    clipped_image.CopyInformation(image)

    # ---------------------------------------------------------
    # 9. Retornar
    # ---------------------------------------------------------
    return (
        clipped_image,
        float(lower_value),
        float(upper_value),
    )