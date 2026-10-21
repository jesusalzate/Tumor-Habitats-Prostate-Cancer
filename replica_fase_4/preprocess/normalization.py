import numpy as np
import SimpleITK as sitk


def robust_zscore(
    image: sitk.Image,
    normalization_roi: np.ndarray,
    application_mask: np.ndarray,
):
    """
    Calcula la normalización robusta exclusivamente sobre:

        normalization_roi

    y aplica la normalización exclusivamente sobre:

        application_mask

    La escala principal se calcula como:

        robust_scale = 1.4826 * MAD

    Si MAD <= 0 o no es finito, se utiliza:

        robust_scale = IQR / 1.349

    Los voxels fuera de application_mask se mantienen en cero.

    Parameters
    ----------
    image : sitk.Image
        Imagen de entrada.

    normalization_roi : np.ndarray
        Máscara booleana utilizada exclusivamente para calcular
        mediana, MAD y escala robusta.

    application_mask : np.ndarray
        Máscara booleana que define dónde se aplica la
        normalización.

    Returns
    -------
    normalized_image : sitk.Image
        Imagen normalizada.

    median : float
        Mediana calculada sobre normalization_roi.

    mad : float
        MAD calculado sobre normalization_roi.

    scale : float
        Escala robusta utilizada.

    scale_method : str
        Método utilizado: "MAD" o "IQR".
    """

    # ---------------------------------------------------------
    # 1. Convertir imagen a NumPy
    # ---------------------------------------------------------

    image_array = sitk.GetArrayFromImage(
        image
    ).astype(np.float64)

    # ---------------------------------------------------------
    # 2. Validar geometría de las máscaras
    # ---------------------------------------------------------

    if normalization_roi.shape != image_array.shape:
        raise ValueError(
            "normalization_roi y la imagen tienen "
            "geometrías incompatibles."
        )

    if application_mask.shape != image_array.shape:
        raise ValueError(
            "application_mask y la imagen tienen "
            "geometrías incompatibles."
        )

    # ---------------------------------------------------------
    # 3. Extraer valores SOLO del ROI de normalización
    # ---------------------------------------------------------

    roi_values = image_array[
        normalization_roi
    ]

    if roi_values.size == 0:
        raise ValueError(
            "El normalization_roi no contiene ningún voxel."
        )

    # ---------------------------------------------------------
    # 4. Validar valores finitos
    # ---------------------------------------------------------

    if not np.all(np.isfinite(roi_values)):
        raise ValueError(
            "El normalization_roi contiene "
            "valores no finitos."
        )

    # ---------------------------------------------------------
    # 5. Calcular mediana
    # ---------------------------------------------------------

    median = np.median(
        roi_values
    )

    # ---------------------------------------------------------
    # 6. Calcular MAD
    # ---------------------------------------------------------

    absolute_deviations = np.abs(
        roi_values - median
    )

    mad = np.median(
        absolute_deviations
    )

    # ---------------------------------------------------------
    # 7. Calcular escala robusta
    #
    #    Preferencia:
    #
    #        1.4826 * MAD
    #
    #    Fallback:
    #
    #        IQR / 1.349
    # ---------------------------------------------------------

    if np.isfinite(mad) and mad > 0:

        scale = 1.4826 * mad
        scale_method = "MAD"

    else:

        q25, q75 = np.percentile(
            roi_values,
            [25, 75],
        )

        iqr = q75 - q25

        if (
            not np.isfinite(iqr)
            or iqr <= 0
        ):
            raise ValueError(
                "No fue posible calcular una "
                "escala robusta válida mediante "
                "MAD ni mediante IQR."
            )

        scale = iqr / 1.349
        scale_method = "IQR"

    # ---------------------------------------------------------
    # 8. Validar escala
    # ---------------------------------------------------------

    if (
        not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError(
            "La escala robusta calculada no es válida."
        )

    # ---------------------------------------------------------
    # 9. Crear salida inicializada en cero
    # ---------------------------------------------------------

    normalized_array = np.zeros_like(
        image_array,
        dtype=np.float64,
    )

    # ---------------------------------------------------------
    # 10. Aplicar robust z-score SOLO sobre
    #     application_mask
    # ---------------------------------------------------------

    normalized_array[
        application_mask
    ] = (
        image_array[application_mask]
        - median
    ) / scale

    # ---------------------------------------------------------
    # 11. Reconstruir imagen SimpleITK
    # ---------------------------------------------------------

    normalized_image = sitk.GetImageFromArray(
        normalized_array
    )

    normalized_image.CopyInformation(
        image
    )

    # ---------------------------------------------------------
    # 12. Retornar resultados
    # ---------------------------------------------------------

    return (
        normalized_image,
        float(median),
        float(mad),
        float(scale),
        scale_method,
    )
