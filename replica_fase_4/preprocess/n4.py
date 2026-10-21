import SimpleITK as sitk

def n4_bias_correction(
    image: sitk.Image,
    roi: sitk.Image,
    shrink_factor: int = 4,
    iterations: tuple[int, ...] = (50, 50, 30, 20),
) -> sitk.Image:

    image_float = sitk.Cast(
        image,
        sitk.sitkFloat32,
    )

    image_shrunk = sitk.Shrink(
        image_float,
        [shrink_factor] * image_float.GetDimension(),
    )

    roi_shrunk = sitk.Shrink(
        roi,
        [shrink_factor] * roi.GetDimension(),
    )

    n4 = sitk.N4BiasFieldCorrectionImageFilter()

    n4.SetMaximumNumberOfIterations(
        list(iterations)
    )

    n4.Execute(
        image_shrunk,
        roi_shrunk,
    )

    log_bias_field = n4.GetLogBiasFieldAsImage(
        image_float
    )

    bias_field = sitk.Exp(
        log_bias_field
    )

    corrected = image_float / bias_field

    return corrected