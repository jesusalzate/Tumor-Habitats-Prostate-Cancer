import SimpleITK as sitk

def build_normalization_roi(
    whole_gland_mask: sitk.Image,
    multimodal_valid_mask: sitk.Image,
) -> sitk.Image:

    roi = sitk.And(
        whole_gland_mask > 0,
        multimodal_valid_mask > 0,
    )

    return sitk.Cast(
        roi,
        sitk.sitkUInt8,
    )