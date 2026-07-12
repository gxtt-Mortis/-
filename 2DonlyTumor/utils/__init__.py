"""
Utility modules for liver tumor segmentation with nnU-Net V2.
"""

from .nifti_utils import (
    load_nifti,
    save_nifti,
    get_nifti_info,
    validate_nifti_pair,
    is_binary_mask,
)

from .data_utils import (
    scan_raw_data,
    scan_mct_data,
    crop_to_liver_roi,
    get_liver_bbox,
    convert_to_nnunet_format,
    create_dataset_json,
    split_train_test,
)

from .metrics import (
    compute_dice,
    compute_iou,
    compute_hd95,
    compute_all_metrics,
    print_metrics_summary,
)
