"""
LITS Data Preprocessing Utilities

Converts raw LITS dataset into the format expected by the training pipeline:
1. Resampling to isotropic 1.0mm spacing
2. HU windowing [-200, 200]
3. Normalization to [0, 1]
4. Outputs image_X.nii.gz / label_X.nii.gz (flat, no train/val split)

Usage:
    python preprocess_lits.py --input_image_dir /path/to/imagesTr --input_label_dir /path/to/labelsTr --output_dir /path/to/output
"""
import os
import re
import numpy as np
import SimpleITK as sitk
from multiprocessing import Pool
from tqdm import tqdm
import argparse

def resample_image(image, target_spacing, is_label=False):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(original_size[0] * original_spacing[0] / target_spacing[0])),
        int(round(original_size[1] * original_spacing[1] / target_spacing[1])),
        int(round(original_size[2] * original_spacing[2] / target_spacing[2]))
    ]
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(image.GetPixelID())
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(image)

def resample_image_force_size(image, target_spacing, target_size, is_label=False):
    """重采样到指定 spacing 且强制输出 target_size，避免 image/label 尺寸不一致"""
    original_spacing = image.GetSpacing()
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(target_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(image.GetPixelID())
    resampler.SetInterpolator(interpolator)
    return resampler.Execute(image)

def clip_and_normalize(ct_array, window_min, window_max):
    ct_array = np.clip(ct_array, window_min, window_max)
    ct_array = (ct_array - window_min) / (window_max - window_min)
    return ct_array.astype(np.float32)

def extract_id(filename):
    match = re.search(r'[-_](\d+)\.(?:nii|nii\.gz)$', filename)
    if match:
        return match.group(1)
    return None

def process_single_case(args):
    image_path, label_path, output_image_dir, output_label_dir, case_id, target_spacing, window_min, window_max = args
    try:
        ct_sitk = sitk.ReadImage(image_path)
        label_sitk = sitk.ReadImage(label_path)

        # 清洗标签异常值：>2 的值（如 3, 9 等）视为背景 0
        label_arr = sitk.GetArrayFromImage(label_sitk)
        label_arr[label_arr > 2] = 0
        label_sitk = sitk.GetImageFromArray(label_arr.astype(np.uint8))
        label_sitk.CopyInformation(ct_sitk)

        # 1. 先把 label 重采样到和 CT 同样的物理分辨率（以 CT 的 new_size 为准）
        ct_size = list(ct_sitk.GetSize())
        ct_spacing = list(ct_sitk.GetSpacing())
        new_size = [
            int(round(ct_size[0] * ct_spacing[0] / target_spacing[0])),
            int(round(ct_size[1] * ct_spacing[1] / target_spacing[1])),
            int(round(ct_size[2] * ct_spacing[2] / target_spacing[2]))
        ]

        ct_resampled = resample_image(ct_sitk, target_spacing, is_label=False)
        # 强制 label 也重采样到和 CT 完全相同的尺寸
        label_resampled = resample_image_force_size(label_sitk, target_spacing, new_size, is_label=True)

        # 2. 归一化 CT
        ct_array = sitk.GetArrayFromImage(ct_resampled).astype(np.float32)
        ct_array = clip_and_normalize(ct_array, window_min, window_max)
        # 把归一化后的值写回 resampled image
        ct_out = sitk.GetImageFromArray(ct_array)
        ct_out.SetSpacing(target_spacing)
        ct_out.SetDirection(ct_resampled.GetDirection())
        ct_out.SetOrigin(ct_resampled.GetOrigin())

        # 3. 输出
        output_img_path = os.path.join(output_image_dir, f"image_{case_id}.nii.gz")
        output_lab_path = os.path.join(output_label_dir, f"label_{case_id}.nii.gz")
        sitk.WriteImage(ct_out, output_img_path)
        sitk.WriteImage(label_resampled, output_lab_path)
        return case_id, True
    except Exception as e:
        print(f"Error processing case {case_id}: {e}")
        return case_id, False

def main():
    parser = argparse.ArgumentParser(description="Preprocess LITS dataset.")
    parser.add_argument("--input_image_dir", type=str, required=True)
    parser.add_argument("--input_label_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--target_spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--window_min", type=int, default=-200)
    parser.add_argument("--window_max", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=4)

    args = parser.parse_args()

    output_image_dir = os.path.join(args.output_dir, "imagesTr")
    output_label_dir = os.path.join(args.output_dir, "labelsTr")
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    all_image_files = [f for f in os.listdir(args.input_image_dir) if f.endswith(('.nii', '.nii.gz'))]
    all_label_files = [f for f in os.listdir(args.input_label_dir) if f.endswith(('.nii', '.nii.gz'))]

    image_dict = {}
    for f in all_image_files:
        id_ = extract_id(f)
        if id_:
            image_dict[id_] = f

    label_dict = {}
    for f in all_label_files:
        id_ = extract_id(f)
        if id_:
            label_dict[id_] = f

    common_ids = sorted(set(image_dict.keys()) & set(label_dict.keys()))
    if not common_ids:
        print("错误：未找到任何匹配的图像-标签对。请检查文件名格式。")
        return

    print(f"找到 {len(common_ids)} 个有效病例。")

    tasks = []
    for id_ in common_ids:
        image_path = os.path.join(args.input_image_dir, image_dict[id_])
        label_path = os.path.join(args.input_label_dir, label_dict[id_])
        tasks.append((image_path, label_path, output_image_dir, output_label_dir, id_,
                      args.target_spacing, args.window_min, args.window_max))

    print(f"Total cases: {len(tasks)}")
    print("Processing...")
    failed_cases = []

    with Pool(processes=args.num_workers) as pool:
        results = list(tqdm(pool.imap(process_single_case, tasks), total=len(tasks)))
        for case_id, success in results:
            if not success:
                failed_cases.append(case_id)

    if failed_cases:
        print(f"Warning: Failed to process {len(failed_cases)} cases: {failed_cases}")

    print("Preprocessing finished!")

if __name__ == "__main__":
    main()
