"""
MCT 数据预处理 — 转换成训练脚本兼容的格式
输出: imagesTr/image_XXX.nii.gz + labelsTr/label_XXX.nii.gz
"""
import os, sys, argparse, numpy as np, nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_lits import clip_and_normalize


def preprocess_case(case_dir, case_id, output_img_dir, output_lab_dir, ct_phase='pvp'):
    ct_path = os.path.join(case_dir, 'NIFTI', f'{ct_phase}.nii.gz')
    liver_path = os.path.join(case_dir, 'liver_mask_pvp.nii.gz')
    tumor_path = os.path.join(case_dir, 'mask_pvp.nii.gz')

    # 读
    ct_nb = nib.load(ct_path)
    spacing = ct_nb.header.get_zooms()[:3][::-1]
    ct = ct_nb.get_fdata(dtype=np.float32).transpose(2, 1, 0)
    liver = nib.load(liver_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    tumor = nib.load(tumor_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)

    # 合并标签
    gt = np.zeros(liver.shape, dtype=np.uint8)
    gt[liver > 0.5] = 1
    gt[tumor > 0.5] = 2

    # 归一化
    ct = clip_and_normalize(ct, -200, 200)

    # 重采样到 1mm
    zf = tuple(s / 1.0 for s in spacing)
    ct_rs = zoom(ct, zf, order=3)
    gt_rs = zoom(gt.astype(np.float32), zf, order=0).astype(np.uint8)

    # 保存
    out_img = os.path.join(output_img_dir, f'image_{case_id}.nii.gz')
    out_lab = os.path.join(output_lab_dir, f'label_{case_id}.nii.gz')
    nib.save(nib.Nifti1Image(ct_rs.transpose(2, 1, 0), np.eye(4)), out_img)
    nib.save(nib.Nifti1Image(gt_rs.transpose(2, 1, 0).astype(np.uint8), np.eye(4)), out_lab)

    return ct_rs.shape, gt_rs.shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True, help='MCT 原始数据目录')
    parser.add_argument('--output_dir', required=True, help='预处理输出目录')
    parser.add_argument('--ct_phase', default='pvp')
    args = parser.parse_args()

    img_dir = os.path.join(args.output_dir, 'imagesTr')
    lab_dir = os.path.join(args.output_dir, 'labelsTr')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)

    cases = sorted([d for d in os.listdir(args.input_dir)
                    if os.path.isdir(os.path.join(args.input_dir, d))])
    print(f'Found {len(cases)} cases')

    for case in tqdm(cases):
        case_path = os.path.join(args.input_dir, case)
        try:
            s_img, s_lab = preprocess_case(case_path, case, img_dir, lab_dir, args.ct_phase)
            tqdm.write(f'  {case}: img={s_img} lab={s_lab}')
        except Exception as e:
            tqdm.write(f'  {case}: ERROR - {e}')

    print(f'\nDone! Output: {args.output_dir}')
    print(f'  imagesTr: {len(os.listdir(img_dir))} files')
    print(f'  labelsTr: {len(os.listdir(lab_dir))} files')


if __name__ == '__main__':
    main()
