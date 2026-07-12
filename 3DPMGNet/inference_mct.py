"""
MCT 推理脚本 — 支持两种输入:
  1. 原始数据   : case_dir/NIFTI/pvp.nii.gz + liver_mask_pvp.nii.gz + mask_pvp.nii.gz
  2. 预处理数据 : imagesTr/image_XXX.nii.gz + labelsTr/label_XXX.nii.gz
自动检测，预处理数据直接加载跳过重采样。

用法:
    python inference_mct.py --data_dir ./data/MCT --output_dir ./inference_results
    python inference_mct.py --data_dir ./data/MCT_processed --output_dir ./inference_results
    python inference_mct.py --data_dir ./data/MCT_processed --mc_samples 5 --stride 64   # 高精度
"""
import os, sys, argparse, csv, numpy as np, torch, nibabel as nib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PMGNet.MC_network_backbone import PMGNet
from dataset_lits import clip_and_normalize


def load_preprocessed(img_dir, lab_dir):
    """加载预处理后的病例，返回 [(case_id, ct_3d, gt_3d), ...]"""
    cases = []
    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.nii.gz')])
    for f in img_files:
        case_id = f.replace('image_', '').replace('.nii.gz', '')
        ct = nib.load(os.path.join(img_dir, f)).get_fdata(dtype=np.float32).transpose(2, 1, 0)
        lab_path = os.path.join(lab_dir, f'label_{case_id}.nii.gz')
        if not os.path.exists(lab_path):
            continue
        gt = nib.load(lab_path).get_fdata(dtype=np.float32).transpose(2, 1, 0).astype(np.uint8)
        cases.append((case_id, ct, gt))
    return cases


def load_raw_case(case_dir, ct_phase='pvp'):
    """加载原始 MCT 病例，预处理后返回 (ct, gt)"""
    ct_nb = nib.load(os.path.join(case_dir, 'NIFTI', f'{ct_phase}.nii.gz'))
    spacing = ct_nb.header.get_zooms()[:3][::-1]
    ct = ct_nb.get_fdata(dtype=np.float32).transpose(2, 1, 0)

    liver = nib.load(os.path.join(case_dir, 'liver_mask_pvp.nii.gz')
                    ).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    tumor = nib.load(os.path.join(case_dir, 'mask_pvp.nii.gz')
                    ).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    gt = np.zeros(liver.shape, dtype=np.uint8)
    gt[liver > 0.5] = 1
    gt[tumor > 0.5] = 2

    ct = clip_and_normalize(ct, -200, 200)
    zf = tuple(s / 1.0 for s in spacing)
    ct_rs = zoom(ct, zf, order=3)
    gt_rs = zoom(gt.astype(np.float32), zf, order=0).astype(np.uint8)
    return ct_rs, gt_rs


def sliding_window(model, volume, patch_size=(128,128,128), stride=96, device='cuda'):
    PD, PH, PW = patch_size
    D, H, W = volume.shape
    dd = max(PD - D, 0); dh = max(PH - H, 0); dw = max(PW - W, 0)
    if dd + dh + dw > 0:
        volume = np.pad(volume, ((dd//2, dd-dd//2), (dh//2, dh-dh//2), (dw//2, dw-dw//2)))
    Dp, Hp, Wp = volume.shape

    ct_t = torch.from_numpy(volume[None, None]).float().to(device)
    prob = torch.zeros((3, Dp, Hp, Wp), device=device)
    cnt = torch.zeros((1, Dp, Hp, Wp), device=device)
    w3d = torch.ones(PD, PH, PW, device=device)

    ds = list(range(0, Dp - PD + 1, stride)) + [max(0, Dp - PD)]
    hs = list(range(0, Hp - PH + 1, stride)) + [max(0, Hp - PH)]
    ws = list(range(0, Wp - PW + 1, stride)) + [max(0, Wp - PW)]

    with torch.no_grad():
        for d0 in ds:
            for h0 in hs:
                for w0 in ws:
                    out = torch.softmax(model(ct_t[:,:,d0:d0+PD,h0:h0+PH,w0:w0+PW]), dim=1).squeeze(0)
                    prob[:, d0:d0+PD, h0:h0+PH, w0:w0+PW] += out
                    cnt[:, d0:d0+PD, h0:h0+PH, w0:w0+PW] += w3d

    pred = (prob / cnt.clamp(1e-8)).argmax(dim=0).cpu().numpy()
    if dd + dh + dw > 0:
        pred = pred[dd//2:dd//2+(Dp-dd), dh//2:dh//2+(Hp-dh), dw//2:dw//2+(Wp-dw)]
    return pred


def dice(pred, gt, cls):
    return 2*((pred==cls)&(gt==cls)).sum() / ((pred==cls).sum()+(gt==cls).sum()+1e-5)


def visualize(ct, gt, pred, case_id, save_path):
    D, H, W = pred.shape
    tz = np.where((gt==2).sum((1,2))>0)[0]
    lz = np.where((gt==1).sum((1,2))>500)[0]
    show = sorted(set([tz[len(tz)//2] if len(tz)>0 else D//2,
                       lz[len(lz)//2] if len(lz)>0 else D//2, D//2]))[:3]

    fig, ax = plt.subplots(len(show), 3, figsize=(12, 4*len(show)))
    if len(show)==1: ax = ax.reshape(1,-1)
    for i, z in enumerate(show):
        s = ct[z] if z<len(ct) else ct[-1]
        go = np.zeros((H,W,3)); go[gt[z]==1]=[0,1,0]; go[gt[z]==2]=[1,0,0]
        po = np.zeros((H,W,3)); po[pred[z]==1]=[0,1,0]; po[pred[z]==2]=[1,0,0]
        for j, (img, title) in enumerate([(s,'CT'), (go,'GT'), (po,'Pred')]):
            ax[i,j].imshow(s, cmap='gray')
            if j>0: ax[i,j].imshow(img, alpha=0.5)
            ax[i,j].set_title(title); ax[i,j].axis('off')

    dl=dice(pred,gt,1); dt=dice(pred,gt,2)
    plt.suptitle(f'{case_id}  |  Liver={dl:.4f}  Tumor={dt:.4f}', fontsize=13, fontweight='bold')
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--checkpoint', default='./output_lits/fold_0/checkpoints/best_model.pth')
    parser.add_argument('--output_dir', default='./inference_results')
    parser.add_argument('--ct_phase', default='pvp')
    parser.add_argument('--mc_samples', type=int, default=1)
    parser.add_argument('--stride', type=int, default=96)
    parser.add_argument('--save_nifti', action='store_true', default=True,
                        help='保存预测结果为 NIfTI（默认开启）')
    parser.add_argument('--no_nifti', action='store_false', dest='save_nifti',
                        help='不保存 NIfTI')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # ----- 检测数据格式 -----
    img_dir = os.path.join(args.data_dir, 'imagesTr')
    lab_dir = os.path.join(args.data_dir, 'labelsTr')
    is_preprocessed = os.path.isdir(img_dir) and os.path.isdir(lab_dir)

    if is_preprocessed:
        print(f'[Mode] Preprocessed data (imagesTr + labelsTr)')
        cases = load_preprocessed(img_dir, lab_dir)
        print(f'Found {len(cases)} cases from {img_dir}')
    else:
        print(f'[Mode] Raw MCT data')
        raw_dirs = sorted([d for d in os.listdir(args.data_dir)
                          if os.path.isdir(os.path.join(args.data_dir, d))])
        cases_raw = [(d, os.path.join(args.data_dir, d)) for d in raw_dirs]
        print(f'Found {len(cases_raw)} cases')
        cases = [(case_id, *load_raw_case(path, args.ct_phase))
                 for case_id, path in cases_raw]

    if not cases:
        print('No cases found!'); return

    # ----- 加载模型 -----
    print(f'\nLoading model from {args.checkpoint} ...')
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PMGNet(in_chans=1, out_chans=3, depths=[2,2,2,2], feat_size=[48,96,192,384],
                   hidden_size=768, spatial_dims=3, mc_samples=args.mc_samples,
                   use_mc_refine=True).to(device)
    model(torch.randn(1,1,128,128,128, device=device))
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    print(f'Loaded (epoch {ckpt.get("epoch","?")}), mc_samples={args.mc_samples}, stride={args.stride}\n')

    # ----- 推理 -----
    results = []
    for case_id, ct, gt in tqdm(cases, desc='Inference'):
        try:
            D, H, W = ct.shape
            pred = sliding_window(model, ct, stride=args.stride, device=device)
            dl = dice(pred, gt, 1); dt = dice(pred, gt, 2)
            results.append({'case': case_id, 'liver_dice': dl, 'tumor_dice': dt,
                           'avg_dice': (dl+dt)/2, 'shape': str((D,H,W))})
            tqdm.write(f'  {case_id}: Liver={dl:.4f}  Tumor={dt:.4f}')

            vis_path = os.path.join(args.output_dir, f'pred_{case_id}.png')
            visualize(ct, gt, pred, case_id, vis_path)

            if args.save_nifti:
                nii_out = nib.Nifti1Image(pred.transpose(2, 1, 0).astype(np.uint8), np.eye(4))
                nib.save(nii_out, os.path.join(args.output_dir, f'pred_{case_id}.nii.gz'))
        except Exception as e:
            tqdm.write(f'  {case_id}: ERROR - {e}')
            results.append({'case': case_id, 'error': str(e)})

    # ----- 汇总 -----
    valid = [r for r in results if 'liver_dice' in r]
    if valid:
        ld = np.mean([r['liver_dice'] for r in valid])
        td = np.mean([r['tumor_dice'] for r in valid])
        print(f"\n{'='*50}")
        print(f'Cases: {len(valid)}/{len(results)} successful')
        print(f'Liver: {ld:.4f}  Tumor: {td:.4f}  Avg: {(ld+td)/2:.4f}')
        csv_path = os.path.join(args.output_dir, 'results.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['case','liver_dice','tumor_dice','avg_dice','shape'])
            w.writeheader()
            for r in valid: w.writerow({k:r[k] for k in w.fieldnames})
        print(f'Saved: {csv_path}')
    print('Done!')


if __name__ == '__main__':
    main()
