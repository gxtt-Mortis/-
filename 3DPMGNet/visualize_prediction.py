"""
Run inference on MCT sample data and visualize CT / GT / Prediction.
Data format per sample: NIFTI/pvp.nii.gz, liver_mask_pvp.nii.gz, mask_pvp.nii.gz
"""
import os, sys, numpy as np, torch, nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

cwd = os.path.dirname(os.path.abspath(__file__))
data_root = os.path.join(cwd, 'data', 'LITS')
sample_dirs = sorted([d for d in os.listdir(data_root)
                      if os.path.isdir(os.path.join(data_root, d)) and d.startswith('230')])

ckpt_dir = os.path.join(cwd, 'output_lits', 'fold_0', 'checkpoints')
ckpt_path = os.path.join(ckpt_dir, 'best_model.pth')
if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(ckpt_dir, 'latest.pth')

sys.path.insert(0, cwd)
from PMGNet.MC_network_backbone import PMGNet
from dataset_lits import clip_and_normalize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
print(f'Checkpoint: {os.path.basename(ckpt_path)}')

ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
model = PMGNet(
    in_chans=1, out_chans=3, depths=[2, 2, 2, 2],
    feat_size=[48, 96, 192, 384], hidden_size=768,
    spatial_dims=3, mc_samples=5, use_mc_refine=True,
).to(device)

# Trigger lazy module creation
dummy = torch.randn(1, 1, 128, 128, 128, device=device)
with torch.no_grad():
    model(dummy)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f'Model loaded (epoch {ckpt.get("epoch", "?")})')

PD, PH, PW = 128, 128, 128
for sdir in sample_dirs:
    sample_path = os.path.join(data_root, sdir)
    ct_path = os.path.join(sample_path, 'NIFTI', 'pvp.nii.gz')
    liver_path = os.path.join(sample_path, 'liver_mask_pvp.nii.gz')
    tumor_path = os.path.join(sample_path, 'mask_pvp.nii.gz')

    # Load with nibabel
    ct_nb = nib.load(ct_path)
    ct = ct_nb.get_fdata(dtype=np.float32).transpose(2, 1, 0)  # (X,Y,Z) -> (Z,Y,X)
    liver = nib.load(liver_path).get_fdata(dtype=np.float32).transpose(2, 1, 0).astype(np.uint8)
    tumor = nib.load(tumor_path).get_fdata(dtype=np.float32).transpose(2, 1, 0).astype(np.uint8)
    spacing = ct_nb.header.get_zooms()[:3][::-1]  # (x,y,z) -> (z,y,x)

    # Merge GT: 0=bg, 1=liver, 2=tumor
    gt = np.zeros_like(liver, dtype=np.uint8)
    gt[liver > 0] = 1
    gt[tumor > 0] = 2

    # Normalize CT
    ct = clip_and_normalize(ct, -200, 200)

    # Resample to ~1mm isotropic
    zf = tuple(s / 1.0 for s in spacing)
    ct_rs = zoom(ct, zf, order=3)
    gt_rs = zoom(gt.astype(np.float32), zf, order=0).astype(np.uint8)
    D, H, W = ct_rs.shape

    # Pad to at least patch_size
    pad_d = max(PD - D, 0); pad_h = max(PH - H, 0); pad_w = max(PW - W, 0)
    if pad_d + pad_h + pad_w > 0:
        ct_rs = np.pad(ct_rs, ((pad_d//2, pad_d-pad_d//2),
                               (pad_h//2, pad_h-pad_h//2),
                               (pad_w//2, pad_w-pad_w//2)), mode='constant')
        gt_rs = np.pad(gt_rs, ((pad_d//2, pad_d-pad_d//2),
                               (pad_h//2, pad_h-pad_h//2),
                               (pad_w//2, pad_w-pad_w//2)), mode='constant')
    Dp, Hp, Wp = ct_rs.shape

    # Sliding window
    ct_t = torch.from_numpy(ct_rs[None, None]).float().to(device)
    prob = torch.zeros((3, Dp, Hp, Wp), device=device)
    cnt = torch.zeros((1, Dp, Hp, Wp), device=device)
    w3d = torch.ones(PD, PH, PW, device=device)

    stride = max(1, PD // 2)
    d_starts = list(range(0, Dp - PD + 1, stride)); d_starts.append(max(0, Dp - PD))
    h_starts = list(range(0, Hp - PH + 1, stride)); h_starts.append(max(0, Hp - PH))
    w_starts = list(range(0, Wp - PW + 1, stride)); w_starts.append(max(0, Wp - PW))

    total = len(d_starts) * len(h_starts) * len(w_starts)
    print(f'{sdir}: vol=({D},{H},{W}), patches={total}')
    pi = 0
    with torch.no_grad():
        for d0 in d_starts:
            for h0 in h_starts:
                for w0 in w_starts:
                    p = ct_t[:, :, d0:d0+PD, h0:h0+PH, w0:w0+PW]
                    out = torch.softmax(model(p), dim=1).squeeze(0)
                    prob[:, d0:d0+PD, h0:h0+PH, w0:w0+PW] += out
                    cnt[:, d0:d0+PD, h0:h0+PH, w0:w0+PW] += w3d
                    pi += 1

    prob = prob / cnt.clamp(min=1e-8)
    pred = prob.argmax(dim=0).cpu().numpy()

    # Crop padding back
    if pad_d + pad_h + pad_w > 0:
        pred = pred[pad_d//2:pad_d//2+D, pad_h//2:pad_h//2+H, pad_w//2:pad_w//2+W]

    # Dice
    dice_l = 2*((pred==1)&(gt==1)).sum() / ((pred==1).sum()+(gt==1).sum()+1e-5)
    dice_t = 2*((pred==2)&(gt==2)).sum() / ((pred==2).sum()+(gt==2).sum()+1e-5)
    print(f'  Liver Dice={dice_l:.4f}, Tumor Dice={dice_t:.4f}')

    # Pick slices: one with tumor, one with liver-rich, one middle
    Df, Hf, Wf = pred.shape
    t_z = np.where((gt == 2).sum(axis=(1, 2)) > 0)[0]
    l_z = np.where((gt == 1).sum(axis=(1, 2)) > 500)[0]
    show = []
    if len(t_z) > 0:
        show.append(t_z[len(t_z) // 2])
    if len(l_z) > 0:
        show.append(l_z[len(l_z) // 2])
    show.append(Df // 2)
    show = sorted(set(min(s, Df-1) for s in show))[:3]

    fig, axes = plt.subplots(len(show), 3, figsize=(12, 4 * len(show)))
    if len(show) == 1:
        axes = axes.reshape(1, -1)

    for i, z in enumerate(show):
        img_s = ct_rs[z] if z < ct_rs.shape[0] else ct_rs[-1]

        axes[i, 0].imshow(img_s, cmap='gray')
        axes[i, 0].set_title(f'CT (z={z})'); axes[i, 0].axis('off')

        go = np.zeros((Hf, Wf, 3)); go[gt[z]==1]=[0,1,0]; go[gt[z]==2]=[1,0,0]
        axes[i, 1].imshow(img_s, cmap='gray', alpha=0.7); axes[i, 1].imshow(go, alpha=0.5)
        axes[i, 1].set_title('Ground Truth'); axes[i, 1].axis('off')

        po = np.zeros((Hf, Wf, 3)); po[pred[z]==1]=[0,1,0]; po[pred[z]==2]=[1,0,0]
        axes[i, 2].imshow(img_s, cmap='gray', alpha=0.7); axes[i, 2].imshow(po, alpha=0.5)
        axes[i, 2].set_title('Prediction'); axes[i, 2].axis('off')

    plt.suptitle(f'{sdir}  |  Liver Dice={dice_l:.4f}  Tumor Dice={dice_t:.4f}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(cwd, 'output_lits', 'fold_0', f'pred_{sdir}.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Saved: pred_{sdir}.png')

print('All done!')
