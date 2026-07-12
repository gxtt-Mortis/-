#!/usr/bin/env python3
"""评估可视化 — 读取test.py输出，生成图表和CSV"""
import sys, json, argparse
from pathlib import Path
from collections import defaultdict
from itertools import permutations
import numpy as np, nibabel as nib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import MCT_PHASES
from utils.nifti_utils import load_nifti
from utils.metrics import compute_dice

PHASE_LABEL_MAP = {"nc":"NC","art":"ART","pvp":"PVP","delay":"DELAY"}
V_MIN, V_MAX = -90, 210

def align_axes(vol, ref_shape):
    if vol is None or vol.shape==ref_shape: return vol
    for perm in permutations(range(3)):
        c=np.transpose(vol,perm)
        if c.shape==ref_shape: return np.ascontiguousarray(c)
    best,best_score=vol,0
    for perm in permutations(range(3)):
        c=np.transpose(vol,perm); s=tuple(min(a,b) for a,b in zip(c.shape,ref_shape))
        if sum(s)>best_score: best,best_score=c,sum(s)
    return np.ascontiguousarray(best)

def draw_mask(ax,m2d,cmap,alpha=0.95):
    if m2d is not None and m2d.any():
        ax.imshow(np.ma.masked_where(~m2d,m2d.astype(np.uint8)),cmap=cmap,alpha=alpha,vmin=0,vmax=1,aspect="auto")

def main():
    p=argparse.ArgumentParser(description="评估可视化")
    p.add_argument("--output",type=Path,default=Path("test_output"),help="测试输出目录")
    args=p.parse_args()
    o=Path(args.output)
    img_dir, lbl_dir = o/"images", o/"labels"
    ens_dir, phs_dir = o/"predictions_ensemble", o/"predictions_phase_ensemble"
    fig_dir=o/"figures"; fig_dir.mkdir(parents=True,exist_ok=True)

    # ── 加载标签 ──
    label_files={f.name.replace(".nii.gz",""):f for f in lbl_dir.glob("*.nii.gz")}

    # ═══════════════════════════════════════════════
    # 1. Boxplot
    # ═══════════════════════════════════════════════
    print("  Boxplot...")
    perf_phase={ph:[] for ph in MCT_PHASES}; perf_case={}
    if ens_dir.exists():
        for pf in sorted(ens_dir.glob("*.nii.gz")):
            cn=pf.name.replace(".nii.gz","")
            if cn not in label_files: continue
            pd,_=load_nifti(pf); gd,_=load_nifti(label_files[cn])
            pd=align_axes(pd,gd.shape)
            c=tuple(min(a,b) for a,b in zip(pd.shape,gd.shape))
            pd=pd[:c[0],:c[1],:c[2]]; gd=gd[:c[0],:c[1],:c[2]]
            d=compute_dice(pd,gd)
            pb=pd>0.5; gb=gd>0.5; tp=int((pb&gb).sum()); fp=int((pb&~gb).sum()); fn=int((~pb&gb).sum())
            for ph in MCT_PHASES:
                if cn.endswith(f"_{ph}"):
                    perf_phase[ph].append(d); perf_case[cn]={"dice":d,"phase":ph,"tp":tp,"fp":fp,"fn":fn}; break
        fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,5))
        pd_vals=[perf_phase[ph] for ph in MCT_PHASES if perf_phase[ph]]
        pd_lbls=[PHASE_LABEL_MAP.get(ph,ph) for ph in MCT_PHASES if perf_phase[ph]]
        bp=ax1.boxplot(pd_vals,patch_artist=True)
        for patch,c in zip(bp["boxes"],["#3498db","#e74c3c","#2ecc71","#f39c12"]): patch.set_facecolor(c); patch.set_alpha(0.6)
        ax1.set_xticklabels(pd_lbls); ax1.set_ylabel("Dice"); ax1.set_title("Dice by Phase"); ax1.set_ylim(0,1.05); ax1.grid(axis="y",alpha=0.3)
        all_d=[v["dice"] for v in perf_case.values()]
        all_l=[v["phase"] for v in perf_case.values()]
        cmap={"nc":"#3498db","art":"#e74c3c","pvp":"#2ecc71","delay":"#f39c12"}
        ax2.scatter(range(len(all_d)),all_d,c=[cmap.get(l,"#999") for l in all_l],alpha=0.6,s=30)
        ax2.axhline(np.mean(all_d),color="red",ls="--",label=f"Mean={np.mean(all_d):.4f}")
        ax2.set_ylabel("Dice"); ax2.set_title(f"Per-Case Dice (n={len(all_d)})"); ax2.set_ylim(0,1.05); ax2.legend(); ax2.grid(alpha=0.3)
        plt.suptitle("Fold Ensemble Results",fontsize=13,fontweight="bold")
        plt.tight_layout(); plt.savefig(fig_dir/"dice_per_phase.png",dpi=150,bbox_inches="tight"); plt.close()

    # ═══════════════════════════════════════════════
    # 2. Per-fold per-phase comparison
    # ═══════════════════════════════════════════════
    print("  Per-fold per-phase...")
    fold_dirs=sorted(o.glob("predictions_fold*"))
    fold_phase={}
    fold_detail={}  # fold_detail[fk] = [(case_name, phase, dice), ...]
    for fd in fold_dirs:
        fn=fd.name.replace("predictions_",""); fold_phase[fn]={ph:[] for ph in MCT_PHASES}
        fold_detail[fn]=[]
        for pf in fd.glob("*.nii.gz"):
            cn=pf.name.replace(".nii.gz","")
            if cn not in label_files: continue
            pd,_=load_nifti(pf); gd,_=load_nifti(label_files[cn])
            pd=align_axes(pd,gd.shape)
            c=tuple(min(a,b) for a,b in zip(pd.shape,gd.shape))
            pd=pd[:c[0],:c[1],:c[2]]; gd=gd[:c[0],:c[1],:c[2]]
            d=compute_dice(pd,gd)
            for ph in MCT_PHASES:
                if cn.endswith(f"_{ph}") and not np.isnan(d):
                    fold_phase[fn][ph].append(d)
                    pid=cn[:-(len(ph)+1)]; fold_detail[fn].append((pid,cn,ph,d))
                    break
    if fold_phase:
        nf=len(fold_phase); fig,ax=plt.subplots(figsize=(14,6))
        x=np.arange(4); bw=0.7/nf
        for i,(fk,phd) in enumerate(sorted(fold_phase.items())):
            ms=[np.mean(phd[ph]) if phd[ph] else 0 for ph in MCT_PHASES]
            off=(i-(nf-1)/2)*bw; ax.bar(x+off,ms,bw,label=fk,color=plt.cm.viridis(i/(nf+1)),alpha=0.8)
            for j,v in enumerate(ms):
                if v>0.01: ax.text(x[j]+off,v+0.01,f"{v:.3f}",ha="center",fontsize=6,rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([PHASE_LABEL_MAP.get(ph,ph) for ph in MCT_PHASES])
        ax.set_ylabel("Mean Dice"); ax.set_title("Per-Fold Per-Phase Dice"); ax.set_ylim(0,1.1); ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
        plt.tight_layout(); plt.savefig(fig_dir/"dice_per_fold_per_phase.png",dpi=150,bbox_inches="tight"); plt.close()

        import csv as _csv
        with open(fig_dir/"per_fold_per_phase_dice.csv","w",newline="") as f:
            w=_csv.writer(f); w.writerow(["fold","phase","phase_name","mean_dice","n_cases"])
            for fk,phd in sorted(fold_phase.items()):
                for ph in MCT_PHASES:
                    if phd[ph]: w.writerow([fk,ph,PHASE_LABEL_MAP.get(ph,ph),f"{np.mean(phd[ph]):.4f}",len(phd[ph])])
        # 每 fold 每 case 详细 Dice
        with open(fig_dir/"per_fold_per_case_dice.csv","w",newline="") as f:
            w=_csv.writer(f); w.writerow(["fold","patient_id","case_name","phase","phase_name","dice"])
            for fk in sorted(fold_detail.keys()):
                for pid,cn,ph,d in fold_detail[fk]:
                    w.writerow([fk,pid,cn,ph,PHASE_LABEL_MAP.get(ph,ph),f"{d:.4f}"])
        print(f"    详细CSV: {fig_dir/'per_fold_per_case_dice.csv'}")

    # ═══════════════════════════════════════════════
    # 3. Per-patient: 4-phase bars + ensemble
    # ═══════════════════════════════════════════════
    if phs_dir.exists() and ens_dir.exists():
        print("  Per-patient bars...")
        patient_phase=defaultdict(dict)
        for cn,info in perf_case.items():
            for ph in MCT_PHASES:
                if cn.endswith(f"_{ph}"): pid=cn[:-(len(ph)+1)]; patient_phase[pid][ph]=info["dice"]; break
        # Phase ensemble Dice
        patient_ens={}
        for pf in sorted(phs_dir.glob("*.nii.gz")):
            pid=pf.name.replace(".nii.gz","")
            ds=[]
            for li,lf in label_files.items():
                if li.startswith(pid+"_"):
                    pd,_=load_nifti(pf); gd,_=load_nifti(lf)
                    pd=align_axes(pd,gd.shape)
                    c=tuple(min(a,b) for a,b in zip(pd.shape,gd.shape))
                    pd=pd[:c[0],:c[1],:c[2]]; gd=gd[:c[0],:c[1],:c[2]]
                    d=compute_dice(pd,gd)
                    if not np.isnan(d): ds.append(d)
            if ds: patient_ens[pid]=np.mean(ds)

        all_pids=sorted(patient_phase.keys())
        common=[p for p in all_pids if p in patient_ens]
        # A: single vs ensemble per-patient
        if common:
            fig,ax=plt.subplots(figsize=(16,7))
            x=np.arange(len(common)); w=0.35
            ax.bar(x-w/2,[np.mean(list(patient_phase[p].values())) for p in common],w,label="Single Phase (mean)",color="#3498db",alpha=0.7)
            ax.bar(x+w/2,[patient_ens[p] for p in common],w,label="4-Phase Ensemble",color="#e74c3c",alpha=0.7)
            for i,(s,e) in enumerate(zip([np.mean(list(patient_phase[p].values())) for p in common],[patient_ens[p] for p in common])):
                if e>s+0.005: ax.annotate(f"+{e-s:.2f}",(x[i],e+0.02),ha="center",fontsize=6,color="#e74c3c",fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(common,rotation=45,ha="right",fontsize=7); ax.set_ylabel("Dice"); ax.set_ylim(0,1.1)
            ax.set_title("Single Phase Mean vs 4-Phase Ensemble"); ax.legend(); ax.grid(axis="y",alpha=0.3)
            plt.tight_layout(); plt.savefig(fig_dir/"single_vs_ensemble_per_patient.png",dpi=150,bbox_inches="tight"); plt.close()
        # B: 4-phase bars per patient (paginated)
        PP=15; npg=(len(all_pids)+PP-1)//PP
        colors=["#3498db","#e74c3c","#2ecc71","#f39c12"]
        for pg in range(npg):
            pp=all_pids[pg*PP:(pg+1)*PP]; n=len(pp)
            fig,ax=plt.subplots(figsize=(16,7))
            x=np.arange(n); bw=0.16; N=5
            for i,(key,c,lb) in enumerate(zip(list(MCT_PHASES)+[None],colors+["#e74c3c"],list(PHASE_LABEL_MAP.values())+["Ensemble"])):
                pos=(i-(N-1)/2)*bw
                if key is not None:
                    vs=[patient_phase[p].get(key,np.nan) for p in pp]
                    ax.bar(x+pos,vs,bw,label=lb,color=c,alpha=0.85)
                    for j,v in enumerate(vs):
                        if not np.isnan(v) and v>0.01: ax.text(x[j]+pos,v+0.01,f"{v:.2f}",ha="center",fontsize=5,rotation=90)
                else:
                    vs=[patient_ens.get(p,np.nan) for p in pp]
                    ax.bar(x+pos,vs,bw,label=lb,color=c,alpha=0.45,hatch="//",edgecolor="#c0392b",linewidth=0.6)
                    for j,v in enumerate(vs):
                        if not np.isnan(v) and v>0.01: ax.text(x[j]+pos,v+0.01,f"{v:.2f}",ha="center",fontsize=5,rotation=90,color="#c0392b")
            ax.set_xticks(x); ax.set_xticklabels(pp,rotation=45,ha="right",fontsize=8)
            ax.set_ylabel("Dice"); ax.set_ylim(0,1.1)
            sfx=f" (page {pg+1}/{npg})" if npg>1 else ""; ax.set_title(f"Dice by Phase per Patient{sfx}")
            ax.legend(fontsize=8); ax.grid(axis="y",alpha=0.3)
            fnm=f"dice_by_phase_per_patient_page{pg+1}.png" if npg>1 else "dice_by_phase_per_patient.png"
            plt.tight_layout(); plt.savefig(fig_dir/fnm,dpi=150,bbox_inches="tight"); plt.close()

    # ═══════════════════════════════════════════════
    # 4. Prediction panel: per-phase CT + preds
    # ═══════════════════════════════════════════════
    if ens_dir.exists() and lbl_dir.exists() and img_dir.exists():
        print("  Prediction panels...")
        patient_phases=defaultdict(set)
        for cn in label_files:
            for ph in MCT_PHASES:
                if cn.endswith(f"_{ph}"): patient_phases[cn[:-(len(ph)+1)]].add(ph); break
        full_pids=[p for p,ps in patient_phases.items() if ps==set(MCT_PHASES)]
        for p in list(patient_phases.keys()):
            if p not in full_pids:
                has_tumor=False
                for ph in patient_phases[p]:
                    if f"{p}_{ph}" in label_files and load_nifti(label_files[f"{p}_{ph}"])[0].sum()>50: has_tumor=True; break
                if has_tumor: full_pids.append(p)
        for pi,pid in enumerate(sorted(full_pids)[:2]):
            fig,axes=plt.subplots(2,4,figsize=(16,8)); axes=axes.flatten()
            ref=f"{pid}_pvp"
            rp=lbl_dir/f"{ref}.nii.gz"
            if not rp.exists(): continue
            rl=load_nifti(rp)[0]; bz=int(np.argmax(rl.sum(axis=(0,1))))
            pvi=load_nifti(img_dir/f"{ref}_0000.nii.gz")[0]; pvl=load_nifti(rp)[0]
            sh=tuple(min(a,b) for a,b in zip(pvi.shape,pvl.shape))
            pvc=np.clip(pvi[:sh[0],:sh[1],bz],-200,300); pvl=pvl[:sh[0],:sh[1],:sh[2]]
            # Row 1: each phase's own CT + prediction
            for ci,ph in enumerate(MCT_PHASES):
                ax=axes[ci]
                ip=img_dir/f"{pid}_{ph}_0000.nii.gz"
                if ip.exists(): cs=np.clip(load_nifti(ip)[0][:sh[0],:sh[1],bz],-200,300)
                else: cs=pvc
                ax.imshow(cs,cmap="gray",aspect="auto")
                ep=ens_dir/f"{pid}_{ph}.nii.gz"
                if ep.exists():
                    m=load_nifti(ep)[0]; m=align_axes(m,sh)[:sh[0],:sh[1],:sh[2]]
                    draw_mask(ax,m[:,:,bz]>0.5,"Blues")
                ax.set_title(PHASE_LABEL_MAP.get(ph,ph),fontsize=10,fontweight="bold"); ax.axis("off")
            # Row 2
            ax=axes[4]; ax.imshow(pvc,cmap="gray",aspect="auto"); draw_mask(ax,pvl[:,:,bz]>0.5,"Reds")
            ax.set_title("GT (PVP)",fontsize=10,fontweight="bold"); ax.axis("off")
            ax=axes[5]; ax.imshow(pvc,cmap="gray",aspect="auto")
            if (ens_dir/f"{ref}.nii.gz").exists():
                m=load_nifti(ens_dir/f"{ref}.nii.gz")[0]; m=align_axes(m,sh)[:sh[0],:sh[1],:sh[2]]
                draw_mask(ax,m[:,:,bz]>0.5,"Purples")
            ax.set_title("Fold Ensemble",fontsize=10,fontweight="bold"); ax.axis("off")
            ax=axes[6]; ax.imshow(pvc,cmap="gray",aspect="auto")
            pep=phs_dir/f"{pid}.nii.gz" if phs_dir.exists() else None
            if pep and pep.exists():
                m=load_nifti(pep)[0]; m=align_axes(m,sh)[:sh[0],:sh[1],:sh[2]]
                draw_mask(ax,m[:,:,bz]>0.5,"Oranges")
            ax.set_title("4-Phase Ensemble",fontsize=10,fontweight="bold"); ax.axis("off")
            ax=axes[7]; ax.imshow(pvc,cmap="gray",aspect="auto")
            mg=pvl[:,:,bz]>0.5
            mfe=load_nifti(ens_dir/f"{ref}.nii.gz")[0] if (ens_dir/f"{ref}.nii.gz").exists() else None
            if mfe is not None: mfe=align_axes(mfe,sh)[:sh[0],:sh[1],:sh[2]][:,:,bz]>0.5
            mpe=None
            if pep and pep.exists(): mpe=load_nifti(pep)[0]; mpe=align_axes(mpe,sh)[:sh[0],:sh[1],:sh[2]][:,:,bz]>0.5
            ov=np.zeros((*pvc.shape,3),dtype=np.float32)
            if mg.any(): ov[:,:,0]=mg.astype(np.float32)*0.6
            if mfe is not None and mfe.any(): ov[:,:,1]=mfe.astype(np.float32)*0.6
            if mpe is not None and mpe.any(): ov[:,:,2]=mpe.astype(np.float32)*0.6
            ax.imshow(ov,aspect="auto"); ax.set_title("R=GT G=Fold B=Phase",fontsize=9); ax.axis("off")
            plt.suptitle(f"Patient: {pid}  |  z={bz}",fontsize=13,fontweight="bold")
            plt.tight_layout(); plt.savefig(fig_dir/f"prediction_panel_{pid}.png",dpi=200,bbox_inches="tight"); plt.close()
            print(f"    -> {fig_dir / f'prediction_panel_{pid}.png'}")

    # ═══════════════════════════════════════════════
    # 5. Dashboard
    # ═══════════════════════════════════════════════
    sp=o/"test_summary.json"
    if sp.exists():
        print("  Dashboard...")
        s=json.load(open(sp))
        fig,axes=plt.subplots(2,2,figsize=(12,10))
        # a) Boxplot
        ax=axes[0,0]
        if perf_phase:
            pd_vals=[perf_phase[ph] for ph in MCT_PHASES if perf_phase[ph]]
            bp=ax.boxplot(pd_vals,patch_artist=True)
            for pa,co in zip(bp["boxes"],["#3498db","#e74c3c","#2ecc71","#f39c12"]): pa.set_facecolor(co); pa.set_alpha(0.6)
            ax.set_xticklabels([PHASE_LABEL_MAP.get(ph,ph) for ph in MCT_PHASES if perf_phase[ph]])
            ax.set_ylim(0,1.05); ax.set_ylabel("Dice"); ax.set_title("Dice by Phase"); ax.grid(axis="y",alpha=0.3)
        # b) Per-fold
        ax=axes[0,1]
        pf=s.get("per_fold",{})
        if pf:
            fns,fds=list(zip(*[(fk,pf[fk]["Dice"]["mean"]) for fk in sorted(pf) if "Dice" in pf[fk]]))
            ax.bar(fns,fds,color="#9b59b6",alpha=0.7)
            for i,v in enumerate(fds): ax.text(i,v+0.01,f"{v:.3f}",ha="center",fontsize=9)
            ax.set_ylim(0,1.05); ax.set_ylabel("Mean Dice"); ax.set_title("Per-Fold Dice"); ax.grid(axis="y",alpha=0.3)
        # c) HD95
        ax=axes[1,0]
        if pf:
            fns,hd=list(zip(*[(fk,pf[fk]["HD95_mm"]["mean"]) for fk in sorted(pf) if "HD95_mm" in pf[fk]]))
            ax.bar(fns,hd,color="#e67e22",alpha=0.7)
            for i,v in enumerate(hd): ax.text(i,v+0.5,f"{v:.1f}",ha="center",fontsize=9)
            ax.set_ylabel("HD95 (mm)"); ax.set_title("Per-Fold HD95"); ax.grid(axis="y",alpha=0.3)
        # d) Ensemble progression
        ax=axes[1,1]
        lbs,dices=[],[]
        if pf: fds=[pf[fk]["Dice"]["mean"] for fk in pf if "Dice" in pf[fk]]; lbs.append("Single Fold\n(mean)"); dices.append(np.mean(fds) if fds else 0)
        if "fold_ensemble" in s and "Dice" in s["fold_ensemble"]: lbs.append("Fold\nEnsemble"); dices.append(s["fold_ensemble"]["Dice"]["mean"])
        if "phase_ensemble" in s and "Dice" in s["phase_ensemble"]: lbs.append("Phase\nEnsemble"); dices.append(s["phase_ensemble"]["Dice"]["mean"])
        if dices:
            ax.bar(lbs,dices,color=["#3498db","#2ecc71","#e74c3c"][:len(dices)],alpha=0.7)
            for br,v in zip(ax.patches,dices): ax.text(br.get_x()+br.get_width()/2,v+0.01,f"{v:.4f}",ha="center",fontsize=11,fontweight="bold")
            ax.set_ylim(0,1.05); ax.set_ylabel("Mean Dice"); ax.set_title("Ensemble Progression"); ax.grid(axis="y",alpha=0.3)
        plt.suptitle("Evaluation Dashboard",fontsize=14,fontweight="bold")
        plt.tight_layout(); plt.savefig(fig_dir/"evaluation_dashboard.png",dpi=150,bbox_inches="tight"); plt.close()

    # ═══════════════════════════════════════════════
    # Export CSV
    # ═══════════════════════════════════════════════
    if perf_case:
        import csv as _csv
        rows=[]
        for cn,info in sorted(perf_case.items()):
            ph=info["phase"]
            pid=cn[:-(len(ph)+1)] if cn.endswith(f"_{ph}") else cn
            rows.append({"patient_id":pid,"case_name":cn,"phase":ph,"phase_name":PHASE_LABEL_MAP.get(ph,ph),
                         "dice":info["dice"],"TP":info.get("tp",0),"FP":info.get("fp",0),"FN":info.get("fn",0)})
        with open(fig_dir/"per_case_dice.csv","w",newline="") as f:
            w=_csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        pdict={}
        for r in rows: pdict.setdefault(r["patient_id"],{})[r["phase"]]=r["dice"]
        json.dump(pdict,open(fig_dir/"per_patient_dice.json","w"),indent=2,ensure_ascii=False)
        print(f"  CSV/JSON saved")

    print(f"\n  [DONE] {fig_dir}/")

if __name__=="__main__": main()
