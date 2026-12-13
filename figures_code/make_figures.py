"""All figures are drawn from results/statistics (written by stats_p4.py and exploratory_pu.py) and the per-image files."""
import pathlib, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
H=pathlib.Path(__file__).parent; R=H.parent/"rerun_grouped/results"; T=R/"statistics"; F=H/"figures"
plt.rcParams.update({"font.family":"Arial","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8a86","axes.linewidth":.8,"xtick.color":"#52514e","ytick.color":"#0b0b0b","pdf.fonttype":42})
BL,OR,GR="#2a78d6","#eb6834","#8a8a86"; INK="#0b0b0b"
N={"PUUNet":"PU-UNet","ResUNet":"ResUNet","UNet":"U-Net","AttUNet":"Attention U-Net","UNetPP":"U-Net++","ResNet34UNet":"ResNet34-UNet","MATPUSeg":"Composite","MATPUSeg_noPU":"No product units","MATPUSeg_noDAG":"No attention gates","MATPUSeg_noTF":"No Transformer","MATPUSeg_noMCD":"No MC dropout","MATPUSeg_BCEDice":"BCE + Dice loss"}
def save(f,n):
    for e in ("png","pdf","tiff"): f.savefig(F/f"{n}.{e}",dpi=300 if e!="tiff" else 600,bbox_inches="tight",facecolor="white",**({"pil_kwargs":{"compression":"tiff_lzw"}} if e=="tiff" else {}))
    plt.close(f)
mn=lambda v,s="+":(f"{v:{s}.3f}").replace("-","−")
def forest(ax,t,title,xl):
    y=np.arange(len(t))[::-1]
    for i,r in zip(y,t.itertuples()):
        c=BL if r.verdict=="MATPUSeg better" else OR if r.verdict=="MATPUSeg worse" else GR; mk={BL:"o",OR:"s",GR:"D"}[c]
        ax.plot([r.ci_lo,r.ci_hi],[i,i],color=c,lw=2,solid_capstyle="round"); ax.plot(r.diff,i,mk,color=c,ms=7,mec="white",mew=1)
        ax.text(1.02,i,f"{mn(r.diff)}  [{mn(r.ci_lo)}, {mn(r.ci_hi)}]",transform=ax.get_yaxis_transform(),va="center",fontsize=7.5,color=INK)
    ax.axvline(0,color="#52514e",lw=.8); ax.set_yticks(y,[N[v] for v in t.vs]); ax.set_xlim(*xl); ax.set_ylim(-.6,len(t)-.4); ax.tick_params(axis="y",length=0); ax.spines["left"].set_visible(False)
    ax.set_title(title,loc="left",fontsize=9,fontweight="bold"); ax.set_xlabel("Difference in lesion Dice (composite minus comparator)"); ax.grid(axis="x",color="#e6e5e1",lw=.6); ax.set_axisbelow(True)
def key(f,y):
    h=[plt.Line2D([],[],color=c,marker=m,lw=2,ms=6,label=l) for c,m,l in ((BL,"o","Composite better"),(OR,"s","Composite worse"),(GR,"D","No difference shown"))]
    f.legend(handles=h,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.45,y))
rd=lambda n:pd.read_csv(T/n)
O=["ResUNet","ResNet34UNet","PUUNet","UNetPP","UNet","AttUNet"]; srt=lambda t,o:t.set_index("vs").loc[o].reset_index()
# Fig 1: design
f,ax=plt.subplots(figsize=(7,3.1)); ax.axis("off"); ax.set_xlim(0,100); ax.set_ylim(0,44)
def box(x,y,w,h,t,b): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1",fc="#f4f3ef",ec="#8a8a86",lw=.8)); ax.text(x+w/2,y+h-2.6,t,ha="center",va="top",fontsize=8.5,fontweight="bold"); ax.text(x+w/2,y+h-7.6,b,ha="center",va="top",fontsize=7.5,linespacing=1.35)
box(0,23,27,20,"BUSI (779 images)","Repeated frames kept together\nTrain 564, validation 57\nTest 115: 97 lesion,\n18 normal")
box(36,23,28,20,"36 trainings","7 models × 3 seeds\n5 ablations × 3 seeds\nSame split, loss, schedule\nand augmentation")
box(73,23,27,20,"Internal test (BUSI)","Primary: lesion Dice, n = 97\nComposite vs 6 baselines\nComposite vs 5 variants\nFalse alarms, n = 18")
box(36,1,28,16,"BUS-BRA (external)","1,875 images, 1,064 patients\nNever used for training\nor model selection")
box(73,1,27,16,"External test (zero-shot)","Secondary: lesion Dice\nComposite vs 6 baselines\nSeparate Holm family")
for a,b in (((27.6,33),(35.4,33)),((64.6,33),(72.4,33)),((64.6,9),(72.4,9)),((64.6,27),(72.4,15))): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color="#52514e",lw=1))
save(f,"fig1")
# Fig 2: planned comparisons
f,a=plt.subplots(1,2,figsize=(7.4,2.9)); f.subplots_adjust(wspace=1.35,bottom=.28)
forest(a[0],srt(rd("1_primary_BUSI.csv"),O),"a  BUSI test (n = 97)",(-.19,.04)); forest(a[1],srt(rd("2_secondary_BUSBRA.csv"),O),"b  BUS-BRA, external (n = 1,875)",(-.19,.04))
for x in a: x.set_xlabel("Difference in lesion Dice\n(composite minus baseline)")
key(f,-.07); save(f,"fig2")
# Fig 3: ablation
A=["MATPUSeg_noPU","MATPUSeg_noDAG","MATPUSeg_noTF","MATPUSeg_noMCD","MATPUSeg_BCEDice"]
f,a=plt.subplots(1,2,figsize=(7.4,2.7)); f.subplots_adjust(wspace=1.5,bottom=.3)
forest(a[0],srt(rd("3_ablation_BUSI.csv"),A),"a  BUSI test (planned)",(-.16,.12)); forest(a[1],srt(rd("4_exploratory_ablation_BUSBRA.csv"),A),"b  BUS-BRA (exploratory)",(-.16,.12))
for x in a: x.set_xlabel("Difference in lesion Dice\n(composite minus variant)")
key(f,-.09); save(f,"fig3")
# Fig 4: Dice vs false alarms, every seed
r=pd.read_csv(R/"colab_output/runs_partAB.csv"); f,ax=plt.subplots(1,2,figsize=(7.2,3.2),sharey=False); f.subplots_adjust(wspace=.75)
M=["ResNet34UNet","UNetPP","UNet","AttUNet","ResUNet","PUUNet","MATPUSeg"]; col=lambda m:BL if m=="ResUNet" else OR if m in("PUUNet","MATPUSeg") else GR
for x,c,t,xl in ((ax[0],"busi_test.normal_fp_rate","a  Normal images with a false lesion","Share of the 18 normal images"),(ax[1],None,"b  Lesions missed completely","Share of BUS-BRA images with Dice 0")):
    for i,m in enumerate(M[::-1]):
        v=r[r.model==m][c].values if c else np.array([(pd.read_csv(R/f"colab_output/runs/{m}_s{s}/per_image_busbra.csv").dice==0).mean() for s in range(3)])
        x.plot([0,v.mean()],[i,i],color=col(m),lw=2,alpha=.45); x.plot(v,[i]*3,"o",color=col(m),ms=5,mec="white",mew=.6); x.plot(v.mean(),i,"|",color=INK,ms=13,mew=1.6); x.text(1.03,i,f"{100*v.mean():.0f}%",transform=x.get_yaxis_transform(),va="center",fontsize=8)
    x.set_yticks(range(7),[N[m] for m in M[::-1]]); x.tick_params(axis="y",length=0); x.set_title(t,loc="left",fontsize=9,fontweight="bold"); x.set_xlabel(xl); x.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0)); x.set_xlim(0,1.02 if c else .5); x.grid(axis="x",color="#e6e5e1",lw=.6); x.set_axisbelow(True)
save(f,"fig5")
# Fig 5: PU-UNet vs matched ResUNet by seed
e=rd("10_exploratory_PUUNet_vs_ResUNet.csv"); f,ax=plt.subplots(figsize=(4.6,3.1))
for j,(d,l) in enumerate((("BUSI","BUSI"),("BUSBRA","BUS-BRA"))):
    s=e[(e.dataset==d)&e.metric.str.startswith("dice_seed")]
    for a_,b_ in zip(s.ResUNet,s.PUUNet): ax.plot([j*3,j*3+1],[a_,b_],color="#b9b8b2",lw=1.5,zorder=1)
    ax.plot([j*3]*3,s.ResUNet,"o",color=BL,ms=8,mec="white",label="ResUNet" if j==0 else None); ax.plot([j*3+1]*3,s.PUUNet,"s",color=OR,ms=8,mec="white",label="PU-UNet" if j==0 else None)
ax.set_xticks([0,1,3,4],["ResUNet","PU-UNet"]*2); ax.set_xlim(-.6,4.6); ax.set_ylim(.46,.78); ax.text(.5,.768,"BUSI",ha="center",fontweight="bold"); ax.text(3.5,.768,"BUS-BRA",ha="center",fontweight="bold"); ax.set_ylabel("Mean lesion Dice of one trained model"); ax.grid(axis="y",color="#e6e5e1",lw=.6); ax.set_axisbelow(True); save(f,"fig4")
# Fig S1: validation Dice of the composite network in both stages
f,ax=plt.subplots(1,2,figsize=(7.2,2.8),sharey=True); f.subplots_adjust(wspace=.12)
for x,(q,t) in zip(ax,((H.parent/"rerun/results","a  First stage (78 validation images)"),(R,"b  Second stage (57 validation images)"))):
    for s,c,mk in ((0,OR,"o"),(1,BL,"s"),(2,GR,"D")):
        h=pd.read_csv(q/f"colab_output/runs/MATPUSeg_s{s}/history.csv"); x.plot(h.epoch+1,h.val_dice,color=c,lw=1.6,label=f"Seed {s}"); j=h.val_dice.idxmax(); x.plot(h.epoch[j]+1,h.val_dice[j],mk,color=c,ms=8,mec="white",mew=1)
    x.set_title(t,loc="left",fontsize=9,fontweight="bold"); x.set_xlim(0,100); x.set_ylim(0,.8); x.set_xlabel("Epoch"); x.grid(axis="y",color="#e6e5e1",lw=.6)
ax[0].set_ylabel("Validation Dice"); ax[1].legend(frameon=False,loc="lower right"); save(f,"figS1")
