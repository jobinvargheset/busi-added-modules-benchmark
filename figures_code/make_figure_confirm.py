"""Figure 9: operating point of the weighted loss in the confirmatory runs (reads theory/confirm)."""
import json,pathlib,numpy as np,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H=pathlib.Path(__file__).parent; D=H.parent/"theory/confirm"; R=json.load(open(D/"confirm_runs.json")); C=json.load(open(D/"confirm_results.json"))["models"]
plt.rcParams.update({"font.family":"Arial","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8a8a86","axes.linewidth":.8,"xtick.color":"#52514e","ytick.color":"#0b0b0b","pdf.fonttype":42})
BL,OR,GR,INK="#2a78d6","#eb6834","#8a8a86","#0b0b0b"; W=11.648235; TAU=W/(1+W)
M=["ResUNet","ResNet34UNet","MATPUSeg","PUUNet"]; N={"ResUNet":"ResUNet","ResNet34UNet":"ResNet34-UNet","MATPUSeg":"Composite","PUUNet":"PU-UNet","ResUNet_BCEDice":"ResUNet,\nBCE + Dice loss"}
f,a=plt.subplots(1,3,figsize=(7.4,2.9),gridspec_kw=dict(width_ratios=[1.25,1,1])); f.subplots_adjust(wspace=.72,bottom=.27,left=.07,right=.99,top=.9)
x=a[0]; mid=np.arange(.05,1,.1)
def fr(m):
    n=sum(np.array(R[f"{m}_s{s}"]["busi_test"]["bin_n"],float) for s in(3,4,5)); p=sum(np.array(R[f"{m}_s{s}"]["busi_test"]["bin_pos"],float) for s in(3,4,5)); return p.reshape(10,10).sum(1)/n.reshape(10,10).sum(1)
for m in M: x.plot(mid,fr(m),color=OR,lw=1.6,marker="o",ms=3.2,mec="white",mew=.4,label="Weighted loss (4 networks)" if m==M[0] else None)
x.plot(mid,fr("ResUNet_BCEDice"),color=BL,lw=1.8,marker="s",ms=4,mec="white",mew=.4,label="BCE + Dice loss (ResUNet)")
p=np.linspace(0,1,400); x.plot(p,p/(p+W*(1-p)),color=INK,lw=1,ls=":",label="Weighted BCE alone, theory")
x.axvline(.5,color=GR,lw=.9); x.axvline(TAU,color=GR,lw=.9,ls="--"); x.text(.49,.985,"0.5",ha="right",va="top",fontsize=7.5); x.text(TAU-.01,.985,"$\\tau$",ha="right",va="top",fontsize=9)
x.set_xlim(0,1); x.set_ylim(0,1); x.set_xlabel("Network output"); x.set_ylabel("Share of pixels inside a lesion"); x.set_title("a  Meaning of the output",loc="left",fontsize=9,fontweight="bold"); x.grid(axis="y",color="#e6e5e1",lw=.6); x.set_axisbelow(True)
x.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.2),handlelength=1.8,labelspacing=.25)
x=a[1]; L=M+["ResUNet_BCEDice"]; y=np.arange(len(L))[::-1]
for i,m in zip(y,L):
    u,v=C[m]["0.5"]["far"],C[m]["tau_w"]["far"]; x.plot([u,v],[i,i],color="#c9c8c2",lw=2,zorder=1); x.plot(u,i,"o",color=OR,ms=7,mec="white",label="Threshold 0.5" if i==y[0] else None); x.plot(v,i,"D",color=BL,ms=6,mec="white",label="Threshold $\\tau$" if i==y[0] else None)
    x.text(u+.05,i,f"{100*u:.0f}",va="center",fontsize=7.5); x.text(v-.05,i,f"{100*v:.0f}",va="center",ha="right",fontsize=7.5)
x.set_yticks(y,[N[m] for m in L]); x.set_xlim(0,1.15); x.set_xticks([0,.5,1],["0%","50%","100%"]); x.set_ylim(-.6,4.5)
x.set_title("b  False alarms",loc="left",fontsize=9,fontweight="bold"); x.set_xlabel("Normal images with a false lesion")
x=a[2]
for i,m in zip(y,L):
    for ds,c,mk,o,l in(("busi_test",BL,"o",.15,"BUSI"),("busbra",OR,"s",-.15,"BUS-BRA")):
        d,lo,hi=C[m]["change"][ds]; x.plot([lo,hi],[i+o]*2,color=c,lw=1.8); x.plot(d,i+o,mk,color=c,ms=5.5,mec="white",mew=.7,label=l if i==y[0] else None)
x.axvline(0,color="#52514e",lw=.8); x.axvline(-.02,color=GR,lw=.9,ls="--"); x.set_yticks(y,[N[m] for m in L]); x.set_ylim(-.6,4.5); x.set_xlim(-.135,.045); x.set_xticks([-.1,-.05,0],["−0.10","−0.05","0"])
x.set_title("c  Change in Dice",loc="left",fontsize=9,fontweight="bold"); x.set_xlabel("Dice at $\\tau$ minus Dice at 0.5")
for x in a[1:]: x.tick_params(axis="y",length=0); x.grid(axis="x",color="#e6e5e1",lw=.6); x.set_axisbelow(True); x.legend(frameon=False,fontsize=7,loc="upper center",bbox_to_anchor=(.4,-.2),ncol=2,columnspacing=1,handletextpad=.3)
for e in("png","pdf","tiff"): f.savefig(H/f"figures/fig_confirm.{e}",dpi=300 if e!="tiff" else 600,bbox_inches="tight",facecolor="white",**({"pil_kwargs":{"compression":"tiff_lzw"}} if e=="tiff" else {}))
