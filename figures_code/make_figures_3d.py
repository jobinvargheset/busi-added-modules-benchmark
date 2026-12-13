"""3D figures. Fig 2: network drawn from the layer sizes in matpuseg_rerun.py. Fig 3: the functions of Eqs (1)-(3) and (10).
Fig 8: measured results (statistics/12_*.csv, 13_*.csv)."""
import pathlib,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon,FancyBboxPatch,Circle
from matplotlib.colors import LinearSegmentedColormap,to_rgb
H=pathlib.Path(__file__).parent; F=H/"figures"; T=H.parent/"rerun_grouped/results/statistics"
plt.rcParams.update({"font.family":"Arial","font.size":8,"axes.edgecolor":"#8a8a86","pdf.fonttype":42})
BL,OR,GR,AQ,VI="#2a78d6","#eb6834","#8a8a86","#1baf7a","#4a3aa7"; INK="#0b0b0b"; MU="#52514e"
SEQ=LinearSegmentedColormap.from_list("b",["#cde2fb","#86b6ef","#3987e5","#1c5cab","#0d366b"])
def save(f,n,**k):
    for e in ("png","pdf","tiff"): f.savefig(F/f"{n}.{e}",dpi=300 if e!="tiff" else 600,bbox_inches="tight",facecolor="white",**k,**({"pil_kwargs":{"compression":"tiff_lzw"}} if e=="tiff" else {}))
    plt.close(f)
mix=lambda c,t,w:tuple((1-w)*a+w*b for a,b in zip(to_rgb(c),to_rgb(t)))
# ---------- Fig 2
f,ax=plt.subplots(figsize=(7.4,5.5)); ax.set_xlim(0,148); ax.set_ylim(-2,112); ax.axis("off"); ax.set_aspect("equal")
hs={256:17,128:13.5,64:10.5,32:8,16:6}; th=lambda c:1.1+c**.5*.34
def box(x,y,px,ch,c,label=True,below=None):
    """Front-left corner x, centre y. Height and depth follow the spatial size, thickness follows the channels."""
    h=hs[px]; w=th(ch); d=h*.36; y0=y-h/2; e=dict(ec="white",lw=.7,joinstyle="round")
    ax.add_patch(Polygon([(x,y0),(x+w,y0),(x+w,y0+h),(x,y0+h)],fc=c,zorder=4,**e))
    ax.add_patch(Polygon([(x,y0+h),(x+w,y0+h),(x+w+d,y0+h+d*.6),(x+d,y0+h+d*.6)],fc=mix(c,"white",.45),zorder=4,**e))
    ax.add_patch(Polygon([(x+w,y0),(x+w+d,y0+d*.6),(x+w+d,y0+h+d*.6),(x+w,y0+h)],fc=mix(c,"black",.22),zorder=4,**e))
    if label: ax.text(x+w/2+d/2,y0-1.1,below or f"{px}² × {ch}",ha="center",va="top",fontsize=7,color=INK)
    return x+w+d,y
def arr(a,b,c=MU,ls="-",lw=1): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8),zorder=3)
Y=[89,65.5,44.5,26]; EX=[21,28,35,42]; DX=[103,96,89,82]; PX=[256,128,64,32]; CH=[32,64,128,256]
r0=box(1,Y[0],256,3,GR,below="Input\n256² × 3"); s0=box(11.5,Y[0],256,32,mix(GR,"white",.35),below="Stem\n256² × 32")
E=[box(EX[i],Y[i],PX[i],CH[i],BL,False) for i in range(4)]
for i in (1,2,3): ax.text(EX[i]-1.3,Y[i],f"Level {i+1}\n{PX[i]}² × {CH[i]}",ha="right",va="center",fontsize=7)
for x0 in (EX[0],DX[0]): ax.text(x0+4.5,Y[0]+13,"Level 1\n256² × 32",ha="center",va="bottom",fontsize=7)
b=box(52,9,16,512,BL,below="Bottleneck\n16² × 512"); t=box(70,9,16,512,VI)
D=[box(DX[i],Y[i],PX[i],CH[i],BL,False) for i in range(4)]
for i in (1,2,3): ax.text(D[i][0]+1.5,Y[i]+1,f"{PX[i]}² × {CH[i]}",va="bottom",fontsize=7)
bot=lambda i:Y[i]-hs[PX[i]]/2-.7
top=lambda i:Y[i]+hs[PX[i]]/2+hs[PX[i]]*.216+.6
cx=lambda X,i:X[i]+th(CH[i])/2+hs[PX[i]]*.18
for i in range(3): arr((cx(EX,i),bot(i)),(cx(EX,i+1),top(i+1)))
for i in (3,2,1): arr((cx(DX,i),top(i)),(cx(DX,i-1),bot(i-1)))
arr((cx(EX,3),bot(3)),(56,14.3)); arr((b[0]+.2,9),(70-.5,9)); arr((t[0]-3,14.3),(cx(DX,3),bot(3)))
for i in range(4):                      # skips with gates
    gx=67; arr((E[i][0]+.5,Y[i]),(gx-3,Y[i]),c=AQ,lw=1.3); arr((gx+3,Y[i]),(DX[i]-.6,Y[i]),c=AQ,lw=1.3)
    ax.add_patch(Polygon([(gx-3,Y[i]),(gx,Y[i]+3),(gx+3,Y[i]),(gx,Y[i]-3)],fc=AQ,ec="white",lw=.8,zorder=5)); ax.text(gx,Y[i]+4,"Gate",ha="center",fontsize=7,color=INK)
o=box(126,Y[0],256,1,OR,below="Output\n256² × 1"); arr((D[0][0]+.3,Y[0]),(125.6,Y[0])); ax.text((D[0][0]+125.6)/2,Y[0]+1.4,"MC\ndropout",ha="center",va="bottom",fontsize=7)
for i in (1,2,3): arr((D[i][0]+.3,Y[i]),(121.5,Y[i]),c=OR,ls="-"); ax.text(122.5,Y[i],f"Auxiliary\noutput {4-i}",va="center",fontsize=7)
ax.text(EX[0]+4.5,109.3,"Encoder",ha="center",fontsize=9,fontweight="bold"); ax.text(DX[0]+4.5,109.3,"Decoder",ha="center",fontsize=9,fontweight="bold")
for k,(c,l,mk) in enumerate(((BL,"Product-unit residual block","s"),(VI,"Transformer encoder (2 layers, 8 heads)","s"),(AQ,"Dual attention gate on skip connection","D"),(OR,"Output layers","s"))): ax.plot(100,17.5-5*k,mk,color=c,ms=6); ax.text(102.5,17.5-5*k,l,va="center",fontsize=7.2)
save(f,"fig_arch")
# ---------- Fig 3
def clean(ax,el,az):
    ax.view_init(el,az); ax.set_box_aspect((1,1,.8),zoom=.9)
    for a in (ax.xaxis,ax.yaxis,ax.zaxis): a.set_pane_color((1,1,1,0)); a._axinfo["grid"].update(color="#dddcd7",linewidth=.5); a.line.set_color("#8a8a86")
    ax.tick_params(labelsize=7,pad=-1,colors=MU)
sp=lambda x:np.log1p(np.exp(x)); th0=sp(0)+1e-7
g=np.linspace(-3,3,61); X,Yy=np.meshgrid(g,g); pu=np.exp(np.clip(np.log(sp(X)+th0)+np.log(sp(Yy)+th0),-10,10)); assert np.allclose(pu,(sp(X)+th0)*(sp(Yy)+th0))
f=plt.figure(figsize=(7.4,2.75)); kw=dict(cmap=SEQ,rstride=2,cstride=2,lw=.25,edgecolor="white",antialiased=True)
for k,(Z,t,zl) in enumerate(((X+Yy,"a  Ordinary convolution","Output"),(pu,"b  Product unit","Output"))):
    a=f.add_subplot(1,3,k+1,projection="3d"); a.plot_surface(X,Yy,Z,**kw); lo=Z.min()-.35*(Z.max()-Z.min()); a.contour(X,Yy,Z,8,zdir="z",offset=lo,cmap=SEQ,linewidths=.8); a.set_zlim(lo,Z.max()); clean(a,24,-128)
    a.set_xticks([-3,0,3]); a.set_yticks([-3,0,3]); a.set_xlabel("Input 1",labelpad=-6,fontsize=8); a.set_ylabel("Input 2",labelpad=-6,fontsize=8); a.set_zticks([[-6,0,6],[0,5,10]][k]); a.set_zlabel(zl,labelpad=-7,fontsize=8); a.set_title(t,fontsize=9,fontweight="bold",y=.97)
m=np.linspace(0,1,61); Mi,Fa=np.meshgrid(m,m); ti=(1-Mi)/((1-Mi)+.7*Mi+.3*Fa); P=(1-ti)**.75
a=f.add_subplot(1,3,3,projection="3d"); a.plot_surface(Mi,Fa,P,**kw); a.contour(Mi,Fa,P,8,zdir="z",offset=-.4,cmap=SEQ,linewidths=.8); a.set_zlim(-.4,1); clean(a,24,-128)
a.set_xticks([0,.5,1]); a.set_yticks([0,.5,1]); a.set_zticks([0,.5,1]); a.set_xlabel("Missed area",labelpad=-6,fontsize=8); a.set_ylabel("False area",labelpad=-6,fontsize=8); a.set_zlabel("Penalty",labelpad=-7,fontsize=8); a.set_title("c  Focal Tversky term",fontsize=9,fontweight="bold",y=.97)
f.subplots_adjust(left=.0,right=.96,wspace=.12); save(f,"fig_surf",pad_inches=.15)
print("penalty: all missed %.3f, half missed %.3f, half false %.3f"%(P[0,-1],P[0,30],P[30,0]))
# ---------- Fig 8
N={"ResUNet":"ResUNet","MATPUSeg":"Composite","PUUNet":"PU-UNet","ResNet34UNet":"ResNet34-UNet","UNetPP":"U-Net++","AttUNet":"Attention U-Net","UNet":"U-Net"}
t=pd.read_csv(T/"12_exploratory_BUSBRA_by_size.csv",index_col=0).loc[list(N)[::-1]]
f=plt.figure(figsize=(7.4,3.7)); a=f.add_axes([-.03,.0,.54,.95],projection="3d")
Z=t.values; nm=plt.Normalize(.25,.75); pass
for i in range(7):
    for j in range(5): c=SEQ(nm(Z[i,j])); a.bar3d(j-.3,i-.27,0,.6,.54,Z[i,j],color=[c,mix(c[:3],"white",.4),c,c,mix(c[:3],"black",.18),mix(c[:3],"black",.18)],edgecolor="white",linewidth=.35,shade=False)
clean(a,34,-56); a.set_box_aspect((1,1.3,.7),zoom=.9)
a.set_xticks(range(5),["1","2","3","4","5"]); a.set_yticks(range(7),[N[k] for k in t.index],ha="left",va="center"); a.tick_params(axis="y",pad=-3,labelsize=7); a.set_zlim(0,.75); a.set_zticks([0,.25,.5,.75])
a.set_xlabel("Lesion size (fifths, small to large)",labelpad=-4,fontsize=8); a.set_zlabel("Mean Dice",labelpad=-4,fontsize=8); f.text(.02,.95,"a  Dice by lesion size, BUS-BRA",fontsize=9,fontweight="bold")
o=pd.read_csv(T/"13_operating_points.csv"); a=f.add_axes([.5,.0,.47,.95],projection="3d"); co=lambda k:BL if k=="ResUNet" else OR if k in("PUUNet","MATPUSeg") else GR
mk={"ResUNet":"o","MATPUSeg":"s","PUUNet":"^"}
off={"ResUNet":(0,9),"MATPUSeg":(0,9),"PUUNet":(0,9),"ResNet34UNet":(6,-12),"UNetPP":(0,9),"AttUNet":(0,9),"UNet":(0,9)}
clean(a,18,-22); a.set_box_aspect((1,1.1,.85),zoom=.95); a.set_xlim(.4,.7); a.set_ylim(.6,.8); a.set_zlim(0,1.05); a.set_xticks([.4,.5,.6,.7]); a.set_yticks([.6,.7,.8]); a.set_zticks([0,.5,1],["0%","50%","100%"])
for k in N:
    d=o[o.model==k]; c=co(k); x,y,z=d.busbra.mean(),d.busi.mean(),d.fa.mean()
    a.plot([x,x],[y,y],[0,z],color=c,lw=1.1,alpha=.7); a.scatter([x],[y],[0],color=c,s=6,alpha=.6,depthshade=False)
    a.scatter([x],[y],[z],color=c,marker=mk.get(k,"D"),s=46,edgecolor="white",linewidths=.8,depthshade=False)
    side={"PUUNet":"left","ResNet34UNet":"left","AttUNet":"left","UNetPP":"left"}.get(k); a.text(x,y,z+(0 if side else .06),("   " if side else "")+N[k],fontsize=7.2,ha=side or "center",va="center" if side else "bottom",color=INK,zorder=20,path_effects=[pe.withStroke(linewidth=2.2,foreground="white")])
a.set_xlabel("Dice, BUS-BRA",labelpad=-4,fontsize=8); a.set_ylabel("Dice, BUSI",labelpad=-4,fontsize=8); a.set_zlabel("False alarms",labelpad=-3,fontsize=8); f.text(.53,.95,"b  Accuracy and false alarms",fontsize=9,fontweight="bold")
save(f,"fig_3d",pad_inches=.12)
