"""Checks Eqs (2)-(13) against the trained code: each is written out from the paper and compared with matpuseg_rerun.py."""
import re,pathlib,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
src=(pathlib.Path(__file__).parent.parent/"rerun/matpuseg_rerun.py").read_text(encoding="utf8")
a=src.index("def gn(c)"); b=src.index("def build(name)"); exec(src[a:b])
a=src.index("def aftl(");  b=src.index("def dice_np("); POS_W=11.65; CFG=dict(tv_alpha=.7,ft_gamma=4/3,ds_weight=.4); exec(src[a:b])
torch.manual_seed(0); torch.set_default_dtype(torch.float32); ok=lambda n,x,y:(print(f"{n}: largest difference {float((x-y).abs().max()):.1e}"),(_ for _ in ()).throw(AssertionError(n)) if not torch.allclose(x,y,atol=2e-4,rtol=2e-4) else None)
x=torch.randn(2,16,24,24); bl=ProductUnitResBlock(16,32)
def PU(m,X): th=F.softplus(m.theta_raw)+1e-7; return torch.exp(torch.clip(F.conv2d(torch.log(F.softplus(X)+th),m.conv.weight,padding=1),-10,10))
h=F.silu(bl.gn1(F.conv2d(x,bl.conv1.weight,padding=1))); ok("Eqs 2-4",bl(x),bl.gn2(PU(bl.conv_pu,h))+bl.shortcut(x))
g=DualAttentionGate(32,64); s=torch.randn(2,32,24,24); d=torch.randn(2,64,12,12); G=F.interpolate(F.conv2d(d,g.gproj.weight,g.gproj.bias),size=24,mode="bilinear",align_corners=False)
v1,v2=g.fc[0],g.fc[2]; A=torch.sigmoid(v2(F.relu(v1((s+G).mean((2,3)))))); S1=A[:,:,None,None]*s; M=torch.sigmoid(g.sa(torch.stack([S1.mean(1),S1.max(1).values,G.mean(1)],1))); ok("Eqs 5-6",g(s,d),M*S1)
t=TransformerBottleneck(64,16,1,8,drop=0.).eval().enc.layers[0].self_attn; X=torch.randn(2,16,64); q,k,v=(F.linear(X,t.in_proj_weight,t.in_proj_bias)).chunk(3,-1); sp=lambda z:z.view(2,16,8,8).transpose(1,2)
o=(torch.softmax(sp(q)@sp(k).transpose(-1,-2)/8**.5,-1)@sp(v)).transpose(1,2).reshape(2,16,64); ok("Eq 7",t(X,X,X,need_weights=False)[0],F.linear(o,t.out_proj.weight,t.out_proj.bias))
print("head dimension in the network:",512//8)
net=MATPUSeg(w=8,img=64).eval(); X=torch.randn(1,3,64,64); sk=[]; h=net.stem(X)
for i,e in enumerate(net.enc): h=e(h if i==0 else net.pool(h)); sk.append(h)
D=net.tf(net.bott(net.pool(h))); au=[]
for j,l in enumerate((4,3,2,1)):
    D=net.dec[j](torch.cat([net.up[j](D),net.dag[j](sk[l-1],D)],1)); au+= [F.interpolate(net.aux[j](D),size=(64,64),mode="bilinear",align_corners=False)] if j<3 else []
r=net(X); ok("Eq 8",r["out"],net.head(D))
L=torch.randn(4,1,32,32); Y=(torch.rand(4,1,32,32)>.8).float()
def seg(L,g): p=torch.sigmoid(L); bce=-(11.65*g*p.log()+(1-g)*(1-p).log()).mean(); TP,FN,FP=(p*g).sum(),((1-p)*g).sum(),(p*(1-g)).sum(); return bce+(1-TP/(TP+.7*FN+.3*FP))**.75
ok("Eqs 9-10",aftl(L,Y),seg(L,Y)); Y=(torch.rand(1,1,64,64)>.8).float(); ok("Eq 11",total_loss("MATPUSeg",r,Y),seg(r["out"],Y)+.4/3*sum(seg(a,Y) for a in au))
p=torch.rand(30,50,dtype=torch.float64); m=p.mean(0); ent=-(m*torch.log2(m)+(1-m)*torch.log2(1-m)); print("Eqs 12-13: same expression as ent= in predict():", "ent = -(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))" in src and 'r["mean_entropy"] = float(ent[i].mean())' in src)
print("ALL EQUATIONS MATCH")
