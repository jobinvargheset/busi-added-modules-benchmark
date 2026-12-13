"""Checks every formula of the theory section: closed forms by algebra, the operating point by direct minimisation, speckle by simulation."""
import numpy as np
from scipy.optimize import brentq
rng=np.random.default_rng(0); W=11.648235020765972; al=.7
# --- Tversky index identity
p=rng.random(5000); y=(rng.random(5000)<.1).astype(float); TP=(p*y).sum(); FN=((1-p)*y).sum(); FP=(p*(1-y)).sum()
assert abs(TP/(TP+al*FN+(1-al)*FP)-TP/(al*y.sum()+(1-al)*p.sum()))<1e-12
# --- combined loss on a population with known eta (expected counts): minimise by gradient descent on logits, then compare with the closed form
def solve(eta,w,use_tv=True):
    N=len(eta); G=eta.sum(); TI=.5
    for _ in range(4000):           # fixed point: q_i solves the stationarity condition for the current TI and D
        Pq=solve.P; D=al*G+(1-al)*Pq; lam=N*.75*(1-TI)**(-.25)/D if use_tv else 0.
        # (1-eta)/(1-q) - w eta/q = lam (eta-(1-al)TI)  -> quadratic in q; monotone, solved by bisection
        lo=np.full(N,1e-12); hi=np.full(N,1-1e-12)
        for _ in range(60):
            m=(lo+hi)/2; f=(1-eta)/(1-m)-w*eta/m-lam*(eta-(1-al)*TI); lo=np.where(f<0,m,lo); hi=np.where(f<0,hi,m)
        q=(lo+hi)/2; TIn=(q*eta).sum()/(al*G+(1-al)*q.sum())
        if abs(TIn-TI)+abs(q.sum()-Pq)/N<1e-10: break
        TI=.5*TI+.5*TIn; solve.P=.5*Pq+.5*q.sum()
    return q,TI,lam
for name,eta in(("beta .1,1",rng.beta(.1,1,20000)),("beta .3,3",rng.beta(.3,3,20000)),("mixture",np.r_[rng.beta(.2,8,18000),rng.beta(6,1.5,2000)])):
    solve.P=len(eta)*.1; q,TI,lam=solve(eta,W); qb=W*eta/(W*eta+1-eta)
    ec=(2+lam*(1-al)*TI)/(2*(1+W)+lam); o=np.argsort(eta); num=np.interp(.5,q[o],eta[o]); qh=np.interp(.5,eta[o],q[o])
    # independent check that q minimises the loss: random perturbations never lower it
    def L(q): return np.mean(-W*eta*np.log(q)-(1-eta)*np.log(1-q))+(1-(q*eta).sum()/(al*eta.sum()+(1-al)*q.sum()))**.75
    z=np.log(q/(1-q)); worse=min(L(1/(1+np.exp(-(z+s*rng.normal(size=len(z))))))-L(q) for s in(.001,.01,.1,1) for _ in range(20)); shift=min(L(1/(1+np.exp(-(z+s))))-L(q) for s in(-1,-.1,-.01,.01,.1,1))
    assert abs(num-ec)<2e-3 and worse>-1e-9 and shift>-1e-9 and ec<=max(1/(1+W),(1-al)*TI)+1e-9 and qh>=W/(1+W)-1e-3
    print(f"{name}: TI {TI:.3f} lam {lam:.1f} eta_c closed {ec:.4f} numerical {num:.4f} | BCE only {1/(1+W):.4f} | bound {max(1/(1+W),(1-al)*TI):.3f} | output at eta=0.5: {qh:.4f} >= tau_w {W/(1+W):.4f}")
# --- break-even share
D1,F1,D2,F2=.70,.8,.65,.4; pi=(D1-D2)/((D1-D2)+(F1-F2)); s=lambda d,f,x:(1-x)*d+x*(1-f); assert abs(s(D1,F1,pi)-s(D2,F2,pi))<1e-12
# --- speckle: product unit and convolution with the same positive weights, Rayleigh amplitude noise averaged over L looks
print("looks  contrast  CNR conv sim/theory   CNR product unit sim/theory   ratio PU/conv")
for Lk in(1,4,16,64):
    for c in(1.2,2.,4.):
        a=rng.random(9); a/=a.sum(); n=np.sqrt(np.stack([rng.exponential(1,(200000,9)) for _ in range(1)])[0]) if Lk==1 else np.mean([np.sqrt(rng.exponential(1,(200000,9))) for _ in range(Lk)],0)
        cv=n.std()/n.mean(); sl=np.log(n).std(); u=(a*n).sum(1); v=(a*np.log(n)).sum(1)
        cc=(c-1)*u.mean()/u.std(); pc=np.log(c)/v.std(); tc=(c-1)/(cv*np.linalg.norm(a)); tp=np.log(c)/(sl*np.linalg.norm(a))
        assert abs(cc/tc-1)<.02 and abs(pc/tp-1)<.02; print(f"{Lk:4d} {c:8.1f} {cc:10.2f}/{tc:.2f} {pc:15.2f}/{tp:.2f} {pc/cc:18.3f}")
x=rng.random((5,9))+.1; a=rng.normal(size=9); g=3.; assert np.allclose(np.exp((a*np.log(g*x)).sum(1)),g**a.sum()*np.exp((a*np.log(x)).sum(1)))
print("ALL CHECKS PASSED")
