"""V15: reproducible three-state search with domain and grid validation.

Run: python code/three_state_v15.py
The piecewise potential, equilibrium start, two triangular pulses, 20-unit
deadline, right-well target and Mark's left-to-right MFPT matching are retained.
The finite-volume generator obeys detailed balance; BDF2 time stepping removes
the leading backward-Euler bias. Results are finite-family search candidates.
No model or biological parameters are fitted.
"""
from pathlib import Path
import csv, json, math, time, os
import numpy as np
from scipy.optimize import bisect, brentq, minimize_scalar
from numba import njit, prange

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; DATA.mkdir(exist_ok=True)
RATIOS=np.geomspace(.02,50,15)
TARGET=.90; TAU=20.; KWALL=50.
DX_TUNE=.01; DT_TUNE=.005
DX_FINAL=.005; DT_FINAL=.00125
LEFT=-2.5; RIGHT=5.
MC_DT=.00025; MC_BATCHES=6; MC_N=2000

def u2(w): return 5*(w*w-1)**2

def u3(w,ul,ur):
    return np.where(w < -1,50*(w+1)**2,
           np.where(w < 0,16*ul*w*w*(w+1)**2,
           np.where(w <= 1,16*ur*w*w*(w-1)**2,50*(w-1)**2)))

def mfpt(u,args=()):
    # Preserve Mark's quadrature and first-passage definition.
    w=np.linspace(-3,1,10000);h=w[1]-w[0]
    v=u(w,*args);v=np.clip(v-v.min(),None,500)
    inner=np.cumsum(np.exp(-v))*h
    i0=np.searchsorted(w,-1.);i1=np.searchsorted(w,1.)
    return float(np.trapezoid((np.exp(v)*inner)[i0:i1+1],w[i0:i1+1]))

@njit(cache=False)
def bern(z):
    if abs(z)<1e-6:return 1-z/2+z*z/12
    if z>50:return z*math.exp(-z)
    if z < -50:return -z
    return z/math.expm1(z)

@njit(cache=False)
def control(t,l1,l2,staged):
    if not staged:return l1*(t/10 if t<=10 else (20-t)/10)
    if t<=10:return l1*(t/5 if t<=5 else (10-t)/5)
    return l2*((t-10)/5 if t<=15 else (20-t)/5)

@njit(cache=False)
def propagate(w,u,p0,dt,l1,l2,staged,threshold):
    n=len(w);h=w[1]-w[0];steps=round(TAU/dt)
    p=p0.copy();prev=p0.copy();rhs=np.empty(n)
    lower=np.empty(n-1);upper=np.empty(n-1);diag=np.empty(n)
    cp=np.empty(n-1);dp=np.empty(n);pn=np.empty(n)
    mw=0.;e0=0.;W=0.;boundary=0.;min_p=0.
    for i in range(n):mw+=p[i]*w[i];e0+=p[i]*u[i]
    for k in range(steps):
        la=control(k*dt,l1,l2,staged);lb=control((k+1)*dt,l1,l2,staged)
        if k==0:
            coeff=dt;lm=.5*(la+lb)
            for i in range(n):rhs[i]=p[i]
        else:
            coeff=2*dt/3;lm=lb
            for i in range(n):rhs[i]=(4*p[i]-prev[i])/3
        for i in range(n):diag[i]=1.
        for i in range(n-1):
            z=u[i+1]-u[i]-lm*h;bf=bern(z);rf=bf/(h*h);rb=(bf+z)/(h*h)
            diag[i]+=coeff*rf;diag[i+1]+=coeff*rb
            upper[i]=-coeff*rb;lower[i]=-coeff*rf
        cp[0]=upper[0]/diag[0];dp[0]=rhs[0]/diag[0]
        for i in range(1,n-1):
            den=diag[i]-lower[i-1]*cp[i-1]
            cp[i]=upper[i]/den;dp[i]=(rhs[i]-lower[i-1]*dp[i-1])/den
        dp[n-1]=(rhs[n-1]-lower[n-2]*dp[n-2])/(diag[n-1]-lower[n-2]*cp[n-2])
        pn[n-1]=dp[n-1]
        for i in range(n-2,-1,-1):pn[i]=dp[i]-cp[i]*pn[i+1]
        mass=0.;mnew=0.
        for i in range(n):
            if pn[i]<min_p:min_p=pn[i]
            # Clip numerical roundoff only; reject significant negative mass below.
            if pn[i]<0:pn[i]=0.
            mass+=pn[i]
        for i in range(n):pn[i]/=mass;mnew+=pn[i]*w[i]
        bmass=0.
        for i in range(5):bmass+=pn[i]+pn[n-1-i]
        if bmass>boundary:boundary=bmass
        W-=.5*(mw+mnew)*(lb-la);mw=mnew
        tmp=prev;prev=p;p=pn;pn=tmp
    ef=0.;success=0.
    for i in range(n):
        ef+=p[i]*u[i]
        # Integrate the target across finite-volume cells, including threshold cells.
        frac=max(0.,min(1.,(w[i]+h/2-threshold)/h))
        success+=p[i]*frac
    return success,W,W-(ef-e0),boundary,min_p

def evaluate(ul,ur,l1,l2,dx,dt,staged=True,right=RIGHT):
    w=np.linspace(LEFT,right,round((right-LEFT)/dx)+1)
    u=u3(w,ul,ur) if staged else u2(w)
    p=np.where(np.abs(w)<=2,np.exp(-(u-u.min())),0);p/=p.sum()
    ans=propagate(w,u,p,dt,l1,l2,staged,.5 if staged else 0.)
    if ans[4]<-1e-10:raise RuntimeError(f'Negative FP probability: {ans[4]}')
    return ans

def tune_l2(ul,ur,l1,dx,dt,trace=None):
    cache={}
    def f(l2):
        key=float(l2)
        if key not in cache:
            cache[key]=evaluate(ul,ur,l1,l2,dx,dt)
            if trace is not None:trace.append(dict(lam1=l1,lam2=l2,p=cache[key][0],Q=cache[key][2],dx=dx,dt=dt))
        return cache[key][0]-TARGET
    f0=f(0);fmax=f(280)
    if f0>0 or fmax<0:return None
    lm=brentq(f,0,280,xtol=1e-5,rtol=1e-8)
    ans=cache.get(lm)
    if ans is None:ans=evaluate(ul,ur,l1,lm,dx,dt)
    return lm,ans

def search(ul,ur,trace):
    cache={}
    def objective(l1):
        key=round(float(l1),8)
        if key not in cache:cache[key]=tune_l2(ul,ur,key,DX_TUNE,DT_TUNE,trace)
        ans=cache[key]
        return ans[1][2] if ans else 1e6
    grid=np.array([0,.5,1,2,3,4,6,8,12,20,32.])
    scores=[objective(x) for x in grid];i=int(np.argmin(scores))
    lo=grid[max(0,i-1)];hi=grid[min(len(grid)-1,i+1)]
    opt=minimize_scalar(objective,bounds=(lo,hi),method='bounded',options={'xatol':.025})
    candidates=[(scores[i],float(grid[i])),(opt.fun,float(opt.x))]
    l1=min(candidates)[1]
    # Search the fine grid locally too, rather than only retuning lambda2.
    fine_candidates=[]
    for l in sorted(set([l1,max(0,l1-.1),l1+.1])):
        ans=tune_l2(ul,ur,l,DX_FINAL,DT_FINAL,trace)
        if ans:fine_candidates.append((ans[1][2],l,ans))
    _,l1,ans=min(fine_candidates)
    return l1,ans[0],ans[1]

@njit(cache=False)
def potential_scalar(w,ul,ur,staged):
    if not staged:return 5*(w*w-1)**2
    if w < -1:return 50*(w+1)**2
    if w < 0:return 16*ul*w*w*(w+1)**2
    if w <= 1:return 16*ur*w*w*(w-1)**2
    return 50*(w-1)**2

@njit(cache=False)
def gradient(w,ul,ur,staged):
    if not staged:return 20*w*(w*w-1)
    if w < -1:return 100*(w+1)
    if w < 0:return 16*ul*(4*w**3+6*w*w+2*w)
    if w<=1:return 16*ur*(4*w**3-6*w*w+2*w)
    return 100*(w-1)

@njit(parallel=True,cache=False)
def mc(w0,ul,ur,l1,l2,staged,dt,seed):
    n=len(w0);ws=np.empty(n);qs=np.empty(n);ss=np.empty(n)
    for j in prange(n):
        np.random.seed(seed+104729*j);w=w0[j];ui=potential_scalar(w,ul,ur,staged);W=0.
        for k in range(round(TAU/dt)):
            la=control(k*dt,l1,l2,staged);lb=control((k+1)*dt,l1,l2,staged)
            wn=w+(-gradient(w,ul,ur,staged)+la)*dt+math.sqrt(2*dt)*np.random.randn()
            W-=.5*(w+wn)*(lb-la);w=wn
        ws[j]=W;qs[j]=W-(potential_scalar(w,ul,ur,staged)-ui)
        ss[j]=1. if w>(.5 if staged else 0.) else 0.
    return ss,ws,qs

def sample(ul,ur,staged,n,rng):
    arr=[];count=0
    while count<n:
        x=rng.uniform(-2,2,max(2000,2*(n-count)))
        v=u3(x,ul,ur) if staged else u2(x)
        got=x[rng.random(len(x))<np.exp(-v)]
        arr.append(got);count+=len(got)
    return np.concatenate(arr)[:n]

def validate_mc(ul,ur,l1,l2,staged,index,dt=MC_DT):
    batches=[];qsum=qsum2=0.;wsum=wsum2=0.;success=0.
    for b in range(MC_BATCHES):
        seed=815000+index*10000+b*100
        w0=sample(ul,ur,staged,MC_N,np.random.default_rng(seed))
        s,w,q=mc(w0,ul,ur,l1,l2,staged,dt,seed+17)
        batches.append((s.mean(),w.mean(),q.mean()))
        success+=s.sum();qsum+=q.sum();qsum2+=(q*q).sum();wsum+=w.sum();wsum2+=(w*w).sum()
    n=MC_BATCHES*MC_N;p=success/n;qm=qsum/n;wm=wsum/n
    return dict(p_mc=p,p_mc_se=math.sqrt(p*(1-p)/n),Q_mc=qm,
                Q_mc_se=math.sqrt(max(0,(qsum2-n*qm*qm)/(n-1))/n),
                Q_mc_batch_sd=float(np.std(np.array(batches)[:,2],ddof=1)),W_mc=wm,
                mc_n=n,mc_dt=dt)

def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (DATA/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    started=time.time();trace_all=[];validation=[];rows=[]
    print('V15: expanded-domain BDF2, full 15-ratio finite search',flush=True)
    target=mfpt(u2)
    def f(l):return evaluate(0,0,l,0,DX_FINAL,DT_FINAL,False)[0]-TARGET
    lam=brentq(f,0,12,xtol=1e-6);ans=evaluate(0,0,lam,0,DX_FINAL,DT_FINAL,False)
    base=dict(mfpt_target=target,lam=lam,p_fp=ans[0],W_fp=ans[1],Q_fp=ans[2])
    base.update(validate_mc(0,0,lam,0,False,20));write('two_state_v15.csv',[base])
    for i,ratio in enumerate(RATIOS):
        ur=bisect(lambda x:mfpt(u3,(ratio*x,x))-target,.01,50,xtol=1e-8);ul=ratio*ur
        trace=[];l1,l2,ans=search(ul,ur,trace)
        check=evaluate(ul,ur,l1,l2,DX_FINAL/2,DT_FINAL/2)
        extended=evaluate(ul,ur,l1,l2,DX_FINAL,DT_FINAL,right=6.)
        validation.append(dict(ratio=ratio,kind='refined',dx=DX_FINAL/2,dt=DT_FINAL/2,right=5.,p=check[0],Q=check[2],delta_p=check[0]-ans[0],delta_Q=check[2]-ans[2]))
        validation.append(dict(ratio=ratio,kind='extended_domain',dx=DX_FINAL,dt=DT_FINAL,right=6.,p=extended[0],Q=extended[2],delta_p=extended[0]-ans[0],delta_Q=extended[2]-ans[2]))
        if abs(check[2]-ans[2])>.01 or abs(check[0]-ans[0])>.001:
            raise RuntimeError(f'Grid convergence failed at ratio={ratio}: {ans} vs {check}')
        if abs(extended[2]-ans[2])>1e-5 or ans[3]>1e-8:
            raise RuntimeError(f'Domain convergence failed at ratio={ratio}')
        row=dict(ratio=ratio,UL=ul,UR=ur,mfpt=mfpt(u3,(ul,ur)),lam1=l1,lam2=l2,p_fp=ans[0],W_fp=ans[1],Q_fp=ans[2],Q_minus_two_fp=ans[2]-base['Q_fp'],boundary_mass_max=ans[3])
        if i in {0,3,6,7,11,14}:row.update(validate_mc(ul,ur,l1,l2,True,i))
        rows.append(row)
        trace_all.extend(dict(ratio=ratio,**r) for r in trace)
        write('three_state_v15.csv',rows);write('three_state_validation_v15.csv',validation);write('three_state_tuning_v15.csv',trace_all)
        print(f'[{i+1}/15] ratio={ratio:.5g}, lambda=({l1:.4f},{l2:.4f}), p={ans[0]:.6f}, Q={ans[2]:.6f}, dQ_grid={check[2]-ans[2]:.6g}',flush=True)
    # Independent Monte Carlo time-step check at the strongest-control point.
    r=rows[-1]
    mc_check=validate_mc(r['UL'],r['UR'],r['lam1'],r['lam2'],True,40,MC_DT/2)
    write('three_state_mc_timestep_v15.csv',[dict(ratio=50.,**mc_check)])
    meta=dict(scheme='Scharfetter-Gummel finite volume, BDF2 after one backward-Euler startup step',
              domain=[LEFT,RIGHT],extended_right=6.,dx_tune=DX_TUNE,dt_tune=DT_TUNE,
              dx_final=DX_FINAL,dt_final=DT_FINAL,dx_validation=DX_FINAL/2,dt_validation=DT_FINAL/2,
              target_p=TARGET,tau_write=TAU,mfpt_target=target,mc_batches=MC_BATCHES,mc_per_batch=MC_N,
              mc_dt=MC_DT,elapsed_seconds=time.time()-started,global_optimum_proved=False)
    (DATA/'meta_three_state_v15.json').write_text(json.dumps(meta,indent=2))
    print('Finished V15 three-state run',meta['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
