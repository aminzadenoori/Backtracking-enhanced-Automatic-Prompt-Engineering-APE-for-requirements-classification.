import json,numpy as np
from scipy import stats
M=['Qwen2','Falcon3','Granite3','Ministral','Llama3']; D=['SecReq','PROMISE_NFR','PROMISE_Refined']
# Table 9 / Table 11 (BT-APE-Uninformed) values used in current RQ2
old={'PROMISE_Refined':[.648,.606,.636,.528,.688],'PROMISE_NFR':[.852,.826,.847,.847,.797],'SecReq':[.944,.947,.858,.922,.909]}
G={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
full=['Qwen/Qwen2-7B-Instruct','Falcon3-7B-Instruct','Granite-3.2-8B-Instruct','Ministral-8B-Instruct-2410','Llama-3-8B-Instruct']
lab={'SecReq':'secreq','PROMISE_NFR':'promise_nfr','PROMISE_Refined':'refined_promise'}
new={d:[G[(lab[d],m,'BT-APE')] for m in full] for d in D}
def analyse(X,name):
    A=np.array([X[d] for d in D])            # rows datasets, cols LLMs
    print('\n##',name); print('values',{d:X[d] for d in D})
    sw=stats.shapiro(A.ravel()); print(f"Shapiro W={sw.statistic:.3f} p={sw.pvalue:.3f}")
    fd=stats.friedmanchisquare(*A)            # dataset effect, LLM blocks
    Wd=fd.statistic/(5*2); print(f"Dataset chi2(2)={fd.statistic:.2f} p={fd.pvalue:.4f} W={Wd:.2f}")
    fl=stats.friedmanchisquare(*A.T)          # LLM effect, dataset blocks
    Wl=fl.statistic/(3*4); print(f"LLM chi2(4)={fl.statistic:.2f} p={fl.pvalue:.3f} W={Wl:.2f}")
    print('dataset medians',{d:round(float(np.median(X[d])),3) for d in D})
    med={m:round(float(np.median(A[:,j])),3) for j,m in enumerate(M)}; print('LLM medians',med, 'spread',round(max(med.values())-min(med.values()),3))
    cells=sorted([(A[i,j],D[i],M[j]) for i in range(3) for j in range(5)],reverse=True)
    print('top5',[(c[1],c[2],round(c[0],3)) for c in cells[:5]]); print('bottom5',[(c[1],c[2],round(c[0],3)) for c in cells[::-1][:5]])
    for i,d in enumerate(D): print(d,'range',round(A[i].max()-A[i].min(),3), A[i].min().round(3),A[i].max().round(3))
    return Wl
analyse(old,'CURRENT (Table 9 = BT-APE-Uninformed of Table 11)')
Wl=analyse(new,'CONSISTENT WITH RQ1 (corrected Tables 3-5 BT-APE)')
# power by simulation: latent normal model, LLM shift scaled to give target expected W
rng=np.random.default_rng(0)
def sim(scale,reps=10000):
    eff=np.linspace(-1,1,5)*scale; Ws=[];rej=0
    for _ in range(reps):
        A=eff+rng.normal(size=(3,5)); s=stats.friedmanchisquare(*A.T)
        Ws.append(s.statistic/12); rej+=s.pvalue<0.05
    return np.mean(Ws),rej/reps
grid=[(s,*sim(s,3000)) for s in np.linspace(0,3,31)]
def power_at(W):
    s=min(grid,key=lambda g:abs(g[1]-W))[0]; mw,p=sim(s); return round(mw,2),round(p,2)
for W in [0.1,0.3,0.5,round(Wl,2)]: print('target W',W,'-> (achieved W, power)',power_at(W))
