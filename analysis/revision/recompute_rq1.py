import json, numpy as np
from scipy import stats
T=json.load(open('tables.json'))
SUP={'promise_nfr':(102,148),'secreq':(75,129)}   # 40% stratified test split
def corrected(lab,r):
    c=r['cls']
    if lab=='refined_promise': return sum(c)/4
    a,b=SUP[lab]; return (a*c[0]+b*c[1])/(a+b)
strats=['Zero-shot','Few-shot','CoT','CoT + Few-shot','APE-PE2','BT-APE']
def grid(kind):
    g={}
    for lab,rows in T.items():
        for r in rows:
            v=r['avg'] if kind=='reported' else corrected(lab,r)
            if kind=='corrected': v=round(v,3)
            g[(lab,r['model'],r['strategy'])]=v
    return g
def table6(g,label):
    print('\n###',label)
    keys=sorted({(l,m) for l,m,s in g})
    ps=[];out=[]
    for s in strats[:-1]:
        d=np.array([g[(l,m,'BT-APE')]-g[(l,m,s)] for l,m in keys])
        n=len(d); ci=stats.t.interval(.95,n-1,loc=d.mean(),scale=stats.sem(d))
        w=stats.wilcoxon(d,alternative='greater')
        # effect size r from normal approx
        dd=d[d!=0]; nn=len(dd); z=stats.norm.isf(w.pvalue) if w.pvalue<1 else 0
        r=z/np.sqrt(nn) if nn else 0
        out.append([s,n,d.mean(),ci,w.pvalue,r,(d>0).sum(),(d<0).sum(),(d==0).sum()])
        ps.append(w.pvalue)
    # Holm
    order=np.argsort(ps); adj=[0]*len(ps); m=len(ps); run=0
    for k,i in enumerate(order): run=max(run,min(1,(m-k)*ps[i])); adj[i]=run
    for o,a in zip(out,adj):
        s,n,mu,ci,p,r,w,l,t=o
        print(f"{s:15} n={n} meanΔ={mu:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.5f} p_holm={a:.5f} r={r:.2f}  BT wins/losses/ties {w}/{l}/{t}")
    for lab in ['refined_promise','promise_nfr','secreq']:
        print(' ',lab,' '.join(f"{s}:{np.mean([g[(lab,m,'BT-APE')]-g[(lab,m,s)] for l,m in keys if l==lab]):+.4f}" for s in strats[:-1]))
table6(grid('reported'),'from REPORTED averages (what the paper used?)')
table6(grid('corrected'),'from CORRECTED weighted averages')
json.dump({'|'.join(k):v for k,v in grid('corrected').items()},open('corrected.json','w'),indent=1)
