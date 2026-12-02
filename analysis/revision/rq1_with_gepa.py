import json, numpy as np
from scipy import stats
G={tuple(k.split('|')):v for k,v in json.load(open('corrected_gepa.json')).items()}
M=['Qwen/Qwen2-7B-Instruct','Falcon3-7B-Instruct','Granite-3.2-8B-Instruct','Ministral-8B-Instruct-2410','Llama-3-8B-Instruct']
D=['refined_promise','promise_nfr','secreq']
fix={'Qwen/Qwen2-7B-Instruct':(.923,.983),'Falcon3-7B-Instruct':(.910,.994),'Granite-3.2-8B-Instruct':(.806,.945),'Ministral-8B-Instruct-2410':(.875,.981),'Llama-3-8B-Instruct':(.852,.931)}
for m,(a,b) in fix.items(): G[('secreq',m,'GEPA')]=round((75*a+129*b)/204,3)
G[('refined_promise','Granite-3.2-8B-Instruct','GEPA')]=round(np.mean([.676,.275,.679,.451]),3)
G[('refined_promise','Llama-3-8B-Instruct','GEPA')]=round(np.mean([.696,.317,.634,.576]),3)
json.dump({'|'.join(k):v for k,v in G.items()},open('corrected_gepa.json','w'),indent=1)
S=['Zero-shot','Few-shot','CoT','CoT + Few-shot','APE-PE2','GEPA','BT-APE']; C=S[:4]
cells=[(d,m) for d in D for m in M]
print('GEPA values:',[(d[:6],m[:6],G[(d,m,'GEPA')]) for d,m in cells])
def test(a,b,alt):
    d=np.array([G[(x,m,a)]-G[(x,m,b)] for x,m in cells]); ci=stats.t.interval(.95,14,d.mean(),stats.sem(d))
    nz=d[d!=0]; w=stats.wilcoxon(nz,alternative=alt); z=stats.norm.isf(w.pvalue if alt!='two-sided' else w.pvalue/2)
    return d.mean(),ci,w.pvalue,z/np.sqrt(len(nz)),(d>0).sum(),(d<0).sum(),(d==0).sum()
# RQ1 table: BT-APE vs each baseline incl. GEPA, one-sided greater as before for classical; two-sided for APE peers
res={}
for b in C: res[b]=test('BT-APE',b,'greater')
for b in ['APE-PE2','GEPA']: res[b]=test('BT-APE',b,'two-sided')
ps=[res[b][2] for b in S[:6]]; order=np.argsort(ps); adj=[0]*6; run=0
for k,i in enumerate(order): run=max(run,min(1,(6-k)*ps[i])); adj[i]=run
for b,a in zip(S[:6],adj):
    mu,ci,p,r,w,l,t=res[b]; print(f'BT vs {b:15} mean={mu:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.5f} holm={a:.4f} r={abs(r):.2f} W/L/T={w}/{l}/{t}')
mu,ci,p,r,w,l,t=test('GEPA','APE-PE2','two-sided'); print(f'GEPA vs PE2 mean={mu:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] p={p:.4f} r={abs(r):.2f} W/L/T={w}/{l}/{t}')
for d in D:
    print(d,'BT-GEPA', round(np.mean([G[(d,m,'BT-APE')]-G[(d,m,'GEPA')] for m in M]),4), 'PE2-GEPA',round(np.mean([G[(d,m,'APE-PE2')]-G[(d,m,'GEPA')] for m in M]),4))
print('\nbest per cell (7 strategies):')
cnt={}
for d,m in cells:
    v={s:G[(d,m,s)] for s in S}; top=max(v.values()); w=[s for s in S if v[s]==top]
    for s in w: cnt[s]=cnt.get(s,0)+1
    print(f' {d[:8]} {m[:10]:10} best={w} {top:.3f}  BT={v["BT-APE"]:.3f} GEPA={v["GEPA"]:.3f} PE2={v["APE-PE2"]:.3f} bestcls={max(v[c] for c in C):.3f}')
print(cnt)
print('BT >= best of all 6 others:',sum(G[(d,m,'BT-APE')]>=max(G[(d,m,s)] for s in S[:6]) for d,m in cells))
print('mean GEPA - best classical', round(np.mean([G[(d,m,'GEPA')]-max(G[(d,m,c)] for c in C) for d,m in cells]),4))
print('max overall', max((G[(d,m,s)],d,m,s) for d,m in cells for s in S))
