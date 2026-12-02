import numpy as np, itertools, json
from scipy import stats
D=['secreq','promise_nfr','refined_promise']
full=['Qwen/Qwen2-7B-Instruct','Falcon3-7B-Instruct','Granite-3.2-8B-Instruct','Ministral-8B-Instruct-2410','Llama-3-8B-Instruct']
G={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
new=np.array([[G[(d,m,'BT-APE')] for m in full] for d in D])
old=np.array([[.944,.947,.858,.922,.909],[.852,.826,.847,.847,.797],[.648,.606,.636,.528,.688]])
def Q(R):  # Friedman stat from rank matrix (blocks x k), no ties
    b,k=R.shape; S=R.sum(0); return 12/(b*k*(k+1))*(S**2).sum()-3*b*(k+1)
def exact_llm():  # null distribution, k=5,b=3, first block fixed
    base=np.arange(1,6); perms=list(itertools.permutations(base))
    return np.array([Q(np.array([base,p1,p2])) for p1 in perms for p2 in perms])
null5=exact_llm()
def exact_p(A,null):
    R=np.array([stats.rankdata(r) for r in A]); q=Q(R); return q, (null>=q-1e-9).mean()
for nm,A in [('old',old),('new',new)]:
    q,p=exact_p(A,null5); print(nm,'LLM effect: Q=%.2f exact p=%.4f W=%.2f'%(q,p,q/12))
# dataset effect exact: k=3,b=5
base=np.arange(1,4); perms=list(itertools.permutations(base))
null3=np.array([Q(np.array([base,*ps])) for ps in itertools.product(perms,repeat=4)])
q,p=exact_p(new.T,null3); print('dataset effect exact: Q=%.1f p=%.4f'%(q,p))
crit=np.quantile(null5,0.95); print('exact 5% crit value for k=5,b=3 approx', crit, 'P(null>=crit)', (null5>=crit).mean())
# exact-level rejection region: smallest c with P(Q>=c)<=0.05
cs=np.unique(null5); c=min(x for x in cs if (null5>=x-1e-9).mean()<=0.05); print('reject if Q>=',round(c,2),'size',round((null5>=c-1e-9).mean(),4))
rng=np.random.default_rng(1)
def sim(delta,reps=20000):
    eff=np.linspace(-1,1,5)*delta; W=[];rej=0
    for _ in range(reps):
        A=eff+rng.normal(size=(3,5)); R=np.array([stats.rankdata(r) for r in A]); q=Q(R)
        W.append(q/12); rej+= q>=c-1e-9
    return np.mean(W),rej/reps
res=[(d,*sim(d,4000)) for d in np.linspace(0,4,41)]
json.dump([list(map(float,r)) for r in res],open('powercurve.json','w'))
for t in [0.5,0.6,0.7,0.78,0.9]:
    d=min(res,key=lambda r:abs(r[1]-t))[0]; w,pw=sim(d); print(f'expected W {w:.2f} -> power {pw:.2f} (delta={d:.1f})')
