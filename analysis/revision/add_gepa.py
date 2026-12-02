import json, numpy as np
from scipy import stats
M=['Qwen/Qwen2-7B-Instruct','Falcon3-7B-Instruct','Granite-3.2-8B-Instruct','Ministral-8B-Instruct-2410','Llama-3-8B-Instruct']
gepa={'refined_promise':[[.603,.586,.691,.687,.448],[.640,.735,.676,.735,.414],[.520,.676,.275,.679,.451],[.644,.663,.684,.654,.575],[.556,.696,.317,.634,.576]],
'promise_nfr':[[.852,.863,.845],[.838,.834,.841],[.833,.823,.840],[.854,.852,.856],[.812,.799,.821]],
'secreq':[[.960,.923,.983],[.966,.910,.994],[.892,.806,.945],[.943,.875,.981],[.902,.852,.931]]}
SUP={'promise_nfr':(102,148),'secreq':(75,129)}
print('consistency of GEPA averages:')
G={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
for d,rows in gepa.items():
  for m,r in zip(M,rows):
    avg,c=r[0],r[1:]
    calc=np.mean(c) if d=='refined_promise' else (SUP[d][0]*c[0]+SUP[d][1]*c[1])/sum(SUP[d])
    flag='' if abs(round(calc,3)-avg)<0.0015 else ' <-- MISMATCH'
    print(f' {d[:8]} {m[:10]:10} rep {avg:.3f} calc {calc:.4f}{flag}')
    G[(d,m,'GEPA')]=avg
json.dump({'|'.join(k):v for k,v in G.items()},open('corrected_gepa.json','w'),indent=1)
