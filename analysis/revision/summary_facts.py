import json
G={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
S=['Zero-shot','Few-shot','CoT','CoT + Few-shot','APE-PE2','BT-APE']; C=S[:4]
M=['Qwen/Qwen2-7B-Instruct','Falcon3-7B-Instruct','Granite-3.2-8B-Instruct','Ministral-8B-Instruct-2410','Llama-3-8B-Instruct']
tot={'bt_best':0,'pe2_best':0,'cls_best':0,'bt_ge_cls':0,'ape_top':0}
gains=[];short=[]
for d in ['refined_promise','promise_nfr','secreq']:
    print('==',d)
    for m in M:
        v={s:G[(d,m,s)] for s in S}
        best=max(S,key=lambda s:(v[s], s=='BT-APE'))
        bc=max(C,key=lambda s:v[s])
        bt=v['BT-APE']
        ties=[s for s in S if v[s]==v[best]]
        print(f"{m[:14]:14} " + ' '.join(f"{s[:6]}={v[s]:.3f}" for s in S) + f" | best={ties} BT-PE2={bt-v['APE-PE2']:+.3f} BT-bestcls({bc})={bt-v[bc]:+.3f} PE2-bestcls={v['APE-PE2']-v[bc]:+.3f}")
        tot['bt_ge_cls']+= bt>=v[bc]; gains.append(bt-v[bc])
        if bt==v[best]: tot['bt_best']+=1
        if v['APE-PE2']==v[best]: tot['pe2_best']+=1
        if v[best]>max(bt,v['APE-PE2']): tot['cls_best']+=1; 
        if bt<v[best]: short.append((d,m[:10],best,round(bt-v[best],3)))
    import statistics
    print(' mean BT - best classical:', round(statistics.mean([G[(d,m,'BT-APE')]-max(G[(d,m,s)] for s in C) for m in M]),3))
print(tot, 'mean gain vs best classical', round(sum(gains)/15,3))
print('shortfalls',short)
print('max overall', max((v,k) for k,v in G.items()))
