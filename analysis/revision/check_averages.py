import json
T=json.load(open('tables.json'))
W={'promise_nfr':(255,370),'secreq':(187,323)}   # full-dataset class supports
bad=0
for lab,rows in T.items():
    print('==',lab)
    for r in rows:
        c=r['cls']
        mean=sum(c)/len(c)
        if lab=='refined_promise': new=mean
        else:
            a,b=W[lab]; new=(a*c[0]+b*c[1])/(a+b)
        flag='' if abs(round(new,3)-r['avg'])<0.0015 else '  <-- WRONG'
        if flag: bad+=1
        print(f"{r['model'][:12]:12} {r['strategy']:15} reported {r['avg']:.3f}  mean {mean:.4f}  correct {new:.4f}{flag}")
print('wrong:',bad)
