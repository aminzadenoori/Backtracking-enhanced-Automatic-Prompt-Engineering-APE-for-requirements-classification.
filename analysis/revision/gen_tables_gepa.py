import json
T=json.load(open('tables.json'))
G={tuple(k.split('|')):v for k,v in json.load(open('corrected_gepa.json')).items()}
O={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
gcls={'refined_promise':{'Qwen/Qwen2-7B-Instruct':[.586,.691,.687,.448],'Falcon3-7B-Instruct':[.735,.676,.735,.414],'Granite-3.2-8B-Instruct':[.676,.275,.679,.451],'Ministral-8B-Instruct-2410':[.663,.684,.654,.575],'Llama-3-8B-Instruct':[.696,.317,.634,.576]},
'promise_nfr':{'Qwen/Qwen2-7B-Instruct':[.863,.845],'Falcon3-7B-Instruct':[.834,.841],'Granite-3.2-8B-Instruct':[.823,.840],'Ministral-8B-Instruct-2410':[.852,.856],'Llama-3-8B-Instruct':[.799,.821]},
'secreq':{'Qwen/Qwen2-7B-Instruct':[.923,.983],'Falcon3-7B-Instruct':[.910,.994],'Granite-3.2-8B-Instruct':[.806,.945],'Ministral-8B-Instruct-2410':[.875,.981],'Llama-3-8B-Instruct':[.852,.931]}}
spec={'refined_promise':(['F','Q','onlyF','onlyQ'],r'$wF_1$',
   r'Classification results for the PROMISE-Refined dataset. Each of the four columns F, Q, onlyF and onlyQ is a separate binary task, reported as weighted-F1 ($wF_1$) of that task; \textcolor{blue}{Average is the unweighted mean of the four task-level $wF_1$ values.}'),
 'promise_nfr':(['F','NFR'],r'$F_1^{c}$',
   r'Classification results for the PROMISE NFR dataset. \textcolor{blue}{Average is the weighted-F1 ($wF_1$), i.e. the per-class F1 ($F_1^{c}$) values weighted by class support in $D_{\text{test}}$.}'),
 'secreq':(['Security','Non-Security'],r'$F_1^{c}$',
   r'Classification results for the SecReq dataset. \textcolor{blue}{Average is the weighted-F1 ($wF_1$), i.e. the per-class F1 ($F_1^{c}$) values weighted by class support in $D_{\text{test}}$.}')}
B=lambda s:r'\textcolor{blue}{'+s+'}'
out=[]
for lab,(cols,sub,cap) in spec.items():
    rows=T[lab]; n=len(cols)
    out.append(r'\begin{table}[H]'+'\n\\centering\n\\scriptsize\n'+r'\begin{tabular}{|l|c|'+'c|'*(n+1)+'}\n\\hline')
    out.append(r'\multirow{2}{*}{Model} & \multirow{2}{*}{Strategy} & Average & '+' & '.join(cols)+r' \\')
    out.append(r'\cline{3-%d}'%(n+3))
    out.append(r' & & $wF_1$ & '+' & '.join([sub]*n)+r' \\'+'\n\\hline')
    for m in dict.fromkeys(r['model'] for r in rows):
        mr=[(r['strategy'],[G[(lab,m,r['strategy'])]]+r['cls'],r['avg']) for r in rows if r['model']==m]
        mr.insert(5,('GEPA',[G[(lab,m,'GEPA')]]+gcls[lab][m],None))
        best=[max(v[j] for _,v,_ in mr) for j in range(n+1)]
        for i,(s,v,rep) in enumerate(mr):
            cells=[]
            for j,x in enumerate(v):
                t=f'{x:.3f}'
                if s=='GEPA' or (j==0 and abs(x-rep)>1e-9): t=B(t)
                if x==best[j]: t=r'\textbf{'+t+'}'
                cells.append(t)
            first=(r'\multirow{7}{*}{%s}'%m) if i==0 else ''
            name=B('GEPA') if s=='GEPA' else s
            if s=='BT-APE': out.append(r'\cline{2-%d}'%(n+3))
            out.append(f" {first} & {name} & "+' & '.join(cells)+r' \\')
        out.append(r'\hline')
    out.append(r'\end{tabular}'+'\n\\caption{'+cap+'}\n\\label{tab:'+lab+'}\n\\end{table}\n')
open('tables_gepa.tex','w').write('\n'.join(out))
