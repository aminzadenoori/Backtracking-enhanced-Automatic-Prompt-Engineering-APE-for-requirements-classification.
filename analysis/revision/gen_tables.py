import json
T=json.load(open('tables.json'))
G={tuple(k.split('|')):v for k,v in json.load(open('corrected.json')).items()}
spec={'refined_promise':(['F','Q','onlyF','onlyQ'],r'$wF_1$',
   r'Classification results for the PROMISE-Refined dataset. Each of the four columns F, Q, onlyF and onlyQ is a separate binary task, reported as weighted-F1 ($wF_1$) of that task; \revised{Average is the unweighted mean of the four task-level $wF_1$ values.}'),
 'promise_nfr':(['F','NFR'],r'$F_1^{c}$',
   r'Classification results for the PROMISE NFR dataset. \revised{Average is the weighted-F1 ($wF_1$), i.e. the per-class F1 ($F_1^{c}$) values weighted by class support in $D_{\text{test}}$.}'),
 'secreq':(['Security','Non-Security'],r'$F_1^{c}$',
   r'Classification results for the SecReq dataset. \revised{Average is the weighted-F1 ($wF_1$), i.e. the per-class F1 ($F_1^{c}$) values weighted by class support in $D_{\text{test}}$.}')}
out=[]
for lab,(cols,sub,cap) in spec.items():
    rows=T[lab]; n=len(cols)
    out.append(r'\begin{table}[H]'+'\n\\centering\n\\scriptsize\n'+r'\begin{tabular}{|l|c|'+'c|'*(n+1)+'}\n\\hline')
    out.append(r'\multirow{2}{*}{Model} & \multirow{2}{*}{Strategy} & Average & '+' & '.join(cols)+r' \\')
    out.append(r'\cline{3-%d}'%(n+3))
    out.append(r' & & $wF_1$ & '+' & '.join([sub]*n)+r' \\'+'\n\\hline')
    models=list(dict.fromkeys(r['model'] for r in rows))
    for m in models:
        mr=[r for r in rows if r['model']==m]
        vals=[[G[(lab,m,r['strategy'])]]+r['cls'] for r in mr]
        best=[max(v[j] for v in vals) for j in range(n+1)]
        for i,(r,v) in enumerate(zip(mr,vals)):
            cells=[]
            for j,x in enumerate(v):
                s=f'{x:.3f}'
                if j==0 and abs(x-r['avg'])>1e-9: s=r'\revised{'+s+'}'
                if x==best[j]: s=r'\textbf{'+s+'}'
                cells.append(s)
            first=(r'\multirow{6}{*}{%s}'%m) if i==0 else ''
            if r['strategy']=='BT-APE': out.append(r'\cline{2-%d}'%(n+3))
            out.append(f" {first} & {r['strategy']} & "+' & '.join(cells)+r' \\')
        out.append(r'\hline')
    out.append(r'\end{tabular}'+'\n\\caption{'+cap+'}\n\\label{tab:'+lab+'}\n\\end{table}\n')
open('tables_corrected.tex','w').write('\n'.join(out))
