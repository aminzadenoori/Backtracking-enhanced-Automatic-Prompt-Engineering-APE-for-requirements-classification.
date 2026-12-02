import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
G={tuple(k.split('|')):v for k,v in json.load(open('analysis/revision/corrected_gepa.json')).items()}
D=[('refined_promise','PROMISE-Refined'),('promise_nfr','PROMISE NFR'),('secreq','SecReq')]
M=[('Qwen/Qwen2-7B-Instruct','Qwen2-7B'),('Falcon3-7B-Instruct','Falcon3-7B'),('Granite-3.2-8B-Instruct','Granite-3.2-8B'),
   ('Ministral-8B-Instruct-2410','Ministral-8B'),('Llama-3-8B-Instruct','Llama-3-8B')]
S=['Zero-shot','Few-shot','CoT','CoT + Few-shot','APE-PE2','GEPA','BT-APE']
COL=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#6250d6']
INK,MUTED,GRID='#1f1f1e','#5f5e5a','#e4e3de'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':MUTED,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':MUTED})
fig,axes=plt.subplots(3,1,figsize=(10,9.2),sharex=True)
w=0.115; xs=np.arange(len(M))
for ax,(d,dn) in zip(axes,D):
    for i,(s,c) in enumerate(zip(S,COL)):
        v=[G[(d,m,s)] for m,_ in M]
        ax.bar(xs+(i-3)*w,v,w,color=c,edgecolor='white',linewidth=0.8,label=s,zorder=3)
    for j,(m,_) in enumerate(M):
        vals=[G[(d,m,s)] for s in S]; top=max(vals)
        for i,v in enumerate(vals):
            if v==top: ax.text(j+(i-3)*w,top+0.012,'★',ha='center',va='bottom',fontsize=10,color=INK,zorder=4)
        ax.text(j+3*w+w*0.5+0.01,0.02,'',)
    ax.set_ylim(0,1.08); ax.set_yticks([0,.2,.4,.6,.8,1.0])
    ax.yaxis.grid(True,color=GRID,linewidth=0.8,zorder=0); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color(GRID); ax.tick_params(axis='y',length=0)
    ax.set_ylabel('Average $wF_1$')
    ax.set_title(dn,loc='left',fontsize=10.5,fontweight='bold',color=INK,pad=4)
axes[-1].set_xticks(xs); axes[-1].set_xticklabels([n for _,n in M]); axes[-1].tick_params(axis='x',length=0)
h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=7,frameon=False,bbox_to_anchor=(0.5,1.0),handlelength=1.2,columnspacing=1.2)
fig.tight_layout(rect=(0,0,1,0.965))
fig.savefig('figures/wf1_comparison.png',dpi=300); fig.savefig('figures/wf1_comparison.pdf')
