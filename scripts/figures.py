from pathlib import Path
import sys
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
root=Path(sys.argv[1]); p=Path(__file__).parent; figdir=p/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':150,'axes.labelsize':10})
colors=['#356C9C','#C36B2C','#27856C','#8E5E9D','#555555']; ds=['BACE','BBBP','SIDER','ClinTox','Tox21']; mods=['no_cnot','block2','block4','block8','block16','block32','ring']; bs=[1,2,4,8,16,32,64]
r=pd.read_csv(p/'audited_metrics.csv'); sel=pd.read_csv(p/'selected_sizes.csv')
def save(fig,name):
 fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight');fig.savefig(figdir/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.3,4.0));
for d,c in zip(ds,colors):
 m=r[r.dataset==d].groupby('model').auc.mean();ax.plot(bs,[m[k] for k in mods],'-o',color=c,label=d,lw=1.7,ms=4)
ax.set_xscale('log',base=2);ax.set_xticks(bs,labels=bs);ax.set_xlabel('Block size $b$');ax.set_ylabel('Mean test ROC-AUC');ax.set_ylim(.5,.89);ax.grid(axis='y',alpha=.2);ax.legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01));save(fig,'block_order')
fig,ax=plt.subplots(figsize=(7.3,4.0));x=np.arange(5);w=.19
for i,(k,label,c) in enumerate([('ring','Global ring','#8996A3'),('block4','Block 4','#356C9C'),('selected','Validation-selected','#C36B2C'),('svm','Tanimoto SVM','#27856C')]):
 a=sel if k=='selected' else r[r.model==k];g=a.groupby('dataset').auc.agg(['mean','std']).loc[ds];ax.bar(x+(i-1.5)*w,g['mean'],w,yerr=g['std'],capsize=2.5,color=c,label=label,error_kw={'linewidth':.8})
ax.set_xticks(x,ds);ax.set_ylim(0,1.03);ax.set_ylabel('ROC-AUC (mean ± fold SD)');ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01));ax.grid(axis='y',alpha=.15);save(fig,'benchmark')
j=pd.read_csv(root/'qlstm_fase4/jacobian_scaling.csv');fig,ax=plt.subplots(figsize=(7.3,3.7))
for m,c,label in [('ring',colors[0],'Global ring'),('block4',colors[2],'Block 4')]:
 a=j[j['mode']==m];ax.plot(a.n,a.theory,'-',color=c,label=label+' (theory)');ax.errorbar(a.n,a.empirical,yerr=2*a.mc_se,fmt='o',color=c,ms=4,label=label+' (simulation)')
ax.set_xscale('log',base=2);ax.set_xticks([4,8,16,32,64,128],labels=[4,8,16,32,64,128]);ax.set_xlabel('Circuit width $n$');ax.set_ylabel(r'$\mathbb{E}[\Vert J\Vert_F^2]/n$');ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncol=2);save(fig,'jacobian')
s=pd.read_csv(root/'qlstm_fase6/finite_shot_moments.csv');fig,ax=plt.subplots(figsize=(7.3,3.7));ax.plot(s.order,s.theory_signal_rms,'-o',label='Signal RMS (theory)',color=colors[0],ms=4);ax.plot(s.order,s.theory_error_rms,'-',label='Shot error RMS (theory)',color=colors[1]);ax.plot(s.order,s.empirical_error_rms,'s',label='Shot error RMS (simulation)',color=colors[1],ms=4);ax.set_yscale('log');ax.set_xlabel('Interaction order $m$');ax.set_ylabel('RMS amplitude');ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);save(fig,'shots')
# Reuse exact conditional intervals, deliberately suppress misleading Tox21 interval.
ci=pd.concat([pd.read_csv(root/'qlstm_fase4/paired_cluster_bootstrap.csv'),pd.read_csv(root/'qlstm_fase6/conditional_bootstrap.csv')]);ci=ci[ci.contrast=='block4 - ring'].set_index('dataset').loc[ds];fig,ax=plt.subplots(figsize=(7.3,3.1));
for i,d in enumerate(ds):
 a=ci.loc[d];v=100*a.mean_delta
 if d!='Tox21': ax.errorbar(v,i,xerr=[[v-100*a.lo],[100*a.hi-v]],fmt='o',color=colors[0],capsize=3)
 else: ax.plot(v,i,'o',mfc='white',mec=colors[0]);ax.text(v+1,i,'interval omitted',va='center',fontsize=9)
ax.axvline(0,color='black',ls='--',lw=.8);ax.set_yticks(range(5),ds);ax.invert_yaxis();ax.set_xlabel('Block 4 minus global ring (ROC-AUC percentage points)');ax.grid(axis='x',alpha=.15);save(fig,'paired_difference')
# Table source and supplementary AP
means=r.groupby(['model','dataset']).agg(auc=('auc','mean'),sd=('auc','std'),ap=('ap','mean')); ss=sel.groupby('dataset').agg(auc=('auc','mean'),sd=('auc','std'),ap=('ap','mean')); rows=[]; ap=[]
for k,label in zip(mods+['selected','logistic','svm'],['1 (no CNOT)','2','4','8','16','32','64 (global)','Validation-selected','Logistic regression','Tanimoto SVM']):
 a=ss if k=='selected' else means.loc[k]; rows.append(label+' & '+' & '.join(f'{a.loc[d,"auc"]:.3f} $\\pm$ {a.loc[d,"sd"]:.3f}' for d in ds)+r' \\');ap.append(label+' & '+' & '.join(f'{a.loc[d,"ap"]:.3f}' for d in ds)+r' \\')
(p/'auc_rows.tex').write_text('\n'.join(rows));(p/'ap_rows.tex').write_text('\n'.join(ap))
