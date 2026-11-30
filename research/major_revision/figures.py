"""Regenerate the two major-revision figures from the aggregate snapshot."""
from pathlib import Path
import argparse
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('output',type=Path);args=p.parse_args();A=args.results;P=args.output;(P/'figures').mkdir(parents=True,exist_ok=True)
# plot both estimators with same-shot numerical verification
q=pd.read_csv(A/'shots_checks.csv');ms=np.arange(1,65);S=1024
fig,ax=plt.subplots(figsize=(6,3.3),layout='constrained')
for model,c,curve in [('direct','#355b87',(2.**ms-1)/S),('factorized','#b65e29',np.expm1(ms*np.log1p(1/S)))]:
 d=q[q.estimator==model];ax.plot(ms,np.sqrt(curve),c=c,label=model.capitalize()+' (theory)');ax.scatter(d.order,np.sqrt(d.relative_mse),facecolors='none',edgecolors=c,marker='o',label=model.capitalize()+' (simulation)')
ax.set(yscale='log',xlabel='Parity-support order $m$',ylabel='RMS error / RMS signal',title='1,024 ideal full-register shots');ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper left');fig.savefig(P/'figures/shots_comparison.pdf');plt.close(fig)
# actual gradient and row moments, selected model: one panel per stage on all datasets aggregated
D=pd.read_csv(A/'diagnostics_weighted.csv');G=pd.read_csv(A/'gradient_medians.csv');S=pd.read_csv(A/'seed_summary.csv');names=['BACE','BBBP','SIDER','ClinTox','Tox21'];models=['ring','block4','no_cnot'];colors=['#355b87','#b65e29','#60865a'];labels=['Global ring','Block 4','No CNOT']
fig,axs=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
for i,(k,c,l) in enumerate(zip(models,colors,labels)):
 v=G[(G.model==k)&(G.phase=='selected')].set_index('dataset').loc[names];axs[0].bar(np.arange(5)+(i-1)*.25,v.encoder_weight_grad_l2,.23,color=c,label=l)
 v=S[S.model==k].set_index('dataset').loc[names];axs[1].bar(np.arange(5)+(i-1)*.25,v.auc_within_fold_seed_sd,.23,color=c,label=l)
for ax,yl in zip(axs,['Median encoder gradient norm','Mean within-fold seed SD (AUC)']):ax.set_xticks(range(5),names,rotation=35,ha='right');ax.set_ylabel(yl);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].legend(fontsize=7);fig.savefig(P/'figures/seed_gradients.pdf');plt.close(fig)
