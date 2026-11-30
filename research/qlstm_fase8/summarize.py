import pathlib,pandas as pd,numpy as np,matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parent
d=pd.read_csv(P/'distance_all.csv');s=d.groupby(['dataset','lo','hi','model']).agg(auc=('auc','mean'),ap=('ap','mean'),n=('n','sum'),positives=('positive','sum'),eligible_fold_tasks=('auc','count')).reset_index();s.to_csv(P/'distance_summary.csv',index=False)
fig,ax=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for a,ds in zip(ax,['BBBP','ClinTox','Tox21']):
 for k,label in [('ring','Global ring'),('block4','Block 4'),('svm','Tanimoto SVM')]:
  q=s[(s.dataset==ds)&(s.model==k)].sort_values('lo');a.plot([.1,.3,.5],q.auc,marker='o',label=label)
 a.set_title(ds);a.set_xticks([.1,.3,.5],['0–0.2','0.2–0.4','0.4–0.6']);a.set_xlabel('Nearest training similarity');a.set_ylim(.35,1.01);a.grid(alpha=.2)
ax[0].set_ylabel('Mean ROC-AUC');ax[-1].legend(fontsize=8,loc='lower right');fig.tight_layout();fig.savefig(P/'chemical_distance.png',dpi=300);plt.close(fig)
print('Completed fits:',len(pd.read_csv(P/'trees_all.csv')),len(pd.read_csv(P/'fp_all.csv')),len(pd.read_csv(P/'fp_svm_all.csv')))
