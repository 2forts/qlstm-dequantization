import argparse,pathlib,shutil,pandas as pd,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('phase10',type=pathlib.Path);p.add_argument('old',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();P=a.phase10;O=a.out;O.mkdir(exist_ok=True,parents=True)
for item in a.old.iterdir():
 if item.is_dir():shutil.copytree(item,O/item.name,dirs_exist_ok=True)
 elif item.suffix in ['.tex','.bib','.md','.txt','.py','.csv']:shutil.copy2(item,O/item.name)
D=['BACE','BBBP','SIDER','ClinTox','Tox21'];s=pd.read_csv(P/'combined_summary.csv');f=pd.read_csv(P/'fp_summary.csv');v=pd.read_csv(P/'fp_svm_summary.csv');distance=pd.read_csv(P/'distance_summary.csv');cal=pd.read_csv(P/'probability_summary.csv');tim=pd.read_csv(P/'readout_benchmark.csv')
def get(ds,k):return s[(s.dataset==ds)&(s.model==k)].iloc[0]
def row(vals):return ' & '.join(map(str,vals))+r' \\'+'\n'
def put(file,old,new):
 t=file.read_text();assert old in t,old;file.write_text(t.replace(old,new))
for k,label in [('RF','Random forest'),('XGB','XGBoost')]:
 for file,field in [('auc_rows.tex','auc'),('ap_rows.tex','ap')]:
  with (O/file).open('a') as h:h.write(row([label]+[f'{get(ds,k).auc:.3f} $\\pm$ {get(ds,k).sd:.3f}' if field=='auc' else f'{get(ds,k).ap:.3f}' for ds in D]))
m=O/'manuscript.tex';si=O/'supporting_information.tex'
full_fp=all(len(f[f.dataset==ds])==6 and len(v[v.dataset==ds])==3 for ds in D)
covered=[ds for ds in D if len(f[f.dataset==ds])==6 and len(v[v.dataset==ds])==3]
put(m,'Additional exploratory comparisons use random forest and XGBoost on BACE, BBBP and ClinTox','Additional exploratory comparisons use random forest and XGBoost on all five datasets')
put(m,'Fingerprint sensitivity on BACE and BBBP compares','Fingerprint sensitivity on '+(', '.join(covered[:-1])+' and '+covered[-1] if len(covered)>1 else covered[0])+' compares')
put(m,'The highest mean ROC-AUC among the models in Table~\\ref{tab:auc} is obtained by the Tanimoto SVM for BACE, BBBP and SIDER and Chemprop for ClinTox and Tox21.','The highest mean ROC-AUC in Table~\\ref{tab:auc} is obtained by random forest on BACE, the Tanimoto SVM on BBBP, XGBoost on SIDER and Chemprop on ClinTox and Tox21. On BACE and SIDER, the differences between the leading tree model and the Tanimoto SVM are below 0.001 and are not evidence of superiority.')
put(m,'Random forest and XGBoost comparisons on BACE, BBBP and ClinTox are provided in the Supporting Information.','Random forest and XGBoost comparisons on all five datasets are provided in Table~\\ref{tab:auc} and the Supporting Information. On SIDER, XGBoost and the Tanimoto SVM have virtually identical mean ROC-AUC (0.592); on Tox21, XGBoost (0.701) and random forest (0.674) trail the fixed graph baseline (0.757).')
put(m,'Thus the empirical benefit of bounding interaction order depends on the representation as well as on the endpoint.','Thus the empirical benefit of bounding interaction order depends on the representation as well as on the endpoint. The complete five-fold representation comparisons are reported in the Supporting Information; alternative representations were not selected using test scores.')
put(m,'This analysis does not establish a calibrated applicability domain or independent confirmation of the architecture.','Chemprop exceeds the Tanimoto SVM and both gated models on Tox21 in all three similarity intervals. Brier scores and log losses were also calculated from uncalibrated model probabilities (sigmoid of gated-model logits or Chemprop probabilities), with a constant training-prevalence reference. Chemprop gives lower mean Brier scores than the global and block-4 models on every dataset. Brier score is a proper scoring rule but not a calibration-only metric; SVM margins were not interpreted as probabilities. This analysis does not establish a calibrated applicability domain or independent confirmation of the architecture.')
put(m,'tree baselines are evaluated on only three datasets, and optimized','tree baselines use a small depth grid, and optimized')
put(m,'Future evaluation should extend the fingerprint sensitivity study to the remaining datasets and include','Future evaluation should '+('include' if full_fp else 'complete the remaining fingerprint sensitivity comparisons and include'))
put(m,'A hardware comparison would require accounting for shots, device noise, data encoding, compilation, communication and optimizer costs, and is not necessary for the exact algebraic claim.','A controlled CPU microbenchmark of local readout evaluation (Supporting Information) illustrates the cost of explicit dense state-vector evaluation relative to the closed form; it does not compare end-to-end training or quantum-device execution. A hardware comparison would require accounting for shots, device noise, data encoding, compilation, communication and optimizer costs, and is not necessary for the exact algebraic claim.')
# SI: replace three tree rows block and representation table rows
text=si.read_text();start=text.index('BACE & RF &');end=text.index('\\bottomrule',start);text=text[:start]+''.join(row([ds,k,f'{get(ds,k).auc:.3f} $\\pm$ {get(ds,k).sd:.3f}',f'{get(ds,k).ap:.3f}']) for ds in D for k in ['RF','XGB'])+text[end:]
start=text.index('BACE & 2 / 1024');end=text.index('\\bottomrule',start)
fp_rows=[]
for ds in D:
 for r,bits in [(2,1024),(3,1024),(6,1024),(6,2048)]:
  if (r,bits)==(6,1024):vals=[get(ds,k).auc for k in ['ring','block4','svm']]
  else:
   vals=[]
   for suffix,table in [('b64',f),('b4',f),('svm',v)]:
    q=table[(table.dataset==ds)&(table.model==f'r{r}_d{bits}_{suffix}')];vals.append(q.auc.iloc[0] if len(q)==1 else np.nan)
  if np.isfinite(vals).all():fp_rows.append(row([ds,f'{r} / {bits}']+[f'{x:.3f}' for x in vals]))
text=text[:start]+''.join(fp_rows)+text[end:]
text=text.replace('Partitions are unchanged.','Partitions are unchanged; only completed five-fold comparisons are shown.')
text=text.replace('\\section{Similarity-stratified sensitivity}','\\clearpage\n\\section{Similarity-stratified sensitivity}')
start=text.index('BACE & 0.0--0.2');end=text.index('\\bottomrule',start);text=text[:start]+''.join(row([ds,f'{lo:.1f}--{lo+.2:.1f}']+[f'{distance[(distance.dataset==ds)&(np.isclose(distance.lo,lo))&(distance.model==k)].auc.iloc[0]:.3f}' for k in ['ring','block4','svm','Chemprop']]) for ds in D for lo in [0,.2,.4])+text[end:]
text=text.replace(r'\begin{tabular}{llccc}\toprule Dataset & Similarity & Global & Block 4 & SVM',r'\begin{tabular}{llcccc}\toprule Dataset & Similarity & Global & Block 4 & SVM & Chemprop')
text=text.replace('The Chemprop comparison does not include similarity stratification in this version.','Chemprop predictions were aligned to the original test records and scored in the same endpoint-specific intervals.')
extra=r'''
\clearpage
\section{Probability scores and local-readout microbenchmark}
Mean Brier score and log loss are computed over eligible fold--endpoint pairs. Gated network logits are passed through the sigmoid; Chemprop probabilities are used as exported. The training-prevalence reference is a constant probability per endpoint and fold; no post-hoc calibration is fitted. SVM margins are excluded. Probability scores are descriptive and prevalence dependent.
\begin{table}[H]\centering\small\caption{Mean Brier score (lower is better).}\begin{tabular}{lccccc}\toprule Dataset & Global & Block 4 & No CNOT & Chemprop & Prevalence\\\midrule
'''+''.join(row([ds]+[f'{cal[(cal.dataset==ds)&(cal.model==k)].brier.iloc[0]:.4f}' for k in ['ring','block4','no_cnot','Chemprop','train_prevalence']]) for ds in D)+r'''\bottomrule\end{tabular}\end{table}
The CPU microbenchmark evaluates a batch of 16 independent angle vectors in double precision. The closed form uses cosine products; the dense reference explicitly constructs the complex state, applies a precomputed permutation equivalent to the ordered CNOT sequence, and reduces probabilities to all local Z expectations. Setup, including permutation and sign table construction, is excluded. Fifteen interleaved timing repetitions after warmup are summarized by medians; NumPy uses one BLAS thread. The processor is an Intel Xeon Platinum 8573C in a shared CPU environment with other benchmark processes active. This is an illustrative local-readout comparison, not a whole-model or quantum-hardware benchmark. The table reports allocation sizes for the state and input only, not measured peak memory.
\begin{table}[H]\centering\small\caption{Local-readout batch evaluation time (ms).}\begin{tabular}{rrrrr}\toprule Width & Closed form & Dense & Ratio & Max. error\\\midrule
'''+''.join(row([int(r.n),f'{r.exact_ms:.5f}',f'{r.dense_ms:.5f}',f'{r.ratio:.1f}',f'{r.max_error:.2e}']) for r in tim.itertuples())+r'''\bottomrule\end{tabular}\end{table}
The accompanying aggregate CSV files report the full metric audit and coverage; the local evidence archive retains molecule-level predictions separately.
'''
text=text.replace('\\end{document}',extra+'\\end{document}');si.write_text(text)
# Rebuild benchmark figure, with all baseline classes, and distance figure.
plt.rcParams.update({'font.size':9,'pdf.fonttype':42});fig,ax=plt.subplots(figsize=(9,3.7));xx=np.arange(5);models=[('ring','Global ring'),('block4','Block 4'),('RF','Random forest'),('XGB','XGBoost'),('svm','Tanimoto SVM'),('Chemprop','Chemprop')];w=.125
for i,(k,label) in enumerate(models):ax.bar(xx+(i-2.5)*w,[get(ds,k).auc for ds in D],w,yerr=[get(ds,k).sd for ds in D],capsize=1.7,label=label)
ax.set_xticks(xx,D);ax.set_ylim(0,1.02);ax.set_ylabel('Mean ROC-AUC');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.12));ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(O/'figures/benchmark.pdf');fig.savefig(O/'figures/benchmark.png',dpi=300);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10,3.3),sharey=True)
for ax,ds in zip(axes,['BBBP','ClinTox','Tox21']):
 for k,label in [('ring','Global ring'),('block4','Block 4'),('svm','Tanimoto SVM'),('Chemprop','Chemprop')]:
  q=distance[(distance.dataset==ds)&(distance.model==k)].sort_values('lo');ax.plot([.1,.3,.5],q.auc,'o-',label=label)
 ax.set_title(ds);ax.set_xticks([.1,.3,.5],['0–0.2','0.2–0.4','0.4–0.6']);ax.set_xlabel('Nearest training similarity');ax.set_ylim(.35,1.01);ax.grid(alpha=.2)
axes[0].set_ylabel('Mean ROC-AUC');axes[-1].legend(fontsize=8);fig.tight_layout();fig.savefig(O/'figures/chemical_distance.pdf');fig.savefig(O/'figures/chemical_distance.png',dpi=300);plt.close(fig)
for name in ['combined_summary','combined_metrics','trees_summary','fp_summary','fp_svm_summary','distance_summary','probability_summary','readout_benchmark','trees_coverage','fp_coverage','fp_svm_coverage']:
 shutil.copy2(P/(name+'.csv'),O/'additional_results'/ (name+'.csv'))
(O/'LEEME_ENVIO_JCIM.md').write_text('''# Versión JCIM — revisión experimental de fase 10\n\nImportar el ZIP en Overleaf, seleccionar `manuscript.tex` como documento principal y pdfLaTeX. El suplemento es `supporting_information.tex`. La bibliografía usa Biber.\n\nEsta revisión incorpora RF y XGBoost en los cinco benchmarks, las comparaciones completas de fingerprints disponibles, la estratificación de Chemprop, Brier/log loss y una microcomparación CPU de readouts exactos frente a estado denso. No constituye una nueva validación independiente ni una comparación de tiempos de entrenamiento en hardware idéntico.\n\nAntes de enviar: completar metadata.tex (autores, afiliaciones, correo), financiación, conflictos, contribuciones, URL y versión reales del repositorio, permisos de redistribución y declaración de disponibilidad. Verificación humana independiente de matemáticas, código, referencias y resultados; confirmar política ACS de IA. No publicar datos ni predicciones moleculares sin permisos. Mantener pesos de Chemprop guardados en el equipo local. Revisar los marcadores de la carta y el manuscrito.\n''')
put(O/'cover_letter.txt','a conventional Tanimoto-kernel support vector machine and a directed message-passing baseline (Chemprop) provide strong, complementary classical references','random forest, XGBoost, a conventional Tanimoto-kernel support vector machine and a directed message-passing baseline (Chemprop) provide strong, complementary classical references')
print('Completed representation comparisons:',covered)
