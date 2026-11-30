import numpy as np,pandas as pd,pathlib
P=pathlib.Path(__file__).resolve().parent
r=np.random.default_rng(432);u=r.uniform(-np.pi,np.pi,(500000,2));c=np.cos(u);s=np.sin(u);out=[]
for alpha in [0,.25,.5,.75,1]:
 v=(s[:,0]*(1-alpha+alpha*c[:,1]))**2+(alpha*c[:,0]*s[:,1])**2;out.append(dict(alpha=alpha,mean=v.mean(),se=v.std(ddof=1)/np.sqrt(len(v)),theory=((1-alpha)**2+alpha**2)/2))
pd.DataFrame(out).to_csv(P/'adaptive_gradient_check.csv',index=False)
