"""Controlled CPU microbenchmark; exact local expectations versus explicit dense complex statevector.
No hardware-quantum or whole molecular model speed claim. Setup excluded.
"""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse,time,platform,pathlib
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,default=pathlib.Path(__file__).parent);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
rng=np.random.default_rng(2026);rows=[];B=16
for n in [4,8,12,16]:
 u=rng.uniform(-np.pi,np.pi,(B,n)); idx=np.arange(2**n,dtype=np.int64); dest=idx.copy()
 for j in range(n):dest^=((dest>>j)&1)<<((j+1)%n)
 signs=1-2*((idx[:,None]>>np.arange(n))&1)
 def exact():
  c=np.cos(u);return np.concatenate([c[:,1:].prod(1,keepdims=True),np.cumprod(c,axis=1)[:,1:]],1)
 def dense():
  s=np.ones((B,1),dtype=np.complex128)
  for j in range(n):s=np.concatenate([s*np.cos(u[:,j:j+1]/2),s*(-1j*np.sin(u[:,j:j+1]/2))],axis=1)
  out=np.empty_like(s);out[:,dest]=s
  return (np.abs(out)**2)@signs
 err=float(np.max(np.abs(exact()-dense())));assert err<1e-12
 for _ in range(3):exact();dense()
 vals={k:[] for k in ['exact','dense']}
 for i in range(15):
  for name,fn,reps in [('exact',exact,100),('dense',dense,3 if n<=12 else 1)][::(-1 if i%2 else 1)]:
   t=time.perf_counter_ns()
   for _ in range(reps):fn()
   vals[name].append((time.perf_counter_ns()-t)/reps/1e6)
 rows.append(dict(n=n,batch=B,exact_ms=np.median(vals['exact']),dense_ms=np.median(vals['dense']),ratio=np.median(vals['dense'])/np.median(vals['exact']),max_error=err,dense_state_bytes=B*2**n*16,exact_input_bytes=B*n*8))
pd.DataFrame(rows).to_csv(a.out/'readout_benchmark.csv',index=False)
(a.out/'readout_environment.txt').write_text(f'{platform.platform()}\nNumPy {np.__version__}\n'+next((s for s in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown CPU')+'\nSingle-thread BLAS, 16 angles per batch, 15 paired timings, setup excluded. State and input sizes are not peak RAM.\n')
print(pd.DataFrame(rows).to_string(index=False))
