from pathlib import Path
import numpy as np

output = Path(__file__).resolve().parent / "results"
output.mkdir(exist_ok=True)
from scipy.ndimage import convolve
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
rng=np.random.default_rng(42); Y,X=np.mgrid[0:100,0:100]; yy,xx=np.mgrid[-6:7,-6:7]; kernel=np.exp(-(xx*xx+yy*yy)/(2*1.8**2))*((xx*xx+yy*yy)<=36)
rad=np.array([3,4,4,4,14,5,5,4,3,4,7,4,4,6,15,6,5,5,12,13,5])*100/556
h=lambda p:-p*np.log2(p)-(1-p)*np.log2(1-p)
curves=[]; stats=[]
for _ in range(100):
 p=np.full((100,100),.025)
 for (x,y),r in zip(rng.uniform(0,99,(21,2)),rng.choice(rad,21)):
  p=np.maximum(p,.025+.825*np.exp(-((X-x)**2+(Y-y)**2)/(2*max(r,1.2)**2)))
 H=h(p); G=h(.1+.8*p)-h(.1); U=convolve(G,kernel,mode='constant'); tmp=U.copy(); cand=[]
 for j in range(18):
  y,x=np.unravel_index(tmp.argmax(),tmp.shape); cand.append((x,y)); tmp[(X-x)**2+(Y-y)**2<64]=-1
 D=cdist([(5,95)]+cand,[(5,95)]+cand); w=np.array([U[y,x] for x,y in cand]); route=[0,0]
 while True:
  best=None; L=sum(D[u,v] for u,v in zip(route,route[1:]))
  for j in range(1,19):
   if j in route: continue
   for k,(u,v) in enumerate(zip(route,route[1:])):
    delta=D[u,j]+D[j,v]-D[u,v]; score=w[j-1]/max(delta,.001)
    if L+delta<=300 and (best is None or score>best[0]): best=(score,j,k)
  if best is None: break
  _,j,k=best; route.insert(k+1,j)
  for z in range(20):
   changed=False
   for i in range(1,len(route)-2):
    for j in range(i+1,len(route)-1):
     if D[route[i-1],route[j]]+D[route[i],route[j+1]]+1e-8<D[route[i-1],route[i]]+D[route[j],route[j+1]]: route[i:j+1]=route[i:j+1][::-1]; changed=True
   if not changed: break
 H0=sum(H[y,x] for x,y in cand); gains=[G[cand[j-1][1],cand[j-1][0]] for j in route[1:-1]]; n=len(gains); L=sum(D[u,v] for u,v in zip(route,route[1:])); c=100*(1-np.cumsum([0]+gains+[0]*(18-n))/H0); curves.append(c); stats.append([n,L,100-c[-1]])
a=np.array(stats); c=np.array(curves); print(a.mean(0),a.std(0,ddof=1)); print(c.mean(0)); plt.figure(figsize=(7,3.5)); x=np.arange(19); plt.fill_between(x,*np.percentile(c,[10,90],axis=0),color='0.85',label='10–90-й перцентилі'); plt.plot(x,c.mean(0),color='black',marker='o',ms=3,label='Середнє'); plt.xlabel('Кількість виконаних сенсорних завдань'); plt.ylabel('Очікувана залишкова ентропія, %'); plt.xticks(range(0,19,2)); plt.ylim(45,102); plt.grid(alpha=.2); plt.legend(); plt.tight_layout(); plt.savefig(output / 'entropy.png',dpi=300); np.save(output / 'stats.npy',a)

np.savetxt(output / "stats.csv", a, delimiter=",", header="visited,route_length,entropy_reduction_pct", comments="")
np.savetxt(output / "entropy_curves.csv", c, delimiter=",")
