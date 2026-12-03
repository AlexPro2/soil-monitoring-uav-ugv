from PIL import Image
import numpy as np, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, convolve
from scipy.spatial.distance import cdist
from pathlib import Path
p = Path(__file__).resolve().parent
im = Image.open(p / 'data' / 'satellite.webp').convert('RGB')
pts=np.array([(444,80,3),(397,209,4),(411,201,4),(402,277,4),(423,282,14),(442,291,5),(488,289,5),(411,310,4),(384,356,3),(384,376,4),(197,426,7),(577,441,4),(587,440,4),(225,503,6),(243,506,15),(261,502,6),(224,518,5),(369,539,5),(506,500,12),(556,548,13),(486,563,5)])
xy=(pts[:,:2]-[119,61])*100/556; rad=pts[:,2]*100/556
Y,X=np.mgrid[0:100,0:100]; prob=np.full((100,100),.025)
for (x,y),r in zip(xy,rad):
    prob=np.maximum(prob,.025+.825*np.exp(-((X-x)**2+(Y-y)**2)/(2*max(r,1.2)**2)))
h=lambda z: -z*np.log2(z)-(1-z)*np.log2(1-z)
H=h(prob); G=h(.1+.8*prob)-h(.1); yy,xx=np.mgrid[-6:7,-6:7]; kernel=np.exp(-(xx*xx+yy*yy)/(2*1.8**2))*((xx*xx+yy*yy)<=36); U=convolve(G,kernel,mode='constant')
cand=[]; tmp=U.copy()
for _ in range(18):
 y,x=np.unravel_index(tmp.argmax(),tmp.shape); cand.append((x,y)); tmp[(X-x)**2+(Y-y)**2<8**2]=-1
base=(5,95); a=np.array([base]+cand); D=cdist(a,a); w=np.array([U[y,x] for x,y in cand]); n=len(cand)
r=[0,0]
while True:
 best=None
 for j in range(1,n+1):
  if j in r: continue
  for k in range(len(r)-1):
   delta=D[r[k],j]+D[j,r[k+1]]-D[r[k],r[k+1]]
   length=sum(D[u,v] for u,v in zip(r,r[1:]))
   if length+delta<=300 and (best is None or w[j-1]/max(delta,.001)>best[0]): best=(w[j-1]/max(delta,.001),j,k)
 if best is None: break
 _,j,k=best;r.insert(k+1,j)
 for _ in range(20):
  changed=False
  for i in range(1,len(r)-2):
   for j in range(i+1,len(r)-1):
    if D[r[i-1],r[j]]+D[r[i],r[j+1]]+1e-8<D[r[i-1],r[i]]+D[r[j],r[j+1]]: r[i:j+1]=r[i:j+1][::-1];changed=True
  if not changed: break
L=sum(D[u,v] for u,v in zip(r,r[1:])); reward=sum(w[j-1] for j in r[1:-1]); print(len(r)-2,L,reward)
(p / 'results').mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,axs=plt.subplots(2,2,figsize=(7,6.4),layout='constrained'); crop=im.crop((119,61,675,617)); axs[0,0].imshow(crop,extent=(-.5,99.5,99.5,-.5));axs[0,0].set_title('а) Вихідне зображення з детекціями')
for ax,z,t in zip(axs.flat[1:],[prob,H,U],['б) Модельна ймовірність','в) Ентропія, біт','г) Просторова корисність']):
 m=ax.imshow(z,cmap='turbo',vmin=0);ax.set_title(t);fig.colorbar(m,ax=ax,shrink=.8)
for ax in axs.flat: ax.set_xlabel('x, клітинки');ax.set_ylabel('y, клітинки')
fig.savefig(p / 'results' / 'maps.png',dpi=250);plt.close(fig)

import matplotlib.patheffects as pe
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
fig,ax=plt.subplots(figsize=(6,5.6),layout='constrained')
ax.imshow(im.crop((119,61,675,617)),extent=(-.5,99.5,99.5,-.5))
ax.scatter(a[1:,0],a[1:,1],facecolors='none',edgecolors='#dddddd',s=35)
ax.plot(a[r,0],a[r,1],color='#ffdb44',lw=1.7,path_effects=[pe.Stroke(linewidth=3.4,foreground='#222222'),pe.Normal()])
for k,j in enumerate(r[1:-1],1):
 x,y=a[j];ax.scatter(x,y,c='#ffdb44',edgecolors='black',s=24,zorder=4);ax.annotate(str(k),(x,y),xytext=(4,5),textcoords='offset points',color='white',fontsize=8,path_effects=[pe.withStroke(linewidth=2.5,foreground='black')],zorder=5)
ax.scatter(*base,marker='s',c='#42e5ff',edgecolors='black',s=70,zorder=5);ax.annotate('База',base,xytext=(6,5),textcoords='offset points',color='white',path_effects=[pe.withStroke(linewidth=2.5,foreground='black')])
ax.set(xlabel='x, клітинки',ylabel='y, клітинки',title='Демонстраційний замкнений маршрут (бюджет 300)',xlim=(-.5,99.5),ylim=(99.5,-.5));fig.savefig(p / 'results' / 'route.png',dpi=300);plt.close(fig)

