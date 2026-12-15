import re,sys,collections,numpy as np
sys.path.insert(0,'src')
from mdt_pre81 import dwg
ents=dwg.entidades('/home/claude/dwgout/planta.dxf'); L,T=dwg.geometrias(ents)
# DWG texts: ignore formatting codes
def norm(t): return re.sub(r'\\[A-Za-z][^;]*;|[{}]','',t).strip()
dt=collections.defaultdict(list)
for l,p,t in T:
    t=norm(t)
    if len(t)>=4 and p[0]>560000: dt[t].append(p)
pt=collections.defaultdict(list)
for m in re.finditer(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>',open('/tmp/pdf2/bb.html',encoding='utf8').read()):
    x0,y0,x1,y1,t=m.groups(); t=t.replace('&amp;','&')
    if len(t)>=4: pt[t].append((float(x0),float(y0),float(x1),float(y1)))
uni=[t for t in dt if len(dt[t])==1 and len(pt.get(t,[]))==1]
print(len(dt),len(pt),'únicos em comum',len(uni))
A=[];
for t in uni:
    E,N=dt[t][0]; x0,y0,x1,y1=pt[t][0]; A.append((E,N,x0,y1,t))
A=np.array([(a,b,c,d) for a,b,c,d,_ in A])
# ajuste robusto x=sx*E+bx ; y=-sy*N+by (y do PDF pelo topo; usa yMax ~ linha de base)
def fit(u,v):
    k=np.ones(len(u),bool)
    for _ in range(8):
        c=np.polyfit(u[k],v[k],1); r=v-np.polyval(c,u); s=max(np.median(np.abs(r[k]))*3,1.0); k=np.abs(r)<s
    return c,k,r
cx,kx,rx=fit(A[:,0],A[:,2]); cy,ky,ry=fit(A[:,1],A[:,3])
print('x: pt/m',cx,'inliers',kx.sum(),'|resid|med',np.median(np.abs(rx[kx])))
print('y: pt/m',cy,'inliers',ky.sum(),'|resid|med',np.median(np.abs(ry[ky])))
np.save('/tmp/fit.npy',np.r_[cx,cy])
