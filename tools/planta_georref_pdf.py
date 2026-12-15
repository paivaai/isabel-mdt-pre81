import numpy as np, json, rasterio
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, Resampling
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
sx,bx,sy,by=np.load('/tmp/fit.npy')
dpi=110; k=dpi/72
im=np.asarray(Image.open('/tmp/pdf2/full.png').convert('RGB')).astype(np.float32)
H,W,_=im.shape
def pt(a): return int(a*k)
# máscaras (pt): tabela, carimbo/legenda, bússola
for x0,y0,x1,y1 in ((1600,70,3340,575),(2780,1230,3340,2360),(2340,1930,2580,2170)):
    im[pt(y0):pt(y1),pt(x0):pt(x1)]=255
# recorta moldura interna
X0,Y0,X1,Y1=pt(104),pt(64),pt(3336),pt(2356)
im=im[Y0:Y1,X0:X1]; h,w,_=im.shape
a=(255-im).max(axis=2)             # opacidade = quão longe do branco
a=np.clip(a*1.6,0,255)
a[a<12]=0
rgb=im
# cor real do traço (sem esmaecer): usa a cor original saturada
rgbp=rgb*(a[...,None]/255.0)         # pré-multiplicado
ms=72/dpi
# origem (em pt do PDF): canto sup. esq. do recorte
xpt0=X0/k; ypt0=Y0/k
E0=(xpt0-bx)/sx; N0=(ypt0-by)/sy
tr=Affine(ms/sx,0,E0,0,ms/sy,N0)      # sy<0 => N diminui com y
src=np.dstack([rgbp,a]).astype(np.float32)
dtr,dw,dh=calculate_default_transform('EPSG:31982','EPSG:4326',w,h,*rasterio.transform.array_bounds(h,w,tr),resolution=5.5e-5)
dst=np.zeros((4,dh,dw),np.float32)
for b in range(4):
    reproject(src[...,b],dst[b],src_transform=tr,src_crs='EPSG:31982',dst_transform=dtr,dst_crs='EPSG:4326',resampling=Resampling.bilinear)
A=dst[3]; C=np.where(A>0,dst[:3]/np.maximum(A,1)*255,255).clip(0,255)
out=np.dstack([C.transpose(1,2,0),A]).astype(np.uint8)
Image.fromarray(out,'RGBA').save('data/planta_viaria/planta_pdf_georef.png')
west,north=dtr*(0,0); east,south=dtr*(dw,dh)
b=[[south,west],[north,east]]
print(out.shape,b)
json.dump(dict(arquivo='planta_viaria_pdf.png',bounds=b,crs_assumido='EPSG:31982'),open('/tmp/rbounds.json','w'))
