import os, re, hashlib, time, numpy as np, pandas as pd
from PIL import Image
B=str(__import__('pathlib').Path(__file__).resolve().parents[2])+'/'
D=B+'data/HHLD/'; O=B+'HHLD_simulation/dedup/'
rows=[]; t0=time.time()
for c in range(1,101):
    d=D+str(c)
    if not os.path.isdir(d): continue
    for f in os.listdir(d):
        if not f.lower().endswith('.png'): continue
        im=Image.open(os.path.join(d,f)); sz=im.size
        a=np.asarray(im.convert('L'),dtype=np.uint8)
        md5=hashlib.md5(a.tobytes()+bytes(str(a.shape),'ascii')).hexdigest()
        s=np.asarray(Image.fromarray(a).resize((9,8),Image.BILINEAR),dtype=np.int16)
        bits=(s[:,1:]>s[:,:-1]).flatten()
        dh=int(''.join('1' if b else '0' for b in bits),2)
        rows.append((c,f,sz[0],sz[1],md5,dh,float(a.mean()),float(a.std())))
    print(c, len(rows), round(time.time()-t0), flush=True)
df=pd.DataFrame(rows,columns=['cls','file','w','h','md5','dhash','mean','std'])
df['dhash']=df['dhash'].astype('uint64')
df.to_parquet(O+'hhld_index.parquet')
print('DONE', len(df))
