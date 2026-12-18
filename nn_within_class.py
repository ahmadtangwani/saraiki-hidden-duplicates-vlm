import os, numpy as np, pandas as pd, time
from PIL import Image
B=str(__import__('pathlib').Path(__file__).resolve().parents[2])+'/'
D=B+'data/HHLD/'; O=B+'HHLD_simulation/dedup/'
df=pd.read_parquet(O+'hhld_index.parquet')
nn_corr=np.zeros(len(df),np.float32); nn_idx=np.zeros(len(df),np.int64); t0=time.time()
for c,sub in df.groupby('cls'):
    X=np.stack([np.asarray(Image.open(D+str(c)+'/'+f).convert('L').resize((32,32),Image.BILINEAR),np.float32).ravel() for f in sub.file])
    X-=X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-6
    S=X@X.T; np.fill_diagonal(S,-1)
    j=S.argmax(1); nn_corr[sub.index]=S[np.arange(len(j)),j]; nn_idx[sub.index]=sub.index.values[j]
    print(c,len(sub),round(time.time()-t0),flush=True)
df['nn_corr']=nn_corr; df['nn_idx']=nn_idx
df.to_parquet(O+'hhld_index_nn.parquet'); print('DONE')
