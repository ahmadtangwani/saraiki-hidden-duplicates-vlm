import numpy as np, pandas as pd, time
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
B=str(__import__('pathlib').Path(__file__).resolve().parents[2])+'/'; D=B+'data/HHLD/'; O=B+'HHLD_simulation/dedup/'
df=pd.read_parquet(O+'hhld_index_nn.parquet')
TAUS=[0.75,0.80,0.85,0.90]; comp={t:np.zeros(len(df),np.int64) for t in TAUS}; off={t:0 for t in TAUS}; stats=[]
for c,sub in df.groupby('cls'):
    X=np.stack([np.asarray(Image.open(D+str(c)+'/'+f).convert('L').resize((32,32),Image.BILINEAR),np.float32).ravel() for f in sub.file])
    X-=X.mean(1,keepdims=True); X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-6
    S=X@X.T; np.fill_diagonal(S,0)
    for t in TAUS:
        n,lab=connected_components(csr_matrix(S>=t),directed=False)
        comp[t][sub.index]=lab+off[t]; off[t]+=n
        sz=np.bincount(lab); stats.append((c,t,len(sub),n,int(sz.max()),float(np.median(sz)),int((sz==1).sum())))
    print(c,flush=True)
for t in TAUS: df[f'grp_{t}']=comp[t]
df.to_parquet(O+'hhld_groups.parquet')
pd.DataFrame(stats,columns=['cls','tau','n','groups','largest','median_size','singletons']).to_csv(O+'group_stats.csv',index=False)
print('DONE')
