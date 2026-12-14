"""Auto filter for AI-upscaled packs: drop textures where the upscale is unfaithful or the source is a high-frequency
pattern (grids, hatching, dither) or a palette-animated family. Writes metrics.tsv and a filtered pack folder."""
import os,sys,shutil,collections
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
H='C:/Users/NPC/Desktop/Deadlocked/port/run_watch/hdtest'
def metrics(stem):
    o=np.asarray(Image.open(f'{H}/in/{stem}.png').convert('RGB'),dtype=np.float32)
    a=Image.open(f'{H}/pack_anime/{stem}.png').convert('RGB')
    h,w=o.shape[:2]
    d=np.asarray(a.resize((w,h),Image.BOX),dtype=np.float32)
    fid=float(np.abs(d-o).mean())            # drift from the original after downscale
    g=o.mean(2)
    dx=np.abs(np.diff(g,axis=1)); dy=np.abs(np.diff(g,axis=0))
    hf=float(((dx[:-1,:]>30)&(dy[:,:-1]>30)).mean()) if h>2 and w>2 else 0.0   # busy 2D detail
    # alternating (period-2) energy: dither/grid
    alt=0.0
    if w>4 and h>4:
        s=g[:, :w//2*2].reshape(h,-1,2); alt=float(np.abs(s[:,:,0]-s[:,:,1]).mean()/(g.std()+1e-3))
    return stem,fid,hf,alt
if __name__=='__main__':
    stems=[f[:-4] for f in os.listdir(H+'/in')]
    with ProcessPoolExecutor(8) as ex: rows=list(ex.map(metrics,stems,chunksize=16))
    fam=collections.Counter(s.split('-')[0] for s in stems)
    with open(H+'/metrics.tsv','w') as f:
        for s,fid,hf,alt in rows: f.write(f'{s}\t{fid:.2f}\t{hf:.4f}\t{alt:.3f}\t{fam[s.split("-")[0]]}\n')
    print('ok',len(rows))
