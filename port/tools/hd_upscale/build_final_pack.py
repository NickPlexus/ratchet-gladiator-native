import os,shutil,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0,os.path.dirname(__file__)); import adaptive_blend as ab
H='C:/Users/NPC/Desktop/Deadlocked/port/run_watch/hdtest'; OUT=H+'/pack_final'
def keep(row):
    s,fid,hf,alt,fam=row; fid,hf,alt,fam=float(fid),float(hf),float(alt),int(fam)
    return not (fam>=3 or fid>14 or hf>0.17 or alt>0.75)
def one(s):
    o=np.asarray(Image.open(f'{H}/in/{s}.png').convert('RGB')); ai=np.asarray(Image.open(f'{H}/pack_anime/{s}.png').convert('RGB'))
    b,_=ab.blend(o,ai); Image.fromarray(b,'RGB').save(f'{OUT}/{s}.png'); return s
if __name__=='__main__':
    rows=[l.split('\t') for l in open(H+'/metrics.tsv').read().split('\n') if l]
    ok=[r[0] for r in rows if keep(r)]
    shutil.rmtree(OUT,ignore_errors=True); os.makedirs(OUT)
    with ProcessPoolExecutor(8) as ex: n=sum(1 for _ in ex.map(one,ok,chunksize=32))
    print('final',n,'of',len(rows))
