"""Converts palette PNGs from Unpacked/eu_full to .idx files for `DL_HD_KEYS` (indices + 256 RGBA palette)."""
import os,sys,struct,hashlib,shutil
import numpy as np
from PIL import Image
SRC,OUT=sys.argv[1],sys.argv[2]; ALPHA=sys.argv[3] if len(sys.argv)>3 else 'raw'   # raw | half | ps2
LIMIT=int(sys.argv[4]) if len(sys.argv)>4 else 10**9
shutil.rmtree(OUT,ignore_errors=True); os.makedirs(OUT)
seen={}; n=0; skipped=0
for r,_,fs in os.walk(SRC):
    for f in fs:
        if not f.endswith('.png'): continue
        p=os.path.join(r,f)
        try: im=Image.open(p)
        except Exception: skipped+=1; continue
        if im.mode!='P' or n>=LIMIT: skipped+=1; continue
        w,h=im.size
        if w&(w-1) or h&(h-1) or w>1024 or h>1024: skipped+=1; continue
        idx=np.asarray(im,dtype=np.uint8)
        pal=im.getpalette() or []
        ncol=len(pal)//3
        trns=im.info.get('transparency')
        a=np.full(256,255,np.uint8)
        if isinstance(trns,(bytes,bytearray)): a[:len(trns)]=np.frombuffer(trns,np.uint8)
        elif isinstance(trns,int): a[trns]=0
        rgba=np.zeros((256,4),np.uint8)
        rgba[:ncol,:3]=np.array(pal[:ncol*3],np.uint8).reshape(-1,3); rgba[:,3]=a
        if ALPHA=='half': rgba[:,3]=rgba[:,3]//2
        elif ALPHA=='ps2': rgba[:,3]=np.where(rgba[:,3]>=255,0x80,rgba[:,3]//2)
        psm=0x14 if idx.max()<16 and ncol<=16 else 0x13
        body=struct.pack('<3I',w,h,psm)+idx.tobytes()+rgba.tobytes()
        k=hashlib.md5(body).hexdigest()[:16]
        if k in seen: continue
        seen[k]=p; open(f'{OUT}/{k}.idx','wb').write(body); n+=1
open(OUT+'/sources.tsv','w').write('\n'.join(f'{k}\t{v}' for k,v in seen.items()))
print('idx',n,'skipped',skipped)
