import os,shutil,sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
SRC,OUT,LIM=sys.argv[1],sys.argv[2],int(sys.argv[3])   # textures whose upscaled side > LIM are halved (4x -> 2x)
def one(f):
    im=Image.open(f'{SRC}/{f}'); w,h=im.size
    if max(w,h)>LIM: im=im.resize((w//2,h//2),Image.LANCZOS)
    im.save(f'{OUT}/{f}'); return 1
if __name__=='__main__':
    shutil.rmtree(OUT,ignore_errors=True); os.makedirs(OUT)
    with ProcessPoolExecutor(8) as ex: print(sum(ex.map(one,os.listdir(SRC),chunksize=32)))
