"""Per-pixel blend of an AI upscale with a conservative one. Where the original has coherent, strong edges (logos, panel
lines, lamp separators: structure-tensor coherence) the conservative result wins; in chaotic areas the AI result wins."""
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi
def smooth(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def geo_weight(rgb, k=4, sigma=1.5, lo=20.0, hi=220.0):
    g=np.asarray(Image.fromarray(rgb).convert('L'),dtype=np.float32)
    gx=ndi.sobel(g,axis=1,mode='wrap')/8; gy=ndi.sobel(g,axis=0,mode='wrap')/8
    jxx=ndi.gaussian_filter(gx*gx,sigma,mode='wrap'); jyy=ndi.gaussian_filter(gy*gy,sigma,mode='wrap'); jxy=ndi.gaussian_filter(gx*gy,sigma,mode='wrap')
    tr=jxx+jyy; d=np.sqrt(np.maximum((jxx-jyy)**2+4*jxy*jxy,0))
    coh=(d/(tr+1e-6))**2
    w=coh*smooth(tr,lo,hi)
    w=ndi.gaussian_filter(w,1.0,mode='wrap')
    h,wd=w.shape
    return np.asarray(Image.fromarray((np.clip(w*1.4,0,1)*255).astype(np.uint8)).resize((wd*k,h*k),Image.BICUBIC),dtype=np.float32)/255
def conservative(rgb,k=4,amount=0.7):
    im=Image.fromarray(rgb).resize((rgb.shape[1]*k,rgb.shape[0]*k),Image.LANCZOS)
    return np.asarray(im.filter(ImageFilter.UnsharpMask(radius=1.6,percent=int(amount*100),threshold=2)),dtype=np.float32)
def blend(orig_rgb, ai_rgb, k=4):
    w=geo_weight(orig_rgb,k)[:,:,None]
    return np.clip(ai_rgb.astype(np.float32)*(1-w)+conservative(orig_rgb,k)*w,0,255).astype(np.uint8), w[:,:,0]
if __name__=='__main__':
    import sys
    W='C:/Users/NPC/Desktop/Deadlocked/port/run_watch/hdtest'
    ids=sys.argv[1:]
    import os
    from PIL import ImageDraw
    allf=os.listdir(W+'/in'); C=200
    sheet=Image.new('RGB',(C*6,(C+12)*len(ids)),(30,30,30)); d=ImageDraw.Draw(sheet)
    for r,i in enumerate(ids):
        stem=[f[:-4] for f in allf if f.startswith(i)][0]
        o=np.asarray(Image.open(f'{W}/in/{stem}.png').convert('RGB')); h,w=o.shape[:2]
        x4=np.asarray(Image.open(f'{W}/pack_x4plus/{stem}.png').convert('RGB')); an=np.asarray(Image.open(f'{W}/pack_anime/{stem}.png').convert('RGB'))
        b,wt=blend(o,x4); b2,_=blend(o,an)
        cols=[('orig',np.asarray(Image.fromarray(o).resize((w*4,h*4),Image.NEAREST))),('x4plus',x4),('anime',an),('BLEND x4plus',b),('BLEND anime',b2),('geo weight',np.repeat((wt*255).astype(np.uint8)[:,:,None],3,2))]
        for c,(n,im) in enumerate(cols):
            H,Wd=im.shape[:2]; cx,cy=Wd//2,H//2
            cr=Image.fromarray(im).crop((cx-C//2,cy-C//2,cx-C//2+C,cy-C//2+C)) if Wd>=C and H>=C else Image.fromarray(im).resize((C,C))
            sheet.paste(cr,(c*C,r*(C+12)+12)); d.text((c*C+3,r*(C+12)+1),f'{stem[:6]} {n}',fill=(255,255,0))
    sheet.save(W+'/blend.png'); print('ok')
