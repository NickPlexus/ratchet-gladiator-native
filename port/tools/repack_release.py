"""New installer from the previous one: swaps files in payload.zip, keeps the stub.
repack_release.py <old setup.exe> <new dl-play.exe> <hooks.txt> <out dir> <version>"""
import sys,zipfile,struct,hashlib,os
old,exe,hooks,out,ver=sys.argv[1:]; os.makedirs(out,exist_ok=True)
f=open(old,"rb"); f.seek(-56,2); mg,off,ln,sha=struct.unpack("<8sQQ32s",f.read(56)); assert mg==b"DLPKG001"
f.seek(0); stub=f.read(off)
prev=out+"/prev.zip"
with open(prev,"wb") as g:
    h=hashlib.sha256(); left=ln
    while left: b=f.read(min(left,1<<24)); g.write(b); h.update(b); left-=len(b)
assert h.digest()==sha,"old payload hash"
z=zipfile.ZipFile(prev); p=out+"/payload.zip"
with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as n:
    for i in z.infolist():
        if i.filename=="payload/dl-play.exe": n.write(exe,i.filename); continue
        if i.filename=="payload/gladiator_60hz_hooks.txt": n.write(hooks,i.filename); continue
        d=z.read(i)
        if i.filename=="payload/Play.bat":
            L=d.decode().splitlines(); drop=('if not defined DL_BORDERLESS set "DL_BORDERLESS=1"','if not defined DL_DISPLAY_GAIN set "DL_DISPLAY_GAIN=1.20"')
            assert all(L.count(a)==1 for a in drop) and L.count('set "DL_HZ="')==1
            L=[l for l in L if l not in drop]; k=L.index('set "DL_HZ="')+1
            L[k:k]=['if not defined DL_USER_SETTINGS set "DL_USER_SETTINGS=1"','set "DL_HD_ASYNC=0"','set "DL_AUDIO_ADAPT=0"','set "DL_REPROJECT=0"','set "DL_FPS="']
            d=("\r\n".join(L)+"\r\n").encode()
        n.writestr(i,d)
z.close(); os.remove(prev); assert zipfile.ZipFile(p).testzip() is None
h=hashlib.sha256(); H=hashlib.sha256(stub); o=f"{out}/GladiatorPC-Setup-{ver}.exe"
with open(o,"wb") as g,open(p,"rb") as f:
    g.write(stub)
    while b:=f.read(1<<24): g.write(b); h.update(b); H.update(b)
    t=struct.pack("<8sQQ32s",mg,len(stub),os.path.getsize(p),h.digest()); g.write(t); H.update(t)
open(out+"/SHA256SUMS.txt","w",newline="\n").write(f"{H.hexdigest()}  {os.path.basename(o)}\n"); print(H.hexdigest(),os.path.getsize(o))
