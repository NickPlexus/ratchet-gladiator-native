"""New installer from the previous one: swaps dl-play.exe, adds the 29.12 render switches to Play.bat, keeps the stub and skins.
repack_fps.py <old setup.exe> <new dl-play.exe> <out dir> <version> <pipelines.txt>: the last is the list warmed at the first launch"""
import sys,zipfile,struct,hashlib,os
old,exe,out,ver,pipes=sys.argv[1:]; os.makedirs(out,exist_ok=True)
FLAGS=['DL_NATIVE_TIES=1','DL_DRAW_MERGE=1','DL_PASS_MERGE=1','DL_SHADOW_ROV_SCALE=any','DL_DRAW_EARLYZ=1','DL_DRAW_DATE_MASK=1',
       'DL_DRAW_FSCLASS=1','DL_SHADOW_ROV_LITE=1','DL_SHADER_CACHE=1']
f=open(old,"rb"); f.seek(-56,2); mg,off,ln,sha=struct.unpack("<8sQQ32s",f.read(56)); assert mg==b"DLPKG001"
f.seek(0); stub=f.read(off); prev=out+"/prev.zip"; h=hashlib.sha256(); left=ln
with open(prev,"wb") as g:
    while left: b=f.read(min(left,1<<24)); g.write(b); h.update(b); left-=len(b)
assert h.digest()==sha,"old payload hash"
z=zipfile.ZipFile(prev); p=out+"/payload.zip"
with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as n:
    for i in z.infolist():
        if i.filename=="payload/dl-play.exe": n.write(exe,i.filename); continue
        d=z.read(i)
        if i.filename=="payload/Play.bat":
            L=d.decode("ascii").splitlines(); k=L.index('if not defined DL_GS_PACKED_READBACK set "DL_GS_PACKED_READBACK=1"')+1
            assert not any("DL_NATIVE_TIES" in l for l in L)
            L[k:k]=[f'if not defined {x.split("=")[0]} set "{x}"' for x in FLAGS]
            k=L.index('cd /d "%STATE%" || exit /b 1')+1
            L[k:k]=['if not exist "pipelines\\list-20261229" (','  if not exist "pipelines" mkdir "pipelines"',
                    '  copy /y "%GAME%pipelines.txt" "pipelines\\keys.txt" >nul && type nul > "pipelines\\list-20261229"',')']
            d=("\r\n".join(L)+"\r\n").encode("ascii")
        n.writestr(i,d)
    n.write(pipes,"payload/pipelines.txt")
z.close(); a=zipfile.ZipFile(prev).namelist(); b=zipfile.ZipFile(p); assert a+["payload/pipelines.txt"]==b.namelist() and b.testzip() is None; os.remove(prev)
h=hashlib.sha256(); H=hashlib.sha256(stub); o=f"{out}/GladiatorPC-Setup-{ver}.exe"
with open(o,"wb") as g,open(p,"rb") as f:
    g.write(stub)
    while c:=f.read(1<<24): g.write(c); h.update(c); H.update(c)
    t=struct.pack("<8sQQ32s",mg,len(stub),os.path.getsize(p),h.digest()); g.write(t); H.update(t)
open(out+"/SHA256SUMS.txt","w",newline="\n").write(f"{H.hexdigest()}  {os.path.basename(o)}\n"); print(H.hexdigest(),os.path.getsize(o))
