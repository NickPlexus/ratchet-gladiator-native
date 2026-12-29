"""Builds the plain ZIP release: the game, Microsoft's shader DLLs and the readable scripts of port/launcher_zip.
usage: build_zip.py <payload.zip of the installer> <out.zip>"""
import hashlib, os, sys, time, zipfile
src, out = sys.argv[1:3]
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "launcher_zip")
ROOT = "Ratchet Gladiator PC/"
TAKE = ["dl-play.exe", "dxcompiler.dll", "dxil.dll", "gladiator.ico", "gladiator_60hz_hooks.txt", "gladiator_ru.dpatch", "stubs.txt", "pipelines.txt"]
def copy(z, n):
    with z.open(n) as f:
        while b := f.read(1 << 20): yield b
with zipfile.ZipFile(src) as z, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as o:
    sums = []
    def put(name, chunks):
        h = hashlib.sha256(); i = zipfile.ZipInfo(ROOT + name, time.localtime()[:6]); i.compress_type = zipfile.ZIP_DEFLATED
        with o.open(i, "w", force_zip64=True) as w:
            for b in chunks: h.update(b); w.write(b)
        sums.append(f"{h.hexdigest()}  {name}")
    # the folders of the payload are the character skins
    skins = [n[8:] for n in z.namelist() if n.startswith("payload/") and n.count("/") > 1 and not n.endswith("/")]
    for n in TAKE + skins: put(n, copy(z, "payload/" + n))
    for n in sorted(os.listdir(here)): put(n, [open(os.path.join(here, n), "rb").read()])
    o.writestr(ROOT + "SHA256SUMS.txt", "\n".join(sums) + "\n")
h = hashlib.sha256()
with open(out, "rb") as f:
    while b := f.read(1 << 20): h.update(b)
print(os.path.getsize(out), h.hexdigest(), len(skins), "skin files", {n.split("/")[0] for n in skins})
