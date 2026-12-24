"""Finds the Game Settings screen (MenuAudioVisual) of the PAL main.elf in every level ELF: settings_menu_scan.py main.elf levels_dir"""
import sys,struct,glob,os
sys.path.insert(0,os.path.dirname(__file__)); from eedis import load,rd
base=sys.argv[1]; b,s=load(base)
print('table 3d95a0')
t=rd(b,s,0x3d95a0,0x14*9)
for i in range(9): print(i,[hex(x) for x in struct.unpack_from('<5I',t,i*0x14)])
def mask(w):
    op=w>>26
    if op in(2,3): return w&0xfc000000
    if op in(0xf,9,8,0xd,0x23,0x24,0x20,0x2b,0x28,0x21,0x25,0x29,0x37,0x3f,0x1a,0x1b,0x2c,0x2d): return w&0xffff0000
    return w
def words(d): return [mask(x) for x in struct.unpack('<%dI'%(len(d)//4),d[:len(d)//4*4])]
fn={'Init':(0x4baad8,0x4bace8),'Update':(0x4bada0,0x4baf40),'CMDWide':(0x4bb228,0x4bb29c),'CMDHelp':(0x4bb2a8,0x4bb31c),'SelectOption':(0x4bb4f0,0x4bb5b8),'ChangeOption':(0x4bb5b8,0x4bb634),'ChangeValue':(0x4bb638,0x4bb69c),'HandleInput':(0x4bb6a0,0x4bb740),'CreateWidgets':(0x4bb770,0x4bbab0)}
import array
for f in [base]+sorted(glob.glob(sys.argv[2]+'/**/*.elf',recursive=True)):
    bb,ss=load(f); out=[]
    segs=[(p[2],struct.pack('<%dI'%(p[4]//4),*words(bb[p[1]:p[1]+p[4]//4*4]))) for p in ss if p[0]==1]
    for n,(lo,hi) in fn.items():
        pat=struct.pack('<%dI'%((hi-lo)//4),*words(rd(b,s,lo,hi-lo))); h=[]
        for va,d in segs:
            i=d.find(pat)
            while i>=0 and len(h)<5:
                if i%4==0: h.append(va+i)
                i=d.find(pat,i+1)
        out.append(n+'='+','.join(hex(x)[2:] for x in h))
    print(os.path.relpath(f,sys.argv[2])[-28:],' '.join(out))
