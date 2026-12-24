"""Per-ELF addresses of the Extra - Skins screen (MenuSkinScreen) and the armour loader for SKINS-MENU.
skin_menu_levels.py main.elf levels_dir out.tsv
The screen's functions are found by their masked code (main.elf bodies); callees come from their jal words at fixed
offsets, the current-armour words from SwitchArmor's lui/lw. Each found exactly once, else a note."""
import sys,struct,glob,os
sys.path.insert(0,os.path.dirname(__file__)); from eedis import load,rd
from settings_menu_levels import mask
def masked(d): return struct.pack('<%dI'%(len(d)//4),*[mask(x) for x in struct.unpack('<%dI'%(len(d)//4),d)])
def w(b,s,a): return struct.unpack('<I',rd(b,s,a,4))[0]
# main.elf: (address, size)
FN={'UpdateItemList':(0x4db508,0x158),'UpdateCurrentItem':(0x4db660,0x220),'ConfirmPurchaseCB':(0x4db998,0x118),
    'Select':(0x4dbab0,0x110),'SkinStop':(0x4dc628,0x90)}
# callee: (function, offset of its jal)
JAL={'GetAvailableItems':('UpdateItemList',0x50),'msg_string':('UpdateCurrentItem',0x74),'SwitchArmor':('UpdateCurrentItem',0x16c),
     'SwitchArmor2':('UpdateCurrentItem',0x17c),'SkinAlreadyPurchased':('ConfirmPurchaseCB',0x3c),'PurchaseItem':('ConfirmPurchaseCB',0x68),
     'CanPurchaseItem':('Select',0x80)}
MAIN={'UpdateItemList':0x4db508}
def jt(b,s,a):
    x=w(b,s,a); return None if x>>26!=3 else ((x&0x3ffffff)<<2)|(a&0xf0000000)
def main():
    mb,ms=load(sys.argv[1])
    pats={n:masked(rd(mb,ms,a,z)) for n,(a,z) in FN.items()}
    files=[sys.argv[1]]+sorted(glob.glob(sys.argv[2]+'/**/*.elf',recursive=True))
    cols=['elf']+list(FN)+list(JAL)+['LoadArmor','armor_cur','note']; rows=[]
    for f in files:
        b,s=load(f); segs=[(p[2],masked(b[p[1]:p[1]+p[4]//4*4])) for p in s if p[0]==1]
        r={'elf':os.path.basename(f)}; notes=[]
        for n,p in pats.items():
            h=[]
            for va,d in segs:
                i=d.find(p)
                while i>=0 and len(h)<3:
                    if i%4==0: h.append(va+i)
                    i=d.find(p,i+1)
            if len(h)==1: r[n]='%x'%h[0]
            else: notes.append('%s hits %d'%(n,len(h)))
        for n,(fn,off) in JAL.items():
            if fn in r:
                t=jt(b,s,int(r[fn],16)+off)
                if t is None: notes.append(n+' no jal')
                else: r[n]='%x'%t
        if 'SwitchArmor' in r:
            sa=int(r['SwitchArmor'],16)
            lui,lw=w(b,s,sa+4),w(b,s,sa+0xc)
            if lui>>26==0xf and lw>>26==0x23:
                lo=lw&0xffff; lo-=0x10000 if lo&0x8000 else 0
                r['armor_cur']='%x'%(((lui&0xffff)<<16)+lo&0xffffffff)
            else: notes.append('armor_cur words')
            t=jt(b,s,sa+0x1c)
            if t is None: notes.append('LoadArmor no jal')
            else: r['LoadArmor']='%x'%t
        r['note']=';'.join(notes) or 'ok'; rows.append(r)
    with open(sys.argv[3],'w',encoding='utf-8',newline='\n') as o:
        o.write('\t'.join(cols)+'\n')
        for r in rows: o.write('\t'.join(r.get(c,'') for c in cols)+'\n')
    bad=[r['elf']+': '+r['note'] for r in rows if r['note']!='ok']
    print(len(rows),'elfs;',len(bad),'with notes'); print('\n'.join(bad[:50]))
if __name__=='__main__': main()
