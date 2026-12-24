"""Per-ELF addresses of the Game Settings screen (MenuAudioVisual) for the PC settings menu (SETTINGS-1).
settings_menu_levels.py main.elf levels_dir out.tsv
Every function of the screen sits at the same offset from Init in every ELF (masked code compared); the jal targets and
lui/addiu constants at fixed offsets give that ELF's callees, table, state and buffers. API functions not called from the
screen are found by a masked 0x40-byte pattern and must match exactly once."""
import sys,struct,glob,os
sys.path.insert(0,os.path.dirname(__file__)); from eedis import load,rd
def mask(w):
    # same masking as settings_menu_scan.py (it runs at import): jumps and lui/addiu/load/store immediates ignored
    op=w>>26
    if op in(2,3): return w&0xfc000000
    if op in(0xf,9,8,0xd,0x23,0x24,0x20,0x2b,0x28,0x21,0x25,0x29,0x37,0x3f,0x1a,0x1b,0x2c,0x2d): return w&0xffff0000
    return w
MAIN_INIT=0x4baad8
SYMS=os.path.join(os.path.dirname(__file__),'..','..','BETA','2005-09-12_review_us','symbols_to_pal.tsv')
# name: (main.elf address, size) - offsets from Init are the same in every ELF
FN={'Init':(0x4baad8,0x210),'Update':(0x4bada0,0x1a0),'CMDSound':(0x4baf40,0x80),'CMDSubtitles':(0x4bafc0,0x78),
    'CMDMusic':(0x4bb038,0xf8),'CMDWide':(0x4bb228,0x78),'CMDHelp':(0x4bb2a8,0x78),'ValidOption':(0x4bb418,0x1c),
    'DeselectOption':(0x4bb438,0xb8),'SelectOption':(0x4bb4f0,0xc8),'ChangeOption':(0x4bb5b8,0x7c),'ChangeValue':(0x4bb638,0x64),
    'HandleInput':(0x4bb6a0,0xa0),'CreateWidgets':(0x4bb770,0x340)}
# callee: main.elf address of the jal
JAL={'GetCurrentCanvas':0x4baaf0,'Element':0x4bab38,'SetTexture':0x4bab44,'CursorNext':0x4bac50,'SetFrameTarget':0x4bac70,
     'ShowFrames':0x4bac7c,'AttachCursor':0x4bacac,'ShowCursors':0x4bacb8,'ExitState':0x4bae10,'ActivateScanningMode':0x4bae44,
     'ShowDialog':0x4baea8,'AbortDialog':0x4baed8,'snd_SetPlaybackMode':0x4baf64,'PlaySound':0x4bb2cc,'FillTarget':0x4bb114,
     'SetColor':0x4bb4ac,'sound_Update':0x4bb61c,'SetCursorTarget':0x4bb550,'ChangeSelection':0x4bb600,'sound_CorePlay':0x4bb614,
     'GetMenuCommand':0x4bb6b8,'PopScreen':0x4bb6f0,'SystemCancel':0x4bb728,'PanelCreate':0x4bb790,'SetCanvasLayer':0x4bb7a0,
     'msg_string':0x4bb7c4,'SetText':0x4bb7d0,'SetVisibility':0x4bb8dc,'GetTeamColor':0x4bb920,'SetVertexColors':0x4bb95c,
     'sprintf':0x4bb9e4,'strcpy':0x4bba48}
# constant: (lui, addiu) main.elf addresses, extra added
HI={'state':(0x4bab04,0x4bab08,0),'panel':(0x4bab2c,0x4bab30,0),'table':(0x4babfc,0x4bac04,-0x10),
    'game_settings':(0x4bb2b8,0x4bb2bc,0),'footer_buf':(0x4bb9b4,0x4bb9bc,0),'help_value_bufs':(0x4bba30,0x4bba3c,0),
    'sound_value_bufs':(0x4bba64,0x4bba70,0)}
# not called from the screen: found by pattern
API={'SetPosition':0x5052d0,'GetPosition':0x5055e8,'GetBoundingRectangle':0x5061b0}
def masked(d): return struct.pack('<%dI'%(len(d)//4),*[mask(x) for x in struct.unpack('<%dI'%(len(d)//4),d)])
def w(b,s,a): return struct.unpack('<I',rd(b,s,a,4))[0]
RANK={}
def main():
    mb,ms=load(sys.argv[1]); rows=[]
    # whole function (to the next symbol in symbols_to_pal.tsv): the short setters share their first 0x40 bytes
    syms=sorted({int(l.split('\t')[2],16) for l in open(SYMS,encoding='utf-8',errors='replace') if l.count('\t')>=2 and l.split('\t')[2].strip()[:1].isalnum() and all(ch in '0123456789abcdefABCDEF' for ch in l.split('\t')[2].strip())})
    size=lambda a: min(x for x in syms if x>a)-a
    pats={n:masked(rd(mb,ms,a,size(a))) for n,a in API.items()}
    fpat={n:masked(rd(mb,ms,a,z)) for n,(a,z) in FN.items()}
    ipat=masked(rd(mb,ms,MAIN_INIT,FN['Init'][1]))
    files=[sys.argv[1]]+sorted(glob.glob(sys.argv[2]+'/**/*.elf',recursive=True))
    cols=None
    for f in files:
        b,s=load(f); segs=[(p[2],masked(b[p[1]:p[1]+p[4]//4*4])) for p in s if p[0]==1]
        notes=[]; r={'elf':os.path.basename(f)}
        hits=[va+i for va,d in segs for i in [d.find(ipat)] if i>=0 and i%4==0]
        if len(hits)!=1: r['note']='Init hits %d'%len(hits); rows.append(r); continue
        init=hits[0]; rel=lambda a: init+a-MAIN_INIT
        for n,(a,z) in FN.items():
            r[n]='%x'%rel(a)
            if masked(rd(b,s,rel(a),z))!=fpat[n]: notes.append(n+' differs')
        for n,a in JAL.items():
            x=w(b,s,rel(a))
            if x>>26!=3: notes.append(n+' no jal')
            r[n]='%x'%(((x&0x3ffffff)<<2)|(rel(a)&0xf0000000))
        for n,(lu,ad,k) in HI.items():
            hi=(w(b,s,rel(lu))&0xffff)<<16; lo=w(b,s,rel(ad))&0xffff; lo-= 0x10000 if lo&0x8000 else 0
            r[n]='%x'%((hi+lo+k)&0xffffffff)
        for n,p in pats.items():
            h=[]
            for va,d in segs:
                i=d.find(p)
                while i>=0 and len(h)<3:
                    if i%4==0: h.append(va+i)
                    i=d.find(p,i+1)
            # look-alike setters (same code, other field): take the hit with main.elf's rank among its own hits
            if f==sys.argv[1]: RANK[n]=(h.index(API[n]),len(h))
            rk,cnt=RANK[n]
            if len(h)==cnt: r[n]='%x'%h[rk]
            else: r[n]=''; notes.append('%s hits %d (main %d)'%(n,len(h),cnt))
        t=int(r['table'],16); rr=rd(b,s,t,0x14*7)
        for i in range(7):
            v,cur,lab,val,cb=struct.unpack_from('<5I',rr,i*0x14)
            r['row%d'%i]='%x/%x/%x/%x/%x'%(v,cur,lab,val,cb)
        for i in range(7):
            cb=int(r['row%d'%i].split('/')[-1],16)
            if not any(int(r[c],16)==cb for c in FN if c.startswith('CMD')) and i in(0,1,2,5,6): notes.append('row%d cb unknown'%i)
        r['note']=';'.join(notes) or 'ok'
        cols=cols or list(r.keys())
        rows.append(r)
    with open(sys.argv[3],'w',encoding='utf-8',newline='\n') as o:
        o.write('\t'.join(cols)+'\n')
        for r in rows: o.write('\t'.join(r.get(c,'') for c in cols)+'\n')
    bad=[r['elf']+': '+r['note'] for r in rows if r.get('note')!='ok']
    print(len(rows),'elfs;',len(bad),'with notes'); print('\n'.join(bad[:20]))
if __name__=='__main__': main()
