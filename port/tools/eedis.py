import struct,sys,capstone
def load(p):
    b=open(p,'rb').read(); ph,=struct.unpack_from('<I',b,28); n,=struct.unpack_from('<H',b,44)
    return b,[struct.unpack_from('<8I',b,ph+32*i) for i in range(n)]
def rd(b,segs,a,n):
    for s in segs:
        if s[0]==1 and s[2]<=a<s[2]+s[4]: o=s[1]+a-s[2]; return b[o:o+n]
    return b''
if __name__=='__main__':
    b,segs=load(sys.argv[1]); names={}
    for l in open(sys.argv[2],encoding='utf-8',errors='replace'):
        c=l.rstrip('\n').split('\t')
        try: names[int(c[2],16)]=c[0]
        except: pass
    md=capstone.Cs(capstone.CS_ARCH_MIPS,capstone.CS_MODE_MIPS64|capstone.CS_MODE_LITTLE_ENDIAN); 
    for r in sys.argv[3:]:
        lo,hi=[int(x,16) for x in r.split('-')]
        for a in range(lo,hi,4):
            if a in names: print('==',names[a])
            w=rd(b,segs,a,4)
            i=next(md.disasm(w,a),None)
            t=f"{i.mnemonic} {i.op_str}" if i else '.word '+w[::-1].hex()
            if i and i.mnemonic in('jal','j'):
                x=int(i.op_str,16); t+='  ; '+names.get(x,'')
            print(f"{a:x} {t}")
