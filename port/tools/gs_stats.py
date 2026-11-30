"""Statistics of one field's GS stream (dl-shot DL_GSDUMP output): what a GPU GS backend has to support.

usage: python gs_stats.py gs_field.bin
"""
import collections
import struct
import sys

REG = {0x00: 'PRIM', 0x01: 'RGBAQ', 0x02: 'ST', 0x03: 'UV', 0x04: 'XYZF2', 0x05: 'XYZ2', 0x06: 'TEX0_1', 0x07: 'TEX0_2',
       0x08: 'CLAMP_1', 0x09: 'CLAMP_2', 0x0a: 'FOG', 0x0c: 'XYZF3', 0x0d: 'XYZ3', 0x0e: 'A+D', 0x0f: 'NOP',
       0x14: 'TEX1_1', 0x15: 'TEX1_2', 0x16: 'TEX2_1', 0x17: 'TEX2_2', 0x18: 'XYOFFSET_1', 0x19: 'XYOFFSET_2',
       0x1a: 'PRMODECONT', 0x1b: 'PRMODE', 0x1c: 'TEXCLUT', 0x22: 'SCANMSK', 0x34: 'MIPTBP1_1', 0x36: 'MIPTBP2_1',
       0x3b: 'TEXA', 0x3d: 'FOGCOL', 0x3f: 'TEXFLUSH', 0x40: 'SCISSOR_1', 0x41: 'SCISSOR_2', 0x42: 'ALPHA_1',
       0x43: 'ALPHA_2', 0x44: 'DIMX', 0x45: 'DTHE', 0x46: 'COLCLAMP', 0x47: 'TEST_1', 0x48: 'TEST_2', 0x49: 'PABE',
       0x4a: 'FBA_1', 0x4b: 'FBA_2', 0x4c: 'FRAME_1', 0x4d: 'FRAME_2', 0x4e: 'ZBUF_1', 0x4f: 'ZBUF_2',
       0x50: 'BITBLTBUF', 0x51: 'TRXPOS', 0x52: 'TRXREG', 0x53: 'TRXDIR', 0x54: 'HWREG', 0x60: 'SIGNAL',
       0x61: 'FINISH', 0x62: 'LABEL'}
PRIMS = ['point', 'line', 'linestrip', 'tri', 'tristrip', 'trifan', 'sprite', '?7']


def main():
    data = open(sys.argv[1], 'rb').read()
    qs = [int.from_bytes(data[i:i + 16], 'little') for i in range(0, len(data), 16)]
    regw = collections.Counter()
    vals = collections.defaultdict(collections.Counter)
    prim_kind = collections.Counter()
    kicks = 0
    image_qw = 0
    tags = collections.Counter()
    state_changes = 0
    cur = {}
    i = 0
    while i < len(qs):
        t = qs[i]
        i += 1
        nloop = t & 0x7fff
        pre = (t >> 46) & 1
        prim = (t >> 47) & 0x7ff
        flg = (t >> 58) & 3
        nreg = (t >> 60) & 0xf or 16
        regs = [(t >> (64 + 4 * k)) & 0xf for k in range(nreg)]
        tags[('PACKED', 'REGLIST', 'IMAGE', 'IMAGE')[flg]] += 1
        if pre:
            prim_kind[PRIMS[prim & 7]] += 1
        if flg == 0:
            for _ in range(nloop):
                for r in regs:
                    if i >= len(qs):
                        break
                    q = qs[i]
                    i += 1
                    if r == 0x0e:  # A+D
                        addr = (q >> 64) & 0xff
                        v = q & 0xffffffffffffffff
                        name = REG.get(addr, hex(addr))
                        regw[name] += 1
                        if name in ('TEX0_1', 'TEX0_2', 'ALPHA_1', 'ALPHA_2', 'TEST_1', 'TEST_2', 'FRAME_1', 'FRAME_2',
                                    'ZBUF_1', 'ZBUF_2', 'TRXDIR', 'BITBLTBUF', 'PRIM', 'TEX1_1', 'CLAMP_1', 'TEXA', 'PABE', 'FBA_1', 'COLCLAMP', 'DTHE', 'FOGCOL'):
                            if cur.get(name) != v:
                                state_changes += 1
                                cur[name] = v
                            if name.startswith('TEX0'):
                                vals['TEX0.PSM'][hex((v >> 20) & 0x3f)] += 1
                                vals['TEX0.TFX'][(v >> 35) & 3] += 1
                                vals['TEX0.TW,TH'][(1 << ((v >> 26) & 0xf), 1 << ((v >> 30) & 0xf))] += 1
                            elif name.startswith('ALPHA'):
                                vals['ALPHA abcd,fix'][((v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3), (v >> 32) & 0xff)] += 1
                            elif name.startswith('TEST'):
                                vals['TEST'][hex(v & 0x7ffff)] += 1
                            elif name.startswith('FRAME'):
                                vals['FRAME fbp,fbw,psm'][(hex(v & 0x1ff), (v >> 16) & 0x3f, hex((v >> 24) & 0x3f))] += 1
                            elif name.startswith('ZBUF'):
                                vals['ZBUF zbp,psm,zmsk'][(hex(v & 0x1ff), hex((v >> 24) & 0xf), (v >> 32) & 1)] += 1
                            elif name == 'BITBLTBUF':
                                vals['BITBLT dbp,dbw,dpsm'][(hex((v >> 32) & 0x3fff), (v >> 48) & 0x3f, hex((v >> 56) & 0x3f))] += 1
                            elif name == 'TRXDIR':
                                vals['TRXDIR'][v & 3] += 1
                            elif name == 'PRIM':
                                prim_kind[PRIMS[v & 7]] += 1
                                vals['PRIM tme,fge,abe,fst'][((v >> 4) & 1, (v >> 5) & 1, (v >> 6) & 1, (v >> 8) & 1)] += 1
                    else:
                        name = REG.get(r, hex(r))
                        regw[name] += 1
                        if name in ('XYZ2', 'XYZF2'):
                            kicks += 1
        elif flg == 1:
            n = nloop * nreg
            for k in range(n):
                name = REG.get(regs[k % nreg], hex(regs[k % nreg]))
                regw[name] += 1
                if name in ('XYZ2', 'XYZF2'):
                    kicks += 1
            i += (n + 1) // 2
        else:
            image_qw += nloop
            i += nloop
    print('qwords', len(qs), 'giftags', dict(tags), 'image qwords (texture uploads)', image_qw)
    print('vertex kicks', kicks, 'state changes', state_changes)
    print('prims', dict(prim_kind))
    print('register writes', dict(regw.most_common(20)))
    for k, c in vals.items():
        print(k, c.most_common(12))


if __name__ == '__main__':
    main()
