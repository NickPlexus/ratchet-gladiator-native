"""Translate Deadlocked NTSC-U addresses to Gladiator PAL.

Code addresses: through the mapped function tables (same offset inside the function).
Data addresses: every LUI hi / (ADDIU|ORI|load|store) lo pair in a mapped US function that forms the address
(or address + small offset) is looked up at the same instruction in the EU function; the EU pair's value wins.

usage: python port_addrs_eu.py US_mem EU_mem us.tsv eu.tsv
"""
import struct
import sys
from collections import Counter

CODE = {'WAIT_VSYNC': 0x1270c0, 'POLL_HEAD': 0x127110, 'VBLANK_WAIT': 0x127120, 'sceSifBindRpc': 0x12a538,
        'sceSifCallRpc': 0x12a718, 'sceSifCheckStatRpc': 0x12a918, 'scePadRead': 0x13ba20,
        'tutorial_camera': 0x455138}
DATA = {'LEVEL': 0x21de10, 'WIDESCREEN': 0x171deb, 'SND_CMD_CLIENT': 0x1bd480, 'SND_BANK_CLIENT': 0x1bd4a8,
        'SND_BUF0': 0x21dcc8, 'SND_BUF1': 0x21dcd8, 'SND_BUF2': 0x21dcdc, 'PAD0_OBJ': 0x1ee600, 'CAM_YAW': 0x2301d8}


def load(tsv):
    r = []
    for line in open(tsv):
        if line.startswith('#') or not line.strip():
            continue
        a, b = line.split()[:2]
        r.append((int(a, 16), int(b, 16)))
    return r


def main():
    um, em, ut, et = sys.argv[1:5]
    u, e = open(um, 'rb').read(), open(em, 'rb').read()
    # pair US functions with EU ones: same masked body -> same order; rebuild by re-matching sizes in order
    import importlib.util
    spec = importlib.util.spec_from_file_location('m', __file__.replace('port_addrs_eu.py', 'map_fn_eu.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    us = load(ut)
    eu = load(et)
    eu_by_body = {}
    for a, b in eu:
        eu_by_body.setdefault(tuple(m.words(e, a, b)), []).append(a)
    pairs = []
    for a, b in us:
        c = eu_by_body.get(tuple(m.words(u, a, b)))
        if c:
            pairs.append((a, b, min(c, key=lambda x: abs(x - a))))
    print(f'{len(pairs)} US<->EU function pairs')
    for name, addr in CODE.items():
        hit = [(ea + addr - a) for a, b, ea in pairs if a <= addr < b]
        print(f'{name:20s} US {addr:#x} -> EU ' + (f'{hit[0]:#x}' if hit else 'NOT FOUND'))
    for name, addr in DATA.items():
        votes = Counter()
        for a, b, ea in pairs:
            n = (b - a) // 4
            uw = struct.unpack_from('<%dI' % n, u, a)
            ew = struct.unpack_from('<%dI' % n, e, ea)
            hi = {}
            for i in range(n):
                w, x = uw[i], ew[i]
                op, rt, rs = w >> 26, (w >> 16) & 31, (w >> 21) & 31
                if op == 0x0f:
                    hi[rt] = (w & 0xffff, x & 0xffff, i)
                    continue
                if op in m.IMM_OPS and rs in hi and i - hi[rs][2] < 12:
                    imm_u = struct.unpack('<h', struct.pack('<H', w & 0xffff))[0] if op != 0x0d else w & 0xffff
                    imm_e = struct.unpack('<h', struct.pack('<H', x & 0xffff))[0] if op != 0x0d else x & 0xffff
                    va = (hi[rs][0] << 16) + imm_u
                    if 0 <= addr - va < 16:
                        ve = (hi[rs][1] << 16) + imm_e
                        votes[ve + (addr - va)] += 1
        best = votes.most_common(3)
        print(f'{name:20s} US {addr:#x} -> EU ' + (', '.join(f'{v:#x} ({c})' for v, c in best) if best else 'NOT FOUND'))


if __name__ == '__main__':
    main()
