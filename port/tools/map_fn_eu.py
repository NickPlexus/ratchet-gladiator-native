"""Map the Deadlocked NTSC-U function table (fn_bounds_dl.tsv) onto a Gladiator PAL memory image.

Each US function's code is compared with its address-dependent fields masked (J/JAL targets, LUI and
load/store/ADDIU/ORI immediates); a function maps when its masked body occurs exactly once in the EU image
(ties broken by the offset delta of its neighbours).

usage: python map_fn_eu.py US_eeMemory.bin EU_eeMemory.bin fn_bounds_dl.tsv out.tsv
"""
import struct
import sys
from collections import defaultdict

IMM_OPS = {0x08, 0x09, 0x0d, 0x0f, 0x14, 0x15, 0x16, 0x17, 0x1e, 0x1f, 0x20, 0x21, 0x23, 0x24, 0x25, 0x27,
           0x28, 0x29, 0x2b, 0x31, 0x35, 0x36, 0x37, 0x39, 0x3d, 0x3e, 0x3f, 0x1a, 0x1b, 0x2c, 0x2d, 0x26, 0x22, 0x2a, 0x2e}
K = 6  # words in the lookup window


def mask(w):
    op = w >> 26
    if op in (2, 3):
        return w & 0xfc000000
    if op in IMM_OPS:
        return w & 0xffff0000
    return w


def words(m, lo, hi):
    return [mask(x) for x in struct.unpack_from('<%dI' % ((hi - lo) // 4), m, lo)]


def main():
    us, eu, tsv, out = sys.argv[1:5]
    u = open(us, 'rb').read()
    e = open(eu, 'rb').read()
    fns = []
    for line in open(tsv):
        if line.startswith('#') or not line.strip():
            continue
        a, b, lvl = line.split()[:3]
        fns.append((int(a, 16), int(b, 16), lvl))
    lo, hi = 0x100000, 0x800000
    ew = words(e, lo, hi)
    idx = defaultdict(list)
    for i in range(len(ew) - K):
        idx[tuple(ew[i:i + K])].append(i)
    res = []
    stats = defaultdict(lambda: [0, 0, 0])
    last_delta = 0
    for a, b, lvl in fns:
        n = (b - a) // 4
        st = stats[lvl]
        st[0] += 1
        if n < 2:
            res.append(None)
            continue
        uw = words(u, a, b)
        key = tuple(uw[:K]) if n >= K else None
        cands = idx.get(key, []) if key else []
        if key is None:
            # short function: scan near the running delta
            base = (a + last_delta - lo) // 4
            cands = [i for i in range(max(0, base - 64), min(len(ew) - n, base + 64)) if ew[i:i + n] == uw]
        good = [i for i in cands if ew[i:i + n] == uw]
        if not good:
            res.append(None)
            continue
        if len(good) > 1:
            good.sort(key=lambda i: abs(lo + 4 * i - (a + last_delta)))
            st[2] += 1
        ea = lo + 4 * good[0]
        last_delta = ea - a
        st[1] += 1
        res.append((ea, ea + (b - a), lvl))
    with open(out, 'w') as f:
        f.write('# entry\tend\tlevel  (Gladiator PAL SCES-53285, mapped from the NTSC-U table by map_fn_eu.py)\n')
        seen = set()
        for r in res:
            if r and r[0] not in seen:
                seen.add(r[0])
                f.write('%x\t%x\t%s\n' % r)
    for lvl, (t, m, amb) in stats.items():
        print(f'{lvl}: {m}/{t} mapped ({m * 100 // max(t, 1)}%), {amb} ambiguous')


if __name__ == '__main__':
    main()
