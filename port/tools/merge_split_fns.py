"""Merge functions of a bounds table that one real function was split into.

A local branch or J (not JAL) from one listed function into the body of another (not its entry: that is a tail call) means both are one function cut at an
early `jr ra`: the recompiler cannot follow such a jump (it leaves the compiled code, and the rest of the call, loops
included, runs in the interpreter). Ranges joined by such jumps, and everything between them, become one function.

usage: python merge_split_fns.py eeMemory.bin in.tsv out.tsv
"""
import bisect
import struct
import sys


def targets(w, pc):
    op = w >> 26
    if op in (4, 5, 6, 7, 0x14, 0x15, 0x16, 0x17):  # beq bne blez bgtz + likely
        return [pc + 4 + (((w & 0xffff) ^ 0x8000) - 0x8000) * 4]
    if op == 1 and ((w >> 16) & 31) in (0, 1, 2, 3):  # bltz bgez (+likely), not the linking forms
        return [pc + 4 + (((w & 0xffff) ^ 0x8000) - 0x8000) * 4]
    if op == 0x11 and ((w >> 21) & 31) == 8:  # bc1f/bc1t
        return [pc + 4 + (((w & 0xffff) ^ 0x8000) - 0x8000) * 4]
    if op == 2:  # j
        return [((pc + 4) & 0xf0000000) | ((w & 0x3ffffff) << 2)]
    return []


def main():
    mem, tin, tout = sys.argv[1:4]
    m = open(mem, 'rb').read()
    head, rows = [], []
    for line in open(tin):
        if line.startswith('#') or not line.strip():
            head.append(line)
            continue
        a, b, lvl = line.split()[:3]
        rows.append([int(a, 16), int(b, 16), lvl])
    rows.sort()
    merged = 0
    while True:
        starts = [r[0] for r in rows]

        def find(x):
            i = bisect.bisect_right(starts, x) - 1
            return i if i >= 0 and x < rows[i][1] else None
        join = None
        for i, (a, b, _) in enumerate(rows):
            for pc in range(a, b, 4):
                w = struct.unpack_from('<I', m, pc)[0]
                for t in targets(w, pc):
                    if a <= t < b:
                        continue
                    j = find(t)
                    if j is not None and j != i and t != rows[j][0] and rows[j][2] == rows[i][2] and abs(j - i) <= 8:
                        join = (min(i, j), max(i, j))
                        break
                if join:
                    break
            if join:
                break
        if not join:
            break
        i, j = join
        rows[i:j + 1] = [[rows[i][0], max(r[1] for r in rows[i:j + 1]), rows[i][2]]]
        merged += j - i
    with open(tout, 'w') as f:
        f.writelines(head)
        for a, b, lvl in rows:
            f.write('%x\t%x\t%s\n' % (a, b, lvl))
    print(f'{merged} functions merged away, {len(rows)} left')


if __name__ == '__main__':
    main()
