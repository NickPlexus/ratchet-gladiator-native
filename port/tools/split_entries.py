"""Split the functions of a bounds table at addresses other functions jump into.

A local branch or J (not JAL) from one listed function into the body of another (shared epilogues, loop heads of a
function the table cut at an early `jr ra`) leaves the recompiled code: the dispatcher knows only function entries, so
the rest of the call, loops included, ran in the interpreter. Splitting the target function there makes the address an
entry of its own; no existing entry is lost (merging the two functions instead would hide the entries in between).

usage: python split_entries.py eeMemory.bin in.tsv out.tsv
"""
import bisect
import struct
import sys

sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
from merge_split_fns import targets  # noqa: E402


def main():
    mem, tin, tout = sys.argv[1:4]
    m = open(mem, 'rb').read()
    head, rows = [], []
    for line in open(tin):
        if line.startswith('#') or not line.strip():
            head.append(line)
            continue
        a, b, lvl = line.split()[:3]
        rows.append((int(a, 16), int(b, 16), lvl))
    rows.sort()
    starts = [r[0] for r in rows]
    cuts = {}
    for i, (a, b, _) in enumerate(rows):
        for pc in range(a, b, 4):
            for t in targets(struct.unpack_from('<I', m, pc)[0], pc):
                if a <= t < b or t & 3:
                    continue
                j = bisect.bisect_right(starts, t) - 1
                if j >= 0 and t < rows[j][1] and t != rows[j][0]:
                    cuts.setdefault(j, set()).add(t)
    # code a function cannot reach from its entry (after a jr / j / eret nothing branches past) is another function
    # the table glued on (called through a pointer): it starts there
    unreach = 0
    for j, (a, b, _) in enumerate(rows):
      while True:
        reach, todo = set(), [a] + sorted(cuts.get(j, set()))
        n0 = len(cuts.get(j, ()))
        while todo:
            pc = todo.pop()
            while a <= pc < b and pc not in reach:
                reach.add(pc)
                w = struct.unpack_from('<I', m, pc)[0]
                op, fn = w >> 26, w & 63
                for t in targets(w, pc):
                    if a <= t < b:
                        todo.append(t)
                stop = op == 2 or (op == 0 and fn in (8, 9) and fn == 8) or w == 0x42000018
                if op == 0 and fn == 9:  # jalr: returns
                    stop = False
                if stop:
                    reach.add(pc + 4)  # delay slot
                    break
                pc += 4
        pc = a
        while pc < b:
            if pc not in reach and struct.unpack_from('<I', m, pc)[0] != 0:
                cuts.setdefault(j, set()).add(pc)
                unreach += 1
                while pc < b and pc not in reach:
                    pc += 4
            pc += 4
        if len(cuts.get(j, ())) == n0:
            break
    print(f'{unreach} unreachable code runs made functions')
    out = []
    for j, (a, b, lvl) in enumerate(rows):
        pts = sorted({a} | cuts.get(j, set())) + [b]
        out.extend((pts[k], pts[k + 1], lvl) for k in range(len(pts) - 1))
    # one function per entry (the table has a few duplicate entries with different ends), none overlapping the next
    best = {}
    for a, b, lvl in out:
        if a not in best or b > best[a][0]:
            best[a] = (b, lvl)
    ks = sorted(best)
    out = [(a, min(best[a][0], ks[k + 1]) if k + 1 < len(ks) else best[a][0], best[a][1]) for k, a in enumerate(ks)]
    with open(tout, 'w') as f:
        f.writelines(head)
        for a, b, lvl in out:
            f.write('%x\t%x\t%s\n' % (a, b, lvl))
    print(f'{sum(len(c) for c in cuts.values())} split points in {len(cuts)} functions: {len(rows)} -> {len(out)} functions')


if __name__ == '__main__':
    main()
