"""Prepare a Gladiator PAL level overlay for the static recompiler (recgen_gl.py), without a RAM dump of that level.

Inputs: a level-1 EE RAM image (boot code; any eeMemory.bin of the game in a level) and the PAL level program as an ELF
(Tools/rac4-decomp `tools/levels.py --version pal dump`). Output folder: `eeMemory.bin` = the RAM image with the
level-program area replaced by this level's sections (.lit, .data, lvl.*vtbl, .text; .bss zero), and `bounds.tsv` =
the level's functions (entry end level), found in its .text:

  entries: the .text start, every `jal` target in .text, every word of the level's virtual tables (lvl.*vtbl) that points at an
           aligned .text address (virtual tables, callbacks), and the word after a `jr ra` + delay slot (nops skipped)
           when no branch of the function so far reaches past it (early returns stay inside their function);
  end:     the next entry.

recgen_gl.py checks every compiled group against a hash of RAM at run time, so a wrong guess costs speed, not behaviour.

usage: python level_aot_prep.py state_gl01/eeMemory.bin 04_sarathos_swamp.elf LEVEL OUT_DIR
"""
import os
import struct
import sys

LEVEL_AREA = 0x21E200  # .lit of every level program; everything above it up to the level's end is replaced
JR_RA = 0x03E00008


def sections(elf):
    """(address, size, file bytes or None for zero fill) of every PT_LOAD segment."""
    phoff, = struct.unpack_from('<I', elf, 0x1c)
    phentsize, phnum = struct.unpack_from('<HH', elf, 0x2a)
    out = []
    for i in range(phnum):
        p_type, off, vaddr, _, filesz, memsz = struct.unpack_from('<6I', elf, phoff + i * phentsize)
        if p_type == 1:
            out.append((vaddr, memsz, elf[off:off + filesz]))
    return out


def shdrs(elf):
    """name -> (address, size) of the named sections."""
    shoff, = struct.unpack_from('<I', elf, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', elf, 0x2e)
    hdr = [struct.unpack_from('<10I', elf, shoff + i * shentsize) for i in range(shnum)]
    stroff = hdr[shstrndx][4]
    out = {}
    for h in hdr:
        name = elf[stroff + h[0]:elf.index(b'\0', stroff + h[0])].decode()
        if name:
            out[name] = (h[3], h[5])
    return out


def branch_target(w, a):
    """Target of a conditional branch / b at `a`, else None."""
    op = w >> 26
    rt = w >> 16 & 31
    if op in (4, 5, 6, 7, 0x14, 0x15, 0x16, 0x17) or (op == 1 and rt in (0, 1, 2, 3, 0x10, 0x11, 0x12, 0x13)):
        off = w & 0xffff
        off = off - 0x10000 if off & 0x8000 else off
        return a + 4 + off * 4
    return None


def main():
    base, elf_path, level, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    ram = bytearray(open(base, 'rb').read())
    elf = open(elf_path, 'rb').read()
    segs = sections(elf)
    top = max(a + n for a, n, _ in segs if a < 0x0200_0000 and a >= LEVEL_AREA)
    ram[LEVEL_AREA:top] = bytes(top - LEVEL_AREA)
    for a, n, b in segs:
        if LEVEL_AREA <= a < 0x0200_0000:
            ram[a:a + len(b)] = b
    sh = shdrs(elf)
    lo, size = sh['.text']
    hi = lo + size
    word = lambda a: struct.unpack_from('<I', ram, a)[0]
    entries = {lo}
    for a in range(lo, hi, 4):
        w = word(a)
        if w >> 26 == 3:
            t = (a & 0xf000_0000) | (w & 0x03ff_ffff) << 2
            if lo <= t < hi:
                entries.add(t)
    for name, (a, n) in sh.items():
        if not name.startswith('lvl.') or not n or a >= 0x0200_0000:
            continue
        for p in range(a, a + n - 3, 4):
            v = word(p)
            if lo <= v < hi and v & 3 == 0:
                entries.add(v)
    # function ends at `jr ra` + delay slot unless a branch of the function reaches further
    start, reach = lo, lo
    a = lo
    while a < hi:
        if a in entries and a != start:
            start, reach = a, a
        w = word(a)
        t = branch_target(w, a)
        if t is not None and t > reach and t < hi:
            reach = t
        if w == JR_RA and reach <= a + 4:
            n = a + 8
            while n < hi and word(n) == 0:
                n += 4
            if n < hi:
                entries.add(n)
            a = n
            continue
        a += 4
    es = sorted(entries)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'eeMemory.bin'), 'wb').write(ram)
    with open(os.path.join(out, 'bounds.tsv'), 'w') as f:
        f.write(f'# entry\tend\tlevel  (Gladiator PAL level {level} from {os.path.basename(elf_path)}, tools/level_aot_prep.py)\n')
        for i, e in enumerate(es):
            f.write(f'{e:x}\t{(es[i + 1] if i + 1 < len(es) else hi):x}\t{level}\n')
    print(f'level {level}: .text {lo:#x}..{hi:#x}, {len(es)} functions, image {out}/eeMemory.bin')


if __name__ == '__main__':
    main()
