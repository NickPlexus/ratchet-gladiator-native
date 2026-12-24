"""DL_POKE string that sends Gladiator PAL from the main menu to a planet (test aid, no save needed).

Idea and challenge counts from Zach's OpenRAC fork (hdglifezach/OpenRAC, rac4-bootcamp-wip,
port/game/rac4-ntsc/host/program.c, GPL-3.0-or-later); NTSC addresses moved to PAL by hand:
request_level_change is PAL 0x45D258 (NTSC 0x45CA60), $gp 0x2259FF (NTSC 0x22597F).

usage: python warp_poke.py LEVEL [unlock]
then run dl-play with DL_POKE=<output> DL_POKE_FROM=F DL_POKE_TO=F+3, F = a field with the main menu up.
"""
import sys

NEXT_LEVEL = 0x2213E0      # NTSC 0x2212E0
FRONT_END_EXIT = 0x21EE3C  # NTSC 0x21EDBC ($gp - 0x6BC3)
CHALLENGES = 0x1F8878      # NTSC 0x1F87F0, a 0x304-byte block per planet, 12-byte records, status at +8
BLOCK, RECORD = 0x304, 12
# challenges each planet defines (retail 100% save, per Zach); index = level
COUNTS = [0, 0, 7, 0, 7, 11, 7, 6, 6, 0, 5, 4, 0, 7, 4, 4]
HIDDEN = {4: 4, 5: 7, 13: 4}  # records that black-screen when forced


def word(p, a, v):
    for i in range(4):
        p[a + i] = (v >> (8 * i)) & 0xFF


def main():
    level = int(sys.argv[1])
    others = 3 if len(sys.argv) > 2 and sys.argv[2] == 'unlock' else 1
    p = {}
    if 1 < level <= 20:
        base = CHALLENGES + (level - 1) * BLOCK
        p[base + 8], p[base + 9] = 3, 0  # first challenge exists + available: level entry starts it
        p[base + 0x300] = 3              # planet exists + available
        defined = COUNTS[level] if level < len(COUNTS) and COUNTS[level] else 1
        for i in range(1, defined):
            if i != HIDDEN.get(level):
                p[base + i * RECORD + 8] = others
    word(p, NEXT_LEVEL, level)
    word(p, FRONT_END_EXIT, 1)
    print(','.join('%x=%x' % kv for kv in sorted(p.items())))


if __name__ == '__main__':
    main()
