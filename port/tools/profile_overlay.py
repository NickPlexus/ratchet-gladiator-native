"""Extend an EE recompiler bounds file using sampled guest PCs and an overlay catalogue."""

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int

    @property
    def instructions(self):
        return (self.end - self.start) // 4


class Coverage:
    """Disjoint intervals of code already assigned to the recompiler."""

    def __init__(self):
        self.starts = []
        self.spans = []

    def overlaps(self, span):
        i = bisect_left(self.starts, span.start)
        return ((i > 0 and self.spans[i - 1].end > span.start)
                or (i < len(self.starts) and self.starts[i] < span.end))

    def insert(self, span):
        if self.overlaps(span):
            raise ValueError(f"overlapping bounds at {span.start:08x}")
        i = bisect_left(self.starts, span.start)
        self.starts.insert(i, span.start)
        self.spans.insert(i, span)


def read_catalogue(path, level, min_address):
    rows = set()
    prefix = f"{level:02d}:"
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line or line.startswith("#"):
            continue
        _, _, size_text, _, remnant, _, places = line.split("\t")
        size = int(size_text)
        if remnant != "0" or size < 8 or size % 4:
            continue
        for place in places.split(","):
            if place.startswith(prefix):
                start = int(place[len(prefix):], 16)
                if start >= min_address and start % 4 == 0:
                    rows.add(Span(start, start + size))
    return sorted(rows)


def read_samples(paths):
    """Accumulate profiles from one sampler. Their counts have different units."""
    pcs = Counter()
    kinds = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = re.fullmatch(r"\s*([0-9a-f]{8})\s+(\d+) ra [0-9a-f]{8}\s*", line)
            if match:
                address, count = match.groups()
                pcs[int(address, 16)] += int(count)
                kinds.add("window")
                continue
            match = re.fullmatch(r"ee interp pc ([0-9a-f]{8}) samples (\d+)", line)
            if match:
                address, count = match.groups()
                pcs[int(address, 16)] += int(count)
                kinds.add("interpreter")
    if len(kinds) > 1:
        raise ValueError("use either window PC samples or interpreter traces in one selection")
    if not pcs:
        raise ValueError("no guest PC samples found")
    return pcs


def select(catalogue, samples, coverage, protected, budget):
    addresses = sorted(samples)
    prefix = [0]
    for pc in addresses:
        prefix.append(prefix[-1] + samples[pc])
    ranked = []
    for span in catalogue:
        if coverage.overlaps(span):
            continue
        hook = bisect_left(protected, span.start)
        if hook < len(protected) and protected[hook] < span.end:
            continue
        start = bisect_left(addresses, span.start)
        end = bisect_left(addresses, span.end)
        weight = prefix[end] - prefix[start]
        if weight:
            ranked.append((-weight, span.instructions, span))

    selected = []
    for weight, words, span in sorted(ranked):
        if words > budget or coverage.overlaps(span):
            continue
        coverage.insert(span)
        budget -= words
        selected.append((span, -weight))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True, help="PAL level catalogue functions.tsv")
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--bounds", type=Path, required=True, help="existing recompiler bounds")
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--protect", type=lambda value: int(value, 16), action="append", default=[],
                        help="leave the routine at this hook PC interpreted (repeatable)")
    parser.add_argument("--min-address", type=lambda value: int(value, 16), default=0x3c7e00,
                        help="first overlay address used by the recompiler (hex)")
    parser.add_argument("--max-instructions", type=int, default=24000)
    parser.add_argument("--additional-only", action="store_true",
                        help="leave existing bounds out of the output to build an independent batch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_instructions < 0:
        parser.error("--max-instructions must be nonnegative")
    if args.bounds.resolve() == args.output.resolve():
        parser.error("use a separate output file to review the candidate bounds")

    coverage = Coverage()
    original = args.bounds.read_text(encoding="utf-8-sig")
    for line in original.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        start, end, level = line.split()
        if level == "boot" or int(level) == args.level:
            coverage.insert(Span(int(start, 16), int(end, 16)))

    catalogue = read_catalogue(args.catalogue, args.level, args.min_address)
    if not catalogue:
        parser.error(f"catalogue has no functions for level {args.level}")
    samples = read_samples(args.samples)
    selected = select(catalogue, samples, coverage, sorted(args.protect), args.max_instructions)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        if not args.additional_only:
            out.write(original.rstrip() + "\n")
        for span, weight in selected:
            out.write(f"{span.start:08x}\t{span.end:08x}\t{args.level}\n")
            print(f"{span.start:08x}..{span.end:08x}: {weight} samples, {span.instructions} instructions")
    print(f"Added {len(selected)} ranges / {sum(span.instructions for span, _ in selected)} instructions")
    print(f"Selected {sum(weight for _, weight in selected)} of {samples.total()} samples")


if __name__ == "__main__":
    main()
