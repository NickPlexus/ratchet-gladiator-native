"""Catalogue indexed textures from capture_replay.rs dumps and validate a PNG pack."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


class CaptureReader:
    def __init__(self, path):
        self.path = path
        self.data = memoryview(path.read_bytes())
        self.offset = 0

    def read(self, size):
        end = self.offset + size
        if end > len(self.data):
            raise ValueError(f"Truncated capture: {self.path}")
        data = self.data[self.offset:end]
        self.offset = end
        return data

    def unpack(self, layout):
        return struct.unpack(layout, self.read(struct.calcsize(layout)))

    def count(self):
        return self.unpack("<I")[0]

    def finish(self):
        if self.offset != len(self.data):
            raise ValueError(f"Unexpected data at end of {self.path}")


def referenced_textures(path):
    capture = CaptureReader(path)
    capture.read(4 * 4)  # Target base, stride, width and height.
    capture.read(capture.count() * 4)  # Optional initial framebuffer.
    states = []
    for _ in range(capture.count()):
        registers = capture.unpack("<33Q")
        index, = capture.unpack("<i")
        states.append(index if registers[0] & 0x10 else -1)  # PRIM.TME.

    used = set()
    vertex_size = struct.calcsize("<HHI4sfffHHB")
    for _ in range(capture.count()):
        _, state = capture.unpack("<BI")
        used.add(states[state])
        capture.read(3 * vertex_size)
    for _ in range(capture.count()):
        _, _, _, _, words = capture.unpack("<QQQII")
        capture.read(words * 16)
    capture.read(capture.count() * struct.calcsize("<QQQII"))  # Downloads.
    keys = [capture.unpack("<Q")[0] for _ in range(capture.count())]
    capture.finish()
    return {keys[index] for index in used if index >= 0}


def texture_identity(path):
    texture = CaptureReader(path)
    tex0, _ = texture.unpack("<QQ")
    psm = (tex0 >> 20) & 63
    # Start with ordinary indexed textures. Framebuffer aliases and PSMT8H
    # palette views of render targets stay outside the replacement catalogue.
    if psm not in (0x13, 0x14):
        return None
    digest = hashlib.sha256(b"gladiator-indexed-rgba-v1\0")
    levels = []
    for _ in range(texture.count()):
        metadata = texture.read(12)
        width, height, size = struct.unpack("<III", metadata)
        if not width or not height or size != width * height * 4:
            raise ValueError(f"Invalid RGBA mip dimensions in {path}")
        digest.update(metadata)
        digest.update(texture.read(size))
        levels.append([width, height])
    palette_entries = texture.count()
    texture.read(palette_entries * 4)
    texture.finish()
    if palette_entries or not levels:
        raise ValueError(f"Unexpected indexed texture layout in {path}")
    return digest.hexdigest(), levels, psm


def make_catalog(directory):
    captures = sorted(directory.glob("*.cap"))
    if not captures:
        raise ValueError(f"No .cap files in {directory}")
    source_keys = {}
    entries = {}
    for capture in captures:
        for key in sorted(referenced_textures(capture)):
            if key not in source_keys:
                source_keys[key] = texture_identity(directory / f"{key:016x}.tex")
            identity = source_keys[key]
            if identity is None:
                continue
            digest, levels, psm = identity
            entry = entries.setdefault(digest, {"mips": levels, "formats": set(), "fields": set()})
            entry["formats"].add(f"0x{psm:02x}")
            entry["fields"].add(capture.stem)
    for entry in entries.values():
        entry["formats"] = sorted(entry["formats"])
        entry["fields"] = sorted(entry["fields"])
    return {"format": "gladiator-indexed-rgba-v1", "captures": len(captures), "textures": entries}


def check_pack(catalog, directory):
    from PIL import Image

    if catalog["format"] != "gladiator-indexed-rgba-v1":
        raise ValueError("Unsupported catalogue version")
    files = sorted(directory.glob("*.png"))
    if not files:
        raise ValueError(f"No PNG replacements in {directory}")
    errors = []
    for path in files:
        entry = catalog["textures"].get(path.stem)
        if entry is None:
            errors.append(f"{path.name}: unknown texture identity")
            continue
        width, height = entry["mips"][0]
        allowed_sizes = [(width * scale, height * scale) for scale in (2, 4)]
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.size not in allowed_sizes:
                    errors.append(f"{path.name}: expected PNG at {allowed_sizes}, got {image.size}")
                image.verify()
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    create = subcommands.add_parser("catalog", help="Index textures from a directory of .cap and .tex files")
    create.add_argument("captures", type=Path, help="Capture directory")
    create.add_argument("output", type=Path, help="Output catalogue JSON")
    check = subcommands.add_parser("check", help="Validate replacement names and dimensions (requires Pillow)")
    check.add_argument("catalog", type=Path)
    check.add_argument("pack", type=Path, help="Directory of PNG files named <texture-id>.png at ×2 or ×4")
    args = parser.parse_args()
    try:
        if args.command == "catalog":
            catalog = make_catalog(args.captures)
            with args.output.open("w", encoding="utf-8") as output:
                json.dump(catalog, output, indent=2, sort_keys=True)
                output.write("\n")
            print(f"{len(catalog['textures'])} indexed texture identities in {catalog['captures']} captures")
        else:
            catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
            print(f"Valid replacements: {check_pack(catalog, args.pack)}")
    except (OSError, ValueError, IndexError, KeyError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
