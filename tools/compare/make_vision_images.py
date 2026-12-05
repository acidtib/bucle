#!/usr/bin/env python3
import argparse
import hashlib
import struct
import zlib
from pathlib import Path


def clip(value):
    if value < 0:
        return 0
    if value > 255:
        return 255
    return value


def texture(seed, x, y):
    value = (seed + x * 374761393 + y * 668265263) & 0xFFFFFFFF
    value = ((value ^ (value >> 13)) * 1274126177) & 0xFFFFFFFF
    return (value ^ (value >> 16)) & 0xFFFFFFFF


def rgb_rows(width, height, seed):
    rows = []
    for y in range(height):
        row = bytearray()
        green = int(y * 255 / max(1, height - 1))
        for x in range(width):
            red = int(x * 255 / max(1, width - 1))
            noise = texture(seed, x, y)
            row.append(clip(red + (noise & 31) - 16))
            row.append(clip(green + ((noise >> 5) & 31) - 16))
            row.append(clip(((red + green) >> 1) + ((noise >> 10) & 31) - 16))
        rows.append(row)
    return rows


def rgba_rows(width, height, seed):
    rows = []
    for y in range(height):
        row = bytearray()
        green = int(y * 255 / max(1, height - 1))
        for x in range(width):
            red = int(x * 255 / max(1, width - 1))
            noise = texture(seed, x, y)
            alpha = 32 + int(x * 223 / max(1, width - 1))
            row.append(clip(red + (noise & 31) - 16))
            row.append(clip(green + ((noise >> 5) & 31) - 16))
            row.append(clip(((red * 3 + green) >> 2) + ((noise >> 10) & 31) - 16))
            row.append(alpha)
        rows.append(row)
    return rows


def gray_rows(width, height, seed):
    rows = []
    for y in range(height):
        row = bytearray()
        green = int(y * 255 / max(1, height - 1))
        for x in range(width):
            red = int(x * 255 / max(1, width - 1))
            noise = texture(seed, x, y)
            row.append(clip(((red * 3 + green) >> 2) + ((noise >> 7) & 63) - 32))
        rows.append(row)
    return rows


def chunk(kind, payload):
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def write_png(path, width, height, color_type, rows):
    raw = b"".join(b"\x00" + bytes(row) for row in rows)
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n"
    data += chunk(b"IHDR", header)
    data += chunk(b"IDAT", zlib.compress(raw, 6))
    data += chunk(b"IEND", b"")
    path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("compare-output/vision/images"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("tiny40", 40, 40, 2, rgb_rows, 101),
        ("odd41x37", 41, 37, 2, rgb_rows, 102),
        ("odd123x77", 123, 77, 2, rgb_rows, 103),
        ("size640x480", 640, 480, 2, rgb_rows, 104),
        ("size1000x640", 1000, 640, 2, rgb_rows, 105),
        ("over3000x2400", 3000, 2400, 2, rgb_rows, 106),
        ("rgba320x240", 320, 240, 6, rgba_rows, 107),
        ("gray240x160", 240, 160, 0, gray_rows, 108),
    ]
    for stem, width, height, color_type, make_rows, seed in cases:
        path = args.out / f"{stem}.png"
        write_png(path, width, height, color_type, make_rows(width, height, seed))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{path} {width}x{height} {digest}", flush=True)


if __name__ == "__main__":
    main()
