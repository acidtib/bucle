#!/usr/bin/env python3
"""Check Bucle's native expert decode bit for bit against the reference formula.

Reads the official safetensors directly and decodes with the same NumPy formula as
llama.cpp's Inkling 2 converter (`conversion/inkling2.py`, `_dequant_expert_chunk`):

    NVFP4: E2M1[nibble] * E4M3(block scale), then * (amax / outer_scale_denominator)
    MXFP8: E4M3[byte] * 2^(scale - 127)

Native `w13` interleaves gate and up rows; Bucle stores all gate rows, then all up rows.
"""

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


def e4m3_table():
    codes = np.arange(256, dtype=np.uint8)
    exponent = ((codes & 0x7F) >> 3).astype(np.int32)
    mantissa = (codes & 7).astype(np.float32)
    values = np.where(exponent == 0, np.ldexp(mantissa, -9), np.ldexp(1 + mantissa / 8, exponent - 7))
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values.astype(np.float32)


E4M3 = e4m3_table()
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
DTYPES = {"U8": np.uint8, "F8_E4M3": np.uint8, "F32": np.float32}


class Checkpoint:
    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        length = struct.unpack("<Q", bytes(self.data[:8]))[0]
        self.header = json.loads(bytes(self.data[8:8 + length]))
        self.start = 8 + length

    def tensor(self, name):
        entry = self.header[name]
        begin, end = entry["data_offsets"]
        raw = self.data[self.start + begin:self.start + end]
        return raw.view(DTYPES[entry["dtype"]]).reshape(entry["shape"]), entry["dtype"]


def reference(checkpoint, layer, expert, matrix):
    prefix = f"model.llm.layers.{layer}.mlp.experts.{'w13_weight' if matrix == 'gate-up' else 'w2_weight'}"
    weight, dtype = checkpoint.tensor(prefix)
    scales, _ = checkpoint.tensor(prefix + "_scale")
    packed = np.asarray(weight[expert])
    scale = np.asarray(scales[expert])
    if dtype == "U8":
        values = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.float32)
        values[:, 0::2] = E2M1[packed & 15]
        values[:, 1::2] = E2M1[packed >> 4]
        values.reshape(values.shape[0], -1, 16)[:] *= E4M3[scale][:, :, None]
        amax = float(checkpoint.tensor(prefix + "_amax")[0][expert])
        denominator = float(checkpoint.tensor(prefix + "_outer_scale_denominator")[0][0])
        values *= np.float32(amax) / np.float32(denominator)
    else:
        values = E4M3[packed]
        values.reshape(values.shape[0], -1, 32)[:] *= np.ldexp(
            np.ones(scale.shape, dtype=np.float32), scale.astype(np.int32) - 127)[:, :, None]
    if matrix == "gate-up":
        values = np.concatenate([values[0::2], values[1::2]])
    return values, dtype


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("experts", type=Path, help="sidecar written by bucle convert-experts")
    parser.add_argument("checkpoint", type=Path, help="directory with the native safetensors")
    parser.add_argument("--bucle", type=Path, default=Path("target/release/bucle"))
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 6, 17, 19, 20, 23])
    parser.add_argument("--expert-ids", type=int, nargs="+", default=[0, 63, 127])
    args = parser.parse_args()
    checkpoint = Checkpoint(args.checkpoint / "model-00001-of-00001.safetensors")
    failures = 0
    for layer in args.layers:
        for expert in args.expert_ids:
            for matrix in ("gate-up", "down"):
                expected, dtype = reference(checkpoint, layer, expert, matrix)
                result = subprocess.run(
                    [args.bucle, "expert-rows", args.model, "--experts", args.experts,
                     "--layer", str(layer), "--expert", str(expert), "--matrix", matrix,
                     "--rows", str(expected.shape[0])],
                    check=True, capture_output=True)
                actual = np.frombuffer(result.stdout, dtype="<f4").reshape(expected.shape)
                same = np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
                failures += not same
                fmt = "NVFP4" if dtype == "U8" else "MXFP8"
                detail = "" if same else f" ({int((actual.view(np.uint32) != expected.view(np.uint32)).sum())} differing values)"
                print(f"layer {layer:2d} {fmt} expert {expert:3d} {matrix:<7} {expected.shape}: "
                      f"{'bit-identical' if same else 'MISMATCH'}{detail}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
