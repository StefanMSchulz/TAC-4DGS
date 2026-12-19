#!/usr/bin/env python3
"""Print the size of a bitstream folder the way the paper reports it.

The reported size is the sum of every file in <model>/bitstream, in MB = bytes / 1024**2.
Usage: python tools/bitstream_size.py <model>/bitstream [<model2>/bitstream ...]
"""
import os
import sys

for d in sys.argv[1:]:
    files = sorted(os.listdir(d))
    total = sum(os.path.getsize(os.path.join(d, f)) for f in files)
    print(f"{d}: {total} bytes = {total / 1024**2:.4f} MB (bytes/1024^2), {len(files)} files")
    for f in files:
        s = os.path.getsize(os.path.join(d, f))
        print(f"    {f:28s} {s:>10d}  {100 * s / total:5.1f}%")
