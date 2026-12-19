"""A stand-in for Genera's `generate` and `edit` commands, with no GPU.

    python3 tools/genera_fake_job.py generate <weights> <out.png> <prompt> [size=..] [steps=..] [seed=..]
    python3 tools/genera_fake_job.py edit <weights> <source.png> <out.png> <instruction> [steps=..] [seed=..]

It says what the real commands say as they go (`generate: step 10`, ...), a
step every tenth of a second, and writes a placeholder picture: a pattern
whose colours come from the prompt, or for an edit the source picture with a
band of colour from the instruction laid over it. The server runs it with
`serve <dir> runner="python3 tools/genera_fake_job.py"`, so that the server
and the app can be tried without a GPU. Only the standard library is used.
"""

import hashlib
import math
import struct
import sys
import time
import zlib


def options(args):
    out = {}
    for a in args:
        if "=" in a:
            k, v = a.split("=", 1)
            out[k] = v
    return out


def colours(text):
    h = hashlib.sha256(text.encode()).digest()
    return [(h[i], h[i + 1], h[i + 2]) for i in range(0, 12, 3)]


def write_png(path, width, height, rows):
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def read_png(path):
    """8-bit RGB or RGBA, not interlaced: what Genera and the app write."""
    data = open(path, "rb").read()
    pos, idat = 8, b""
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    if depth != 8 or ctype not in (2, 6):
        raise SystemExit(f"fake: cannot read {path} (bit depth {depth}, colour type {ctype})")
    bpp = 3 if ctype == 2 else 4
    raw = zlib.decompress(idat)
    stride = w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        rows.append([line[x * bpp + k] for x in range(w) for k in range(3)])
    return w, h, rows


def pattern(prompt, size, seed):
    cs = colours(f"{prompt}#{seed}")
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            u, v = x / size, y / size
            r = math.hypot(u - 0.5, v - 0.5)
            t = 0.5 + 0.5 * math.sin(r * 28.0 + u * 3.0)
            top = [cs[0][k] * (1 - v) + cs[1][k] * v for k in range(3)]
            ring = cs[2] if r < 0.3 else cs[3]
            row += [int(top[k] * (1 - 0.45 * t) + ring[k] * 0.45 * t) for k in range(3)]
        rows.append(row)
    return rows


def edited(rows, w, h, instruction):
    c = colours(instruction)[0]
    out = []
    for y in range(h):
        row = list(rows[y])
        if h * 0.35 < y < h * 0.65:
            for x in range(w):
                for k in range(3):
                    row[x * 3 + k] = (row[x * 3 + k] + c[k]) // 2
        out.append(row)
    return out


def main():
    kind, args = sys.argv[1], sys.argv[2:]
    opts = options(args)
    plain = [a for a in args if "=" not in a]
    steps = int(opts.get("steps", "30"))
    seed = int(opts.get("seed", "0"))
    say = lambda line: print(f"{kind}: {line}", flush=True)
    say("tokenizer (1 ms)")
    time.sleep(0.2)
    say("text encoder loaded (0.2 s)")
    say("prompt: 12 tokens")
    time.sleep(0.2)
    say("transformer loaded (0.2 s)")
    for i in range(steps):
        time.sleep(0.1)
        if (i + 1) % 5 == 0 or i + 1 == steps:
            say(f"step {i + 1}")
    say("VAE loaded (0.1 s)")
    if kind == "generate":
        out, prompt = plain[1], plain[2]
        size = min(int(opts.get("size", "1024")), 512)
        rows, w, h = pattern(prompt, size, seed), size, size
    elif kind == "edit":
        source, out, prompt = plain[1], plain[2], plain[3]
        w, h, rows = read_png(source)
        rows = edited(rows, w, h, prompt)
    else:
        raise SystemExit(f"fake: unknown command {kind}")
    write_png(out, w, h, rows)
    say("decoded (0.1 s)")
    print(out)


if __name__ == "__main__":
    main()
