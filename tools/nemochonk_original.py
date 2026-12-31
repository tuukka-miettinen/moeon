#!/usr/bin/env python3
"""Install the original AtomicChat NemoChonk beside a verified Uncensored pair.

The two pinned releases have identical tensor offsets and lengths. Keep the
100 original Q8 output projections in a small GGUF and reference the other
948 tensors in place. Check the SHA-256 of both entire reconstructed files
before publishing the directory. No edits to existing models.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import urllib.request

URL = ("https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/resolve/"
       "2124c7d6cc46cd6d864b9b4816c8ddd9e735d923/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE")
DOCS = Path(__file__).resolve().parents[1] / "docs"
SIDE = "original-projections.gguf"
# The directory offsets are specific to these two exact GGUF v3 headers.
# Never interpret a tensor record until its complete header hash matches.
HEADERS = (
    (31282506496, 19226880, 19178326, "561b5f444f51055c8bb18b7b81634885091d1890dba8bbb5162cf0ffebf7e3f7"),
    (22100037408, 35456, 106, "c1f8e21d0bfcd496d06a7944ac72c51485cd044006b40220c0390782b58f9bec"),
)
PROJECTIONS = {"attn_output.weight", "ffn_down_shexp.weight", "ffn_latent_up.weight", "ffn_down.weight"}


def manifest(name):
    lines = (DOCS / name).read_text().splitlines()
    return [line.split() for line in lines if line.strip()]


def fetch(name, start, size, total):
    end = start + size - 1
    req = urllib.request.Request(f"{URL}/{name}", headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                    raise ValueError(f"{name} server did not honor the requested byte range")
                data = response.read(size + 1)
                if len(data) != size:
                    raise OSError("incomplete download")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def projections(header, spec):
    total, length, pos, digest = spec
    if len(header) != length or hashlib.sha256(header).hexdigest() != digest:
        raise ValueError("unexpected GGUF header")
    for _ in range(struct.unpack_from("<Q", header, 8)[0]):
        start = pos
        n = struct.unpack_from("<Q", header, pos)[0]
        pos += 8
        name = header[pos:pos+n].decode()
        pos += n
        rank = struct.unpack_from("<I", header, pos)[0]
        pos += 4
        width, height = struct.unpack_from("<QQ", header, pos)
        pos += 8*rank
        kind, offset = struct.unpack_from("<IQ", header, pos)
        pos += 12
        if name.split(".", 2)[-1] in PROJECTIONS:
            size = width * height // 32 * 34
            if rank != 4 or kind != 8 or offset + length + size > total:
                raise ValueError(f"unexpected projection layout for {name}")
            yield length + offset, size, header[start:pos-8]


def string(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def side_header(records):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(records), 3))
    for k, v in (("general.architecture", "nemochonk"), ("general.name", "NemoChonk Nano 95B A7B Preview")):
        header += string(k) + struct.pack("<I", 8) + string(v)
    header += string("moeon.original.version") + struct.pack("<II", 4, 1)
    pos = 0
    for _, _, size, record in records:
        header += record + struct.pack("<Q", pos)
        pos += size
    header += bytes(-len(header) % 32)
    return header


def check_shard(source, header, spans, side, expected):
    """Hash the base and the reconstructed shard together in one sequential scan."""
    base, original = hashlib.sha256(), hashlib.sha256()
    with source.open("rb") as f:
        def consume(length, data):
            while length:
                chunk = f.read(min(length, 8 << 20))
                if not chunk:
                    raise ValueError(f"truncated file {source}")
                base.update(chunk)
                if data is None:
                    original.update(chunk)
                length -= len(chunk)
            if data is not None:
                original.update(data)
        consume(len(header), header)
        for offset, size in spans:
            if offset < f.tell():
                raise ValueError("overlapping projections")
            consume(offset - f.tell(), None)
            consume(size, side.read(size))
        consume(source.stat().st_size - f.tell(), None)
    if (base.hexdigest(), original.hexdigest()) != expected:
        raise ValueError(f"SHA-256 mismatch in {source.name} or the reconstructed original")
    print(f"Verified both versions of {source.name}", flush=True)


def prepare(base, dest, get=fetch):
    base = base.resolve(strict=True)
    names = manifest("nemochonk-original.sha256")
    old = manifest("nemochonk.sha256")
    if len(names) != 2 or sorted(f.name for f in base.glob("*.gguf")) != [name for _, name in old]:
        raise ValueError("supply the directory containing exactly the two pinned Uncensored GGUFs")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"destination already exists: {dest}")
    records, headers = [], []
    for i, (total, size, _, _) in enumerate(HEADERS):
        if (base / old[i][1]).stat().st_size != total:
            raise ValueError("wrong base shard size")
        header = get(names[i][1], 0, size, total)
        records.extend((i, *r) for r in projections(header, HEADERS[i]))
        headers.append(header)
    records.sort()
    if len(records) != 100:
        raise ValueError("expected exactly 100 output projections")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".moeon-original-", dir=dest.parent))
    try:
        # Keep only a handful of transfers and 38 MiB matrices in flight.
        def download(record):
            i, offset, size, _ = record
            return get(names[i][1], offset, size, HEADERS[i][0])
        with (tmp / SIDE).open("w+b") as side:
            index = side_header(records)
            side.write(index)
            with ThreadPoolExecutor(4) as pool:
                for start in range(0, len(records), 4):
                    for data in pool.map(download, records[start:start+4]):
                        side.write(data)
            side.seek(0)
            if side.read(len(index)) != index:
                raise ValueError("invalid projection index")
            for i, (sha, filename) in enumerate(old):
                spans = [(off, size) for part, off, size, _ in records if part == i]
                check_shard(base / filename, headers[i], spans, side, (sha, names[i][0]))
            if side.read(1):
                raise ValueError("unexpected trailing data")
        (tmp / "shared").symlink_to(base, target_is_directory=True)
        if (base / "LICENSE.md").is_file():
            shutil.copyfile(base / "LICENSE.md", tmp / "LICENSE.md")
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f"Installed {dest}. Keep {base} in place.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="directory with the pinned Uncensored GGUF pair")
    parser.add_argument("destination", type=Path, help="new directory for the original checkpoint")
    args = parser.parse_args()
    prepare(args.base, args.destination)
