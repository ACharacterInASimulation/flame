"""Build the pinned 50B FineWeb-Edu GPT-2 corpus for E0. Rerun to resume an interrupted build."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import requests

# Adapted from yoco-flame/datasets/fineweb_edu_50b_gpt2/prepare.py.
REPO = Path(__file__).resolve().parents[2]
PINS = REPO / "configs/prefix_lm/fineweb_edu_50b_gpt2"
TARGET = 50_000_000_000
TOKENS_PER_SHARD = 100_000_000
EOT = 50256


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def fetch(source, record, local=None):
    url = f"https://huggingface.co/datasets/{source['source']}/resolve/{source['revision']}/{record['name']}"
    for attempt in range(12):
        try:
            if local is not None and local.is_file() and attempt == 0:
                data = local.read_bytes()
            else:
                with requests.get(url, params={"download": "true", **({"retry": attempt} if attempt else {})},
                                  stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_content(2**20):
                        data.extend(chunk)
                        if len(data) > record["size"]:
                            raise ValueError("Oversized response")
            if len(data) != record["size"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Source file size or SHA-256 mismatch")
            if struct.unpack_from("<3i", data) != (20240520, 1, TOKENS_PER_SHARD):
                raise ValueError("Invalid llm.c GPT-2 header")
            ids = np.frombuffer(data, dtype="<u2", offset=1024)
            if len(ids) != TOKENS_PER_SHARD or int(ids.max()) > EOT:
                raise ValueError("Invalid GPT-2 payload")
            return ids
        except (OSError, requests.RequestException, ValueError) as error:
            if attempt == 11:
                raise
            print(f"Retry {record['name']} after {type(error).__name__}: {str(error)[:110]}", flush=True)
            time.sleep(min(2**attempt, 35))


def write_at(fd, ids, offset):
    view = memoryview(ids).cast("B")
    digest = hashlib.sha256(view).hexdigest()
    while view:
        n = os.pwrite(fd, view[:8 * 2**20], offset)
        if not n:
            raise OSError("Short file write")
        view = view[n:]
        offset += n
    os.fsync(fd)
    return digest


def verify_file(path, segments):
    full = hashlib.sha256()
    with path.open("rb") as f:
        for item in segments:
            if f.tell() != item["offset_bytes"]:
                raise ValueError("Noncontiguous training segments")
            remaining = item["tokens"] * 2
            digest = hashlib.sha256()
            while remaining:
                block = f.read(min(8 * 2**20, remaining))
                if not block:
                    raise IOError(f"Unexpected EOF in {path}")
                full.update(block)
                digest.update(block)
                remaining -= len(block)
            if digest.hexdigest() != item["payload_sha256"]:
                raise IOError(f"Disk verification failed at {item['source_file']}")
        if f.read(1):
            raise IOError(f"Unexpected data after the final segment in {path}")
    return full.hexdigest()


def link_existing(source, output):
    """Verify both raw streams before publishing a separate view for the packed loader."""
    manifest = PINS / "dataset_manifest.json"
    pins = json.loads(manifest.read_bytes())
    paths = {}
    for split in ("val", "train"):
        path = (source / pins[f"{split}_file"]).resolve(strict=True)
        if path.stat().st_size != 2 * pins[f"{split}_tokens"]:
            raise ValueError(f"Unexpected size for {split}.bin")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != pins[f"{split}_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {split}.bin")
        print(f"Verified {split}.bin  {digest.hexdigest()}", flush=True)
        paths[output / pins[f"{split}_file"]] = path

    for link, target in paths.items():
        if (link.is_symlink() or link.exists()) and link.resolve() != target:
            raise ValueError(f"Conflicting file at {link}")
    published = output / manifest.name
    if published.exists() and published.read_bytes() != manifest.read_bytes():
        raise ValueError(f"Conflicting manifest at {published}")
    for link, target in paths.items():
        if not link.exists():
            link.symlink_to(target)
    if not published.exists():
        with published.open("xb") as stream:
            stream.write(manifest.read_bytes())
    print(f"Verified corpus at {output}", flush=True)


def build(args):
    root = args.output
    receipts = root / "receipts"
    source = json.loads((PINS / "sources.json").read_text())
    expected = json.loads((PINS / "dataset_manifest.json").read_text())
    if source["train_target"] != TARGET or len(source["train"]) != 1 + TARGET // TOKENS_PER_SHARD:
        raise ValueError("Unexpected source specification")
    published = root / "dataset_manifest.json"
    if published.exists():
        if published.read_bytes() != (PINS / published.name).read_bytes():
            raise ValueError("Output contains another dataset. Choose a fresh --output directory")
        for split in ("train", "val"):
            if (root / expected[f"{split}_file"]).stat().st_size != 2 * expected[f"{split}_tokens"]:
                raise ValueError(f"Unexpected size for {split}.bin")
        print(f"Corpus already published at {root}", flush=True)
        return
    sources = root / "sources.json"
    if sources.exists():
        if json.loads(sources.read_text()) != source:
            raise ValueError("Source specification differs from this build")
    elif any((root / name).exists() for name in ("train.bin", "train.partial", "val.bin", "receipts")):
        raise ValueError("Found data without the pinned sources.json. Choose a fresh --output directory")
    else:
        write_json(sources, source)
    receipts.mkdir(exist_ok=True)
    first = fetch(source, source["train"][0], args.first_shard)
    indices = np.flatnonzero(first == EOT)
    start = int(indices[0]) + 1  # begin train on the first whole document after the val/train boundary
    del indices

    val = fetch(source, source["validation"], args.val_shard)
    if val[0] != EOT or start != expected["training_source_skip"]:
        raise ValueError("Unexpected document boundary in the first shard")
    val = val[1:int(np.flatnonzero(val == EOT)[-1]) + 1]  # start on text, end on a document terminator
    val_path = root / "val.bin"
    with val_path.with_suffix(".partial").open("w+b") as f:
        sha = write_at(f.fileno(), val, 0)
    if sha != expected["val_sha256"]:
        raise ValueError("Validation stream differs from the pinned E0 corpus")
    val_path.with_suffix(".partial").replace(val_path)
    val_record = dict(source_file=source["validation"]["name"], offset_bytes=0, tokens=len(val), payload_sha256=sha)
    verify_file(val_path, [val_record])
    del val

    final = root / "train.bin"
    stage = final if final.exists() else root / "train.partial"
    fresh = not stage.exists()
    fd = os.open(stage, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if fresh:
            os.ftruncate(fd, 2 * TARGET)
        if os.fstat(fd).st_size != 2 * TARGET:
            raise IOError("Incorrect training file size")
        tasks = []
        for i, record in enumerate(source["train"]):
            base = i * TOKENS_PER_SHARD
            lo = max(0, start - base)
            hi = min(TOKENS_PER_SHARD, start + TARGET - base)
            offset = 2 * (base + lo - start)
            tasks.append((i, record, lo, hi, offset))

        def unpack(task):
            i, record, lo, hi, offset = task
            receipt = receipts / (record["name"] + ".json")
            meta = dict(source_file=record["name"], source_sha256=record["sha256"],
                        source_token_start=lo, tokens=hi-lo, offset_bytes=offset)
            if receipt.exists() and not fresh:
                saved = json.loads(receipt.read_text())
                if all(saved[k] == v for k, v in meta.items()):
                    return saved
            ids = first if i == 0 else fetch(source, record)
            meta["payload_sha256"] = write_at(fd, ids[lo:hi], offset)
            write_json(receipt, meta)
            return meta

        print(f"Preparing {TARGET:,} tokens on {args.workers} workers. Validation: {val_record['tokens']:,}.", flush=True)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(unpack, task) for task in tasks]
            done = 0
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                done += future.result()["tokens"]
                if i == 1 or i % 5 == 0 or i == len(futures):
                    print(f"{time.strftime('%F %T')}  {done:,} / {TARGET:,} tokens ({i}/{len(futures)})", flush=True)
        segments = [future.result() for future in futures]
    finally:
        os.close(fd)
    if sum(s["tokens"] for s in segments) != TARGET:
        raise IOError("Incomplete output")
    print("Verifying the complete training file against the per-source payload hashes.", flush=True)
    full_hash = verify_file(stage, segments)
    if full_hash != expected["train_sha256"]:
        raise ValueError("Training stream differs from the pinned E0 corpus")
    if stage != final:
        stage.replace(final)
    manifest = dict(source=source["source"], revision=source["revision"], original_dataset=source["original_dataset"],
                    subset=source["subset"], format="headerless little-endian uint16, contiguous GPT-2 tokens",
                    tokenizer="tiktoken/gpt2", vocab_size=50257, eos_token_id=EOT, train_tokens=TARGET,
                    val_tokens=val_record["tokens"], train_file=final.name, train_sha256=full_hash,
                    val_file=val_path.name, val_sha256=val_record["payload_sha256"],
                    validation_source_skip=1, training_source_skip=start,
                    source_files="sources.json", source_slices="receipts/")
    if manifest != expected:
        raise ValueError("Generated corpus metadata differs from the pinned E0 manifest")
    write_json(published, expected)
    print(f"COMPLETE {TARGET:,} training tokens. SHA-256 {full_hash}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "datasets" / PINS.name)
    parser.add_argument("--link-existing", type=Path, metavar="DIR",
                        help="Check existing train.bin and val.bin and link them into a separate output directory")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--first-shard", type=Path)
    parser.add_argument("--val-shard", type=Path)
    args = parser.parse_args()
    if args.link_existing and args.output.resolve() == args.link_existing.resolve():
        parser.error("Choose a separate --output directory to leave the original files untouched")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.link_existing:
            link_existing(args.link_existing, args.output)
        else:
            build(args)
