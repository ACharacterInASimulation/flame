"""Read fixed-length training rows without tokenization or an Arrow cache rebuild."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info


@dataclass(frozen=True)
class PackedSource:
    kind: str
    directory: str
    split: str
    seed: int | None


def packed_example(sample, seq_len):
    """Validate an already packed Hugging Face row before collating it."""
    ids = torch.as_tensor(sample['input_ids'])
    if ids.shape != (seq_len,):
        raise ValueError(f"Expected packed input_ids of length {seq_len}, got shape {tuple(ids.shape)}")
    if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
        raise ValueError("Packed input_ids must contain integer token IDs")
    row = {'input_ids': ids.long()}
    if sample.get('cu_seqlens') is not None:
        offsets = torch.as_tensor(sample['cu_seqlens'])
        if offsets.is_floating_point() or offsets.is_complex() or offsets.dtype == torch.bool:
            raise ValueError("cu_seqlens must contain integer offsets")
        row['cu_seqlens'] = offsets.long()
    return row


def _parquet_batches(path, length, seq_len, start, stop):
    """Seek past complete row groups on resume and decode only the requested rows."""
    with pq.ParquetFile(path) as reader:
        if 'input_ids' not in reader.schema_arrow.names:
            raise ValueError(f"Missing input_ids in {path}")
        if reader.metadata.num_rows != length:
            raise ValueError(f"Row count for {path} differs from the manifest")
        offset = 0
        for group in range(reader.num_row_groups):
            end = offset + reader.metadata.row_group(group).num_rows
            if end <= start:
                offset = end
                continue
            for batch in reader.iter_batches(batch_size=256, columns=['input_ids'], row_groups=[group]):
                lo, hi = max(start - offset, 0), min(stop - offset, batch.num_rows)
                offset += batch.num_rows
                if lo < hi:
                    column = batch.column('input_ids').slice(lo, hi - lo)
                    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)
                            or pa.types.is_fixed_size_list(column.type)):
                        raise ValueError(f"Expected a list of token IDs in {path}")
                    if column.null_count or not np.all(column.value_lengths().to_numpy() == seq_len):
                        raise ValueError(f"Invalid packed row length in {path}, expected {seq_len}")
                    values = column.flatten()
                    if values.null_count or not pa.types.is_integer(values.type):
                        raise ValueError(f"Expected non-null integer token IDs in {path}")
                    yield torch.from_numpy(values.to_numpy().astype(np.int64)).view(-1, seq_len)
                if offset >= stop:
                    return


class PackedRows(IterableDataset):
    """Shard the same seeded block order across ranks and DataLoader workers.

    Each worker owns a contiguous range of the ordered rows. Its checkpoint
    needs only the epoch and position within that range, even with prefetch.
    """

    def __init__(self, source: PackedSource, seq_len: int, rank: int, world_size: int, num_workers: int):
        self.source = source
        self.seq_len = seq_len
        self.rank = rank
        self.workers = max(1, num_workers)
        self.partitions = world_size * self.workers
        self.epoch = self.row = 0
        directory = Path(source.directory)
        payload = (directory / 'dataset_manifest.json').read_bytes()
        manifest = json.loads(payload)
        self.eos_token_id = manifest.get('eos_token_id')
        self.signature = (
            hashlib.sha256(payload).hexdigest(), source.kind, source.split, source.seed,
            seq_len, rank, world_size, self.workers,
        )
        if source.kind == 'packed_parquet':
            if source.split != 'train':
                raise ValueError("packed_parquet uses a single train split per directory")
            if manifest['max_seq_length'] != seq_len:
                raise ValueError(f"Packed row length {manifest['max_seq_length']} differs from training.seq_len {seq_len}")
            self.blocks = []
            for shard in manifest['shards']:
                path = directory / shard['filename']
                rows = shard.get('num_sequences')
                if rows is None:
                    rows = pq.read_metadata(path).num_rows
                self.blocks.append((path, rows))
        else:
            split = 'val' if source.split == 'validation' else source.split
            if split not in ('train', 'val'):
                raise ValueError("packed_bin split must be train, val or validation")
            if not manifest.get('format', '').startswith('headerless little-endian uint16'):
                raise ValueError("packed_bin requires headerless little-endian uint16 token IDs")
            self.path = directory / manifest[f'{split}_file']
            tokens = manifest[f'{split}_tokens']
            if self.path.stat().st_size != 2 * tokens:
                raise ValueError(f"File size for {self.path} differs from the manifest")
            # Shuffle blocks, keeping contiguous reads within each block. Drop
            # only the incomplete last window, before partitioning the stream.
            rows = tokens // seq_len
            self.blocks = [(start, min(1024, rows - start)) for start in range(0, rows, 1024)]

        self.total = sum(length for _, length in self.blocks)
        if self.total < self.partitions:
            raise ValueError(f"Need at least {self.partitions} complete packed rows, got {self.total}")

    def state_dict(self):
        return {'epoch': self.epoch, 'row': self.row, 'signature': self.signature}

    def load_state_dict(self, state):
        if state['signature'] != self.signature:
            raise ValueError("Packed dataset, seed, sequence length or worker layout changed since the checkpoint")
        self.epoch, self.row = state['epoch'], state['row']

    def __iter__(self):
        worker = get_worker_info()
        partition = self.rank * self.workers + (worker.id if worker else 0)
        first = self.total * partition // self.partitions
        last = self.total * (partition + 1) // self.partitions
        if self.source.kind == 'packed_bin':
            tokens = np.memmap(self.path, mode='r', dtype='<u2', shape=(self.total, self.seq_len))
        while True:
            order = np.arange(len(self.blocks))
            if self.source.seed is not None:
                np.random.default_rng(self.source.seed + self.epoch).shuffle(order)
            offset = 0
            for index in order:
                block, length = self.blocks[index]
                start = max(first + self.row - offset, 0)
                stop = min(last - offset, length)
                if start < stop:
                    if self.source.kind == 'packed_bin':
                        batches = (
                            torch.from_numpy(tokens[block + i:block + min(i + 256, stop)].astype(np.int64))
                            for i in range(start, stop, 256)
                        )
                    else:
                        batches = _parquet_batches(block, length, self.seq_len, start, stop)
                    for batch in batches:
                        for ids in batch:
                            self.row += 1
                            yield {'input_ids': ids}
                offset += length
                if offset >= last:
                    break
            self.row = 0
            self.epoch += 1
