"""Sharded uint16 token dataset with DDP rank-independent sampling and WSD HQ annealing mix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class _ShardPool:
    arrays: tuple[np.memmap, ...]
    max_starts: np.ndarray
    cdf: np.ndarray
    total_tokens: int


def _open_pool(paths: list[Path], kontext: int) -> _ShardPool | None:
    arrays: list[np.memmap] = []
    weights: list[int] = []
    total_tokens = 0
    for p in paths:
        if not p.exists() or p.stat().st_size < 4:
            continue
        arr = np.memmap(p, dtype=np.uint16, mode='r')
        usable = len(arr) - kontext - 1
        if usable > 0:
            arrays.append(arr)
            weights.append(usable)
            total_tokens += len(arr)
    if not arrays:
        return None
    w = np.array(weights, dtype=np.float64)
    cdf = np.cumsum(w / w.sum())
    cdf[-1] = 1.0
    return _ShardPool(
        arrays=tuple(arrays),
        max_starts=np.array(weights, dtype=np.int64),
        cdf=cdf,
        total_tokens=total_tokens,
    )


def _sample_from_pool(
    pool: _ShardPool,
    count: int,
    kontext: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if count <= 0:
        empty = np.empty((0, kontext), dtype=np.int64)
        return empty, empty

    x = np.empty((count, kontext), dtype=np.int64)
    y = np.empty((count, kontext), dtype=np.int64)

    if len(pool.arrays) == 1:
        arr = pool.arrays[0]
        starts = rng.integers(0, int(pool.max_starts[0]), size=count)
        for idx, s in enumerate(starts):
            s_i = int(s)
            x[idx] = arr[s_i:s_i + kontext]
            y[idx] = arr[s_i + 1:s_i + 1 + kontext]
        return x, y

    shard_picks = np.searchsorted(pool.cdf, rng.random(count), side='right')
    shard_picks = np.minimum(shard_picks, len(pool.arrays) - 1)
    for si in np.unique(shard_picks):
        mask = np.flatnonzero(shard_picks == si)
        arr = pool.arrays[int(si)]
        starts = rng.integers(0, int(pool.max_starts[int(si)]), size=len(mask))
        for row_idx, s in zip(mask, starts):
            s_i = int(s)
            x[row_idx] = arr[s_i:s_i + kontext]
            y[row_idx] = arr[s_i + 1:s_i + 1 + kontext]
    return x, y


class ShardedTokenDataset:
    """Streams random context windows from sharded uint16 memmaps with optional HQ decay mixing."""

    def __init__(
        self,
        data_dir: Path | str,
        kontext: int,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        hq_ratio: float = 0.90,
    ):
        self.data_dir = Path(data_dir)
        self.kontext = int(kontext)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.hq_ratio = float(hq_ratio)
        self.seed = int(seed)
        self.resume_count = 0
        self.rng = np.random.default_rng(self.seed + 1009 * self.rank)

        main_dir = self.data_dir / 'main_shards'
        main_paths = sorted(main_dir.glob('*.bin')) if main_dir.is_dir() else []
        if not main_paths:
            fallback = self.data_dir / 'train.bin'
            if fallback.exists():
                main_paths = [fallback]

        main_pool = _open_pool(main_paths, self.kontext)
        if main_pool is None:
            raise FileNotFoundError(
                f'No usable training shards found in {self.data_dir} '
                f'(checked main_shards/*.bin and train.bin for kontext={self.kontext}).'
            )
        self.main_pool = main_pool

        hq_dir = self.data_dir / 'hq_shards'
        hq_paths = sorted(hq_dir.glob('*.bin')) if hq_dir.is_dir() else []
        self.hq_pool = _open_pool(hq_paths, self.kontext) if hq_paths else None

    def state_dict(self) -> dict:
        """Return the sampler RNG state plus the metadata needed to validate a resume."""
        return {
            'bit_generator_state': self.rng.bit_generator.state,
            'seed': self.seed,
            'rank': self.rank,
            'world_size': self.world_size,
            'resume_count': self.resume_count,
        }

    def reseed(self, salt: int) -> None:
        """Start a fresh deterministic stream when no matching saved RNG state exists.

        ``salt`` is normally the resume step, so the new stream does not replay the initial one.
        """
        entropy = [self.seed, self.rank, self.world_size, int(salt), 0x5E5D]
        self.rng = np.random.default_rng(np.random.SeedSequence(entropy))

    def load_state_dict(self, state: dict) -> bool:
        """Restore the RNG stream; return True on exact restore, False if it had to reseed.

        A state saved for another rank or world size cannot be continued, so the stream is
        reseeded deterministically instead.
        """
        self.resume_count = int(state.get('resume_count', 0)) + 1
        if (
            'bit_generator_state' not in state
            or int(state.get('rank', -1)) != self.rank
            or int(state.get('world_size', -1)) != self.world_size
        ):
            self.reseed(self.resume_count)
            return False
        self.rng.bit_generator.state = state['bit_generator_state']
        return True

    @property
    def main_tokens(self) -> int:
        return self.main_pool.total_tokens

    @property
    def hq_tokens(self) -> int:
        return self.hq_pool.total_tokens if self.hq_pool is not None else 0

    @property
    def has_hq(self) -> bool:
        return self.hq_pool is not None

    def summary(self) -> str:
        hq_str = (
            f'{self.hq_tokens / 1e6:.1f}M tok ({len(self.hq_pool.arrays)} shards)'
            if self.hq_pool is not None
            else 'none'
        )
        return (
            f'main {self.main_tokens / 1e6:.1f}M tok ({len(self.main_pool.arrays)} shards), '
            f'hq {hq_str}'
        )

    def sample_batch(self, batch_size: int, use_hq_phase: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Sample (x, y) int64 arrays of shape (batch_size, kontext)."""
        batch_size = int(batch_size)
        if not use_hq_phase or self.hq_pool is None or self.hq_ratio <= 0.0:
            return _sample_from_pool(self.main_pool, batch_size, self.kontext, self.rng)
        if self.hq_ratio >= 1.0:
            return _sample_from_pool(self.hq_pool, batch_size, self.kontext, self.rng)

        n_hq = int((self.rng.random(batch_size) < self.hq_ratio).sum())
        n_main = batch_size - n_hq
        if n_hq == 0:
            return _sample_from_pool(self.main_pool, batch_size, self.kontext, self.rng)
        if n_main == 0:
            return _sample_from_pool(self.hq_pool, batch_size, self.kontext, self.rng)

        x_hq, y_hq = _sample_from_pool(self.hq_pool, n_hq, self.kontext, self.rng)
        x_main, y_main = _sample_from_pool(self.main_pool, n_main, self.kontext, self.rng)
        x = np.concatenate([x_hq, x_main], axis=0)
        y = np.concatenate([y_hq, y_main], axis=0)
        perm = self.rng.permutation(batch_size)
        return x[perm], y[perm]


class SyntheticTokenDataset:
    """In-memory random token generator for zero-I/O GPU throughput and VRAM smoke tests."""

    def __init__(self, kontext: int, vocab_size: int = 32768, rank: int = 0, seed: int = 42):
        self.kontext = int(kontext)
        self.vocab_size = int(vocab_size)
        self.rng = np.random.default_rng(int(seed) + 1009 * int(rank))
        self.main_tokens = 0
        self.hq_tokens = 0
        self.has_hq = False

    def summary(self) -> str:
        return f'synthetic (vocab={self.vocab_size}, kontext={self.kontext})'

    def state_dict(self) -> dict:
        return {}

    def reseed(self, salt: int) -> None:
        del salt

    def load_state_dict(self, state: dict) -> bool:
        del state
        return True

    def sample_batch(self, batch_size: int, use_hq_phase: bool = False) -> tuple[np.ndarray, np.ndarray]:
        del use_hq_phase
        buf = self.rng.integers(0, self.vocab_size, size=(int(batch_size), self.kontext + 1), dtype=np.int64)
        return buf[:, :-1].copy(), buf[:, 1:].copy()
