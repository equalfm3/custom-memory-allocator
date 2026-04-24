"""Measure internal and external fragmentation over allocation patterns.

Tests sequential, random, and adversarial patterns against pool and slab
allocators, tracking fragmentation metrics over time.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field

from ..pool.multi_pool import MultiPool
from ..slab.slab_cache import SlabCache


@dataclass
class FragmentationSnapshot:
    """A point-in-time fragmentation measurement."""

    step: int
    internal_frag: float
    external_frag: float
    allocated_bytes: int
    requested_bytes: int
    total_capacity: int


@dataclass
class FragmentationTracker:
    """Tracks fragmentation metrics over a sequence of operations."""

    allocator_name: str
    _snapshots: list[FragmentationSnapshot] = field(default_factory=list)
    _total_requested: int = field(default=0)
    _total_allocated: int = field(default=0)

    def record(self, step: int, requested: int, allocated: int,
               total_capacity: int, largest_free: int = 0,
               total_free: int = 0) -> FragmentationSnapshot:
        """Record a fragmentation snapshot."""
        self._total_requested += requested
        self._total_allocated += allocated
        internal = (
            (self._total_allocated - self._total_requested) / self._total_allocated
            if self._total_allocated > 0 else 0.0
        )
        external = 1.0 - (largest_free / total_free) if total_free > 0 else 0.0
        snap = FragmentationSnapshot(
            step=step, internal_frag=internal, external_frag=external,
            allocated_bytes=self._total_allocated,
            requested_bytes=self._total_requested, total_capacity=total_capacity,
        )
        self._snapshots.append(snap)
        return snap

    @property
    def snapshots(self) -> list[FragmentationSnapshot]:
        """All recorded snapshots."""
        return list(self._snapshots)

    def summary(self) -> dict[str, float]:
        """Return summary statistics."""
        if not self._snapshots:
            return {"avg_internal": 0.0, "avg_external": 0.0, "max_internal": 0.0}
        internals = [s.internal_frag for s in self._snapshots]
        externals = [s.external_frag for s in self._snapshots]
        return {
            "avg_internal": sum(internals) / len(internals),
            "max_internal": max(internals),
            "avg_external": sum(externals) / len(externals),
            "max_external": max(externals),
            "samples": len(self._snapshots),
        }


def _pool_capacity(pool: MultiPool) -> int:
    """Total capacity across all size-class pools."""
    return sum(p.capacity_bytes for p in pool._pools.values())


def bench_multipool_sequential(num_ops: int) -> FragmentationTracker:
    """Measure fragmentation with sequential same-size allocations."""
    tracker = FragmentationTracker(allocator_name="MultiPool-sequential")
    pool = MultiPool(blocks_per_class=num_ops)
    for i in range(num_ops):
        try:
            alloc = pool.alloc(48)  # Rounds to 64B class -> 25% internal frag
            tracker.record(step=i, requested=48, allocated=alloc.size_class,
                           total_capacity=_pool_capacity(pool))
        except MemoryError:
            break
    return tracker


def bench_multipool_random(num_ops: int) -> FragmentationTracker:
    """Measure fragmentation with random-size allocations."""
    tracker = FragmentationTracker(allocator_name="MultiPool-random")
    pool = MultiPool(blocks_per_class=num_ops)
    for i in range(num_ops):
        size = random.randint(1, 512)
        try:
            alloc = pool.alloc(size)
            tracker.record(step=i, requested=size, allocated=alloc.size_class,
                           total_capacity=_pool_capacity(pool))
        except MemoryError:
            break
    return tracker


def bench_multipool_adversarial(num_ops: int) -> FragmentationTracker:
    """Measure fragmentation with adversarial sizes just above class boundaries."""
    tracker = FragmentationTracker(allocator_name="MultiPool-adversarial")
    pool = MultiPool(blocks_per_class=num_ops)
    adversarial_sizes = [17, 33, 65, 129, 257]
    for i in range(num_ops):
        size = adversarial_sizes[i % len(adversarial_sizes)]
        try:
            alloc = pool.alloc(size)
            tracker.record(step=i, requested=size, allocated=alloc.size_class,
                           total_capacity=_pool_capacity(pool))
        except MemoryError:
            break
    return tracker


def bench_slab_churn(num_ops: int, object_size: int = 64) -> FragmentationTracker:
    """Measure fragmentation under alloc/free churn in a slab cache."""
    tracker = FragmentationTracker(allocator_name="SlabCache-churn")
    cache = SlabCache(object_size=object_size, slab_size=4096)
    live: list[tuple[int, int]] = []
    for i in range(num_ops):
        if live and random.random() < 0.4:
            sid, off = live.pop(random.randint(0, len(live) - 1))
            cache.free(sid, off)
        else:
            sid, off = cache.alloc()
            live.append((sid, off))
            tracker.record(step=i, requested=object_size, allocated=object_size,
                           total_capacity=cache._total_memory)
    return tracker


def run_all(num_ops: int = 1000) -> list[FragmentationTracker]:
    """Run all fragmentation benchmarks."""
    return [
        bench_multipool_sequential(num_ops), bench_multipool_random(num_ops),
        bench_multipool_adversarial(num_ops), bench_slab_churn(num_ops),
    ]


def print_results(trackers: list[FragmentationTracker]) -> None:
    """Print fragmentation results as a formatted table."""
    header = f"{'Allocator':<30} {'Avg Int':>10} {'Max Int':>10} {'Avg Ext':>10} {'Samples':>10}"
    print(header)
    print("-" * len(header))
    for t in trackers:
        s = t.summary()
        print(f"{t.allocator_name:<30} {s['avg_internal']:>10.4f} "
              f"{s['max_internal']:>10.4f} {s['avg_external']:>10.4f} "
              f"{s.get('samples', 0):>10}")


def main() -> None:
    """CLI entry point for fragmentation benchmarks."""
    parser = argparse.ArgumentParser(description="Fragmentation benchmarks")
    parser.add_argument("--allocator", choices=["pool", "slab", "all"], default="all")
    parser.add_argument("--duration", type=int, default=1000, help="Number of ops")
    parser.add_argument("--pattern", choices=["sequential", "random", "adversarial", "all"],
                        default="all")
    args = parser.parse_args()
    print(f"Fragmentation Benchmark ({args.duration:,} operations)\n")
    trackers: list[FragmentationTracker] = []
    if args.allocator in ("pool", "all"):
        if args.pattern in ("sequential", "all"):
            trackers.append(bench_multipool_sequential(args.duration))
        if args.pattern in ("random", "all"):
            trackers.append(bench_multipool_random(args.duration))
        if args.pattern in ("adversarial", "all"):
            trackers.append(bench_multipool_adversarial(args.duration))
    if args.allocator in ("slab", "all"):
        trackers.append(bench_slab_churn(args.duration))
    print_results(trackers)


if __name__ == "__main__":
    main()
