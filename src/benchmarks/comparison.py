"""Side-by-side comparison of all allocators vs Python's default allocator.

Prints a table with throughput, fragmentation, and memory overhead
for each allocator type.
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass

from ..arena.bump_allocator import BumpAllocator
from ..arena.growing_arena import GrowingArena
from ..pool.fixed_pool import FixedPool
from ..pool.multi_pool import MultiPool
from ..slab.slab_cache import SlabCache


@dataclass
class ComparisonResult:
    """Result of a comparative benchmark.

    Attributes:
        allocator_name: Name of the allocator.
        alloc_ops_sec: Allocation throughput (ops/sec).
        free_ops_sec: Free throughput (ops/sec), 0 if not applicable.
        internal_frag: Internal fragmentation ratio.
        memory_overhead: Ratio of total memory to useful memory.
    """

    allocator_name: str
    alloc_ops_sec: float
    free_ops_sec: float
    internal_frag: float
    memory_overhead: float


def _bench_python_default(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark Python's default allocator (list of bytearrays).

    Args:
        num_ops: Number of allocations.
        alloc_size: Size of each allocation.

    Returns:
        ComparisonResult for Python's default allocator.
    """
    # Alloc
    blocks: list[bytearray] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        blocks.append(bytearray(alloc_size))
    alloc_time = time.perf_counter() - start

    # Free
    start = time.perf_counter()
    while blocks:
        blocks.pop()
    free_time = time.perf_counter() - start

    return ComparisonResult(
        allocator_name="Python default",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=num_ops / free_time if free_time > 0 else float("inf"),
        internal_frag=0.0,
        memory_overhead=1.0,
    )


def _bench_bump(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark bump allocator."""
    capacity = num_ops * (alloc_size + 16)
    arena = BumpAllocator(capacity=capacity, alignment=8)

    start = time.perf_counter()
    for _ in range(num_ops):
        arena.alloc(alloc_size)
    alloc_time = time.perf_counter() - start

    stats = arena.stats()
    internal_frag = 1.0 - stats["utilization"]

    return ComparisonResult(
        allocator_name="BumpAllocator",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=0.0,
        internal_frag=internal_frag,
        memory_overhead=capacity / (num_ops * alloc_size),
    )


def _bench_growing(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark growing arena."""
    arena = GrowingArena(initial_size=4096, alignment=8)

    start = time.perf_counter()
    for _ in range(num_ops):
        arena.alloc(alloc_size)
    alloc_time = time.perf_counter() - start

    stats = arena.stats()
    overhead = stats["total_capacity"] / max(1, stats["total_used"])

    return ComparisonResult(
        allocator_name="GrowingArena",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=0.0,
        internal_frag=1.0 - stats["utilization"],
        memory_overhead=overhead,
    )


def _bench_fixed_pool(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark fixed pool."""
    block_size = max(alloc_size, 4)
    pool = FixedPool(block_size=block_size, block_count=num_ops)

    offsets: list[int] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        offsets.append(pool.alloc())
    alloc_time = time.perf_counter() - start

    start = time.perf_counter()
    for off in offsets:
        pool.free(off)
    free_time = time.perf_counter() - start

    return ComparisonResult(
        allocator_name="FixedPool",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=num_ops / free_time if free_time > 0 else float("inf"),
        internal_frag=0.0,
        memory_overhead=1.0,
    )


def _bench_multi_pool(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark multi-pool with mixed sizes."""
    pool = MultiPool(blocks_per_class=num_ops)

    allocs = []
    start = time.perf_counter()
    for _ in range(num_ops):
        allocs.append(pool.alloc(alloc_size))
    alloc_time = time.perf_counter() - start

    internal_frag = pool.internal_fragmentation

    start = time.perf_counter()
    for a in allocs:
        pool.free(a)
    free_time = time.perf_counter() - start

    return ComparisonResult(
        allocator_name="MultiPool",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=num_ops / free_time if free_time > 0 else float("inf"),
        internal_frag=internal_frag,
        memory_overhead=1.0 + internal_frag,
    )


def _bench_slab(num_ops: int, alloc_size: int) -> ComparisonResult:
    """Benchmark slab cache."""
    cache = SlabCache(object_size=max(alloc_size, 4), slab_size=4096)

    allocs: list[tuple[int, int]] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        allocs.append(cache.alloc())
    alloc_time = time.perf_counter() - start

    start = time.perf_counter()
    for sid, off in allocs:
        cache.free(sid, off)
    free_time = time.perf_counter() - start

    stats = cache.stats()
    overhead = stats["total_memory"] / max(1, num_ops * alloc_size)

    return ComparisonResult(
        allocator_name="SlabCache",
        alloc_ops_sec=num_ops / alloc_time if alloc_time > 0 else float("inf"),
        free_ops_sec=num_ops / free_time if free_time > 0 else float("inf"),
        internal_frag=0.0,
        memory_overhead=overhead,
    )


def run_comparison(
    num_ops: int = 10000, alloc_size: int = 64
) -> list[ComparisonResult]:
    """Run all comparative benchmarks.

    Args:
        num_ops: Number of operations per benchmark.
        alloc_size: Size of each allocation.

    Returns:
        List of comparison results.
    """
    return [
        _bench_python_default(num_ops, alloc_size),
        _bench_bump(num_ops, alloc_size),
        _bench_growing(num_ops, alloc_size),
        _bench_fixed_pool(num_ops, alloc_size),
        _bench_multi_pool(num_ops, alloc_size),
        _bench_slab(num_ops, alloc_size),
    ]


def print_comparison(results: list[ComparisonResult]) -> None:
    """Print comparison results as a formatted table.

    Args:
        results: List of comparison results.
    """
    header = (
        f"{'Allocator':<20} {'Alloc ops/s':>15} {'Free ops/s':>15} "
        f"{'Int Frag':>10} {'Overhead':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        free_str = f"{r.free_ops_sec:>15,.0f}" if r.free_ops_sec > 0 else f"{'N/A':>15}"
        print(
            f"{r.allocator_name:<20} {r.alloc_ops_sec:>15,.0f} {free_str} "
            f"{r.internal_frag:>10.4f} {r.memory_overhead:>10.2f}x"
        )


def main() -> None:
    """CLI entry point for allocator comparison."""
    parser = argparse.ArgumentParser(description="Allocator comparison benchmark")
    parser.add_argument(
        "--allocations", type=int, default=10000, help="Operations per test"
    )
    parser.add_argument(
        "--alloc-size", type=int, default=64, help="Allocation size in bytes"
    )
    parser.add_argument(
        "--pattern",
        choices=["fixed", "mixed"],
        default="fixed",
        help="Allocation pattern",
    )
    args = parser.parse_args()

    print(
        f"Allocator Comparison ({args.allocations:,} ops, "
        f"{args.alloc_size}B allocs)\n"
    )
    results = run_comparison(args.allocations, args.alloc_size)
    print_comparison(results)


if __name__ == "__main__":
    main()
