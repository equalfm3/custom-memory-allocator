"""Benchmark alloc/free throughput for each allocator type.

Measures operations per second for arena, pool, slab, and multi-pool
allocators under configurable workloads.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any

from ..arena.bump_allocator import BumpAllocator
from ..arena.growing_arena import GrowingArena
from ..pool.fixed_pool import FixedPool
from ..pool.multi_pool import MultiPool
from ..slab.slab_cache import SlabCache


@dataclass
class BenchmarkResult:
    """Result of a throughput benchmark run.

    Attributes:
        allocator_name: Name of the allocator tested.
        operation: Type of operation (alloc, free, alloc+free).
        ops_count: Total number of operations performed.
        elapsed_sec: Wall-clock time in seconds.
        ops_per_sec: Operations per second.
    """

    allocator_name: str
    operation: str
    ops_count: int
    elapsed_sec: float
    ops_per_sec: float


def bench_bump_alloc(num_ops: int, alloc_size: int = 64) -> BenchmarkResult:
    """Benchmark bump allocator allocation throughput.

    Args:
        num_ops: Number of allocations to perform.
        alloc_size: Size of each allocation in bytes.

    Returns:
        BenchmarkResult with timing data.
    """
    capacity = num_ops * (alloc_size + 16)
    arena = BumpAllocator(capacity=capacity, alignment=8)

    start = time.perf_counter()
    for _ in range(num_ops):
        arena.alloc(alloc_size)
    elapsed = time.perf_counter() - start

    return BenchmarkResult(
        allocator_name="BumpAllocator",
        operation="alloc",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    )


def bench_growing_arena(num_ops: int, alloc_size: int = 64) -> BenchmarkResult:
    """Benchmark growing arena allocation throughput.

    Args:
        num_ops: Number of allocations.
        alloc_size: Size of each allocation.

    Returns:
        BenchmarkResult with timing data.
    """
    arena = GrowingArena(initial_size=4096, alignment=8)

    start = time.perf_counter()
    for _ in range(num_ops):
        arena.alloc(alloc_size)
    elapsed = time.perf_counter() - start

    return BenchmarkResult(
        allocator_name="GrowingArena",
        operation="alloc",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    )


def bench_fixed_pool(num_ops: int, block_size: int = 64) -> list[BenchmarkResult]:
    """Benchmark fixed pool alloc and free throughput.

    Args:
        num_ops: Number of alloc/free cycles.
        block_size: Size of each block.

    Returns:
        List of BenchmarkResults for alloc and free.
    """
    pool = FixedPool(block_size=block_size, block_count=num_ops)
    results: list[BenchmarkResult] = []

    # Alloc benchmark
    offsets: list[int] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        offsets.append(pool.alloc())
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="FixedPool",
        operation="alloc",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    # Free benchmark
    start = time.perf_counter()
    for off in offsets:
        pool.free(off)
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="FixedPool",
        operation="free",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    return results


def bench_slab_cache(num_ops: int, object_size: int = 64) -> list[BenchmarkResult]:
    """Benchmark slab cache alloc and free throughput.

    Args:
        num_ops: Number of alloc/free cycles.
        object_size: Size of each object.

    Returns:
        List of BenchmarkResults for alloc and free.
    """
    cache = SlabCache(object_size=object_size, slab_size=4096)
    results: list[BenchmarkResult] = []

    allocs: list[tuple[int, int]] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        allocs.append(cache.alloc())
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="SlabCache",
        operation="alloc",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    start = time.perf_counter()
    for sid, off in allocs:
        cache.free(sid, off)
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="SlabCache",
        operation="free",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    return results


def bench_multi_pool(num_ops: int) -> list[BenchmarkResult]:
    """Benchmark multi-pool alloc and free throughput.

    Args:
        num_ops: Number of alloc/free cycles.

    Returns:
        List of BenchmarkResults.
    """
    pool = MultiPool(blocks_per_class=num_ops)
    results: list[BenchmarkResult] = []

    allocs: list[Any] = []
    start = time.perf_counter()
    for _ in range(num_ops):
        allocs.append(pool.alloc(64))
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="MultiPool",
        operation="alloc",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    start = time.perf_counter()
    for a in allocs:
        pool.free(a)
    elapsed = time.perf_counter() - start
    results.append(BenchmarkResult(
        allocator_name="MultiPool",
        operation="free",
        ops_count=num_ops,
        elapsed_sec=elapsed,
        ops_per_sec=num_ops / elapsed if elapsed > 0 else float("inf"),
    ))

    return results


def run_all(num_ops: int = 10000) -> list[BenchmarkResult]:
    """Run all throughput benchmarks.

    Args:
        num_ops: Number of operations per benchmark.

    Returns:
        List of all benchmark results.
    """
    results: list[BenchmarkResult] = []
    results.append(bench_bump_alloc(num_ops))
    results.append(bench_growing_arena(num_ops))
    results.extend(bench_fixed_pool(num_ops))
    results.extend(bench_slab_cache(num_ops))
    results.extend(bench_multi_pool(num_ops))
    return results


def print_results(results: list[BenchmarkResult]) -> None:
    """Print benchmark results as a formatted table.

    Args:
        results: List of benchmark results to display.
    """
    header = f"{'Allocator':<20} {'Operation':<12} {'Ops':>10} {'Time (s)':>12} {'Ops/sec':>15}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.allocator_name:<20} {r.operation:<12} {r.ops_count:>10,} "
            f"{r.elapsed_sec:>12.6f} {r.ops_per_sec:>15,.0f}"
        )


def main() -> None:
    """CLI entry point for throughput benchmarks."""
    parser = argparse.ArgumentParser(description="Allocator throughput benchmarks")
    parser.add_argument(
        "--ops", type=int, default=10000, help="Operations per benchmark"
    )
    args = parser.parse_args()

    print(f"Throughput Benchmark ({args.ops:,} operations per test)\n")
    results = run_all(args.ops)
    print_results(results)


if __name__ == "__main__":
    main()
