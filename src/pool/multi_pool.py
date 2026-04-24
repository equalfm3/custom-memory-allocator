"""Multi-size pool that dispatches to the appropriate size-class pool.

Size classes: 16, 32, 64, 128, 256, 512 bytes.
Requests are rounded up to the nearest size class and dispatched
to the corresponding FixedPool.
"""

from __future__ import annotations

import argparse
import random
import struct
from dataclasses import dataclass, field

from .fixed_pool import FixedPool

DEFAULT_SIZE_CLASSES: list[int] = [16, 32, 64, 128, 256, 512]
DEFAULT_BLOCKS_PER_CLASS: int = 256


@dataclass
class MultiPoolAllocation:
    """Tracks which size class an allocation belongs to.

    Attributes:
        size_class: The size class used for this allocation.
        offset: Byte offset within the size-class pool.
        requested_size: Original requested size.
    """

    size_class: int
    offset: int
    requested_size: int


@dataclass
class MultiPool:
    """Multi-size pool dispatcher.

    Attributes:
        size_classes: Sorted list of available size classes.
        blocks_per_class: Number of blocks per size-class pool.
    """

    size_classes: list[int] = field(default_factory=lambda: list(DEFAULT_SIZE_CLASSES))
    blocks_per_class: int = DEFAULT_BLOCKS_PER_CLASS
    _pools: dict[int, FixedPool] = field(init=False, default_factory=dict)
    _allocations: dict[tuple[int, int], MultiPoolAllocation] = field(
        init=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        """Create a FixedPool for each size class."""
        self.size_classes = sorted(self.size_classes)
        for sc in self.size_classes:
            self._pools[sc] = FixedPool(
                block_size=sc, block_count=self.blocks_per_class
            )

    def _find_size_class(self, size: int) -> int:
        """Find the smallest size class that fits the requested size.

        Args:
            size: Requested allocation size in bytes.

        Returns:
            The appropriate size class.

        Raises:
            ValueError: If the request exceeds the largest size class.
        """
        for sc in self.size_classes:
            if size <= sc:
                return sc
        raise ValueError(
            f"Requested size {size} exceeds largest size class {self.size_classes[-1]}"
        )

    def alloc(self, size: int) -> MultiPoolAllocation:
        """Allocate a block from the appropriate size-class pool.

        Args:
            size: Number of bytes needed.

        Returns:
            Allocation record with size class and offset.

        Raises:
            ValueError: If size exceeds the largest size class.
            MemoryError: If the appropriate pool is exhausted.
        """
        if size <= 0:
            raise ValueError(f"Allocation size must be positive, got {size}")
        sc = self._find_size_class(size)
        offset = self._pools[sc].alloc()
        alloc = MultiPoolAllocation(size_class=sc, offset=offset, requested_size=size)
        self._allocations[(sc, offset)] = alloc
        return alloc

    def free(self, alloc: MultiPoolAllocation) -> None:
        """Return a block to its size-class pool.

        Args:
            alloc: The allocation record returned by alloc().
        """
        key = (alloc.size_class, alloc.offset)
        if key not in self._allocations:
            raise ValueError("Invalid allocation or double free")
        self._pools[alloc.size_class].free(alloc.offset)
        del self._allocations[key]

    def write(self, alloc: MultiPoolAllocation, data: bytes) -> None:
        """Write data into an allocated block.

        Args:
            alloc: Allocation record.
            data: Bytes to write.
        """
        self._pools[alloc.size_class].write(alloc.offset, data)

    def read(self, alloc: MultiPoolAllocation, size: int) -> bytes:
        """Read bytes from an allocated block.

        Args:
            alloc: Allocation record.
            size: Number of bytes to read.

        Returns:
            The requested bytes.
        """
        return self._pools[alloc.size_class].read(alloc.offset, size)

    def reset(self) -> None:
        """Reset all size-class pools."""
        for pool in self._pools.values():
            pool.reset()
        self._allocations.clear()

    @property
    def internal_fragmentation(self) -> float:
        """Fraction of allocated bytes wasted due to size-class rounding."""
        if not self._allocations:
            return 0.0
        total_allocated = sum(a.size_class for a in self._allocations.values())
        total_requested = sum(a.requested_size for a in self._allocations.values())
        return (total_allocated - total_requested) / total_allocated

    def stats(self) -> dict[str, int | float | dict]:
        """Return statistics for all size-class pools."""
        per_class = {}
        for sc in self.size_classes:
            pool = self._pools[sc]
            per_class[sc] = pool.stats()
        return {
            "size_classes": self.size_classes,
            "total_allocations": len(self._allocations),
            "internal_fragmentation": round(self.internal_fragmentation, 4),
            "per_class": per_class,
        }


def main() -> None:
    """CLI demo for the multi-size pool."""
    parser = argparse.ArgumentParser(description="Multi-pool demo")
    parser.add_argument(
        "--allocations", type=int, default=500, help="Number of allocations"
    )
    args = parser.parse_args()

    pool = MultiPool()
    allocs: list[MultiPoolAllocation] = []

    print(f"Multi-Pool Demo (size_classes={DEFAULT_SIZE_CLASSES})")

    for _ in range(args.allocations):
        size = random.randint(1, 512)
        try:
            a = pool.alloc(size)
            pool.write(a, struct.pack("I", size) + b"\x00" * (a.size_class - 4))
            allocs.append(a)
        except MemoryError:
            break

    print(f"  Allocated: {len(allocs)}")
    print(f"  Internal fragmentation: {pool.internal_fragmentation:.2%}")

    for a in allocs[: len(allocs) // 2]:
        pool.free(a)
    print(f"  Freed half — remaining: {len(pool._allocations)}")

    stats = pool.stats()
    for sc in DEFAULT_SIZE_CLASSES:
        s = stats["per_class"][sc]
        print(f"  Class {sc:>3}B: alloc={s['allocated']}, free={s['free']}")

    pool.reset()
    print(f"  After reset — total allocations: {len(pool._allocations)}")


if __name__ == "__main__":
    main()
