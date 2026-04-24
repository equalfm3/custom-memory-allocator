"""Linear bump allocator with alignment support.

Pre-allocates a contiguous bytearray and maintains a single offset pointer.
Allocation advances the pointer; deallocation is not supported individually.
The entire arena is freed at once via reset().
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field


@dataclass
class AllocationRecord:
    """Metadata for a single allocation."""

    offset: int
    size: int
    aligned_offset: int


@dataclass
class BumpAllocator:
    """Linear bump allocator backed by a bytearray.

    Attributes:
        capacity: Total size of the backing buffer in bytes.
        alignment: Default alignment in bytes (must be power of two).
    """

    capacity: int
    alignment: int = 8
    _buffer: bytearray = field(init=False, repr=False)
    _offset: int = field(init=False, default=0)
    _allocation_count: int = field(init=False, default=0)
    _wasted_bytes: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Validate parameters and allocate backing buffer."""
        if self.capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {self.capacity}")
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError(
                f"Alignment must be a positive power of two, got {self.alignment}"
            )
        self._buffer = bytearray(self.capacity)

    def _align_up(self, offset: int, align: int) -> int:
        """Round offset up to the next multiple of align.

        Args:
            offset: Current byte offset.
            align: Alignment boundary (power of two).

        Returns:
            The smallest value >= offset that is a multiple of align.
        """
        return (offset + align - 1) & ~(align - 1)

    def alloc(self, size: int, align: int | None = None) -> int:
        """Allocate size bytes with the given alignment.

        Args:
            size: Number of bytes to allocate.
            align: Alignment override (defaults to self.alignment).

        Returns:
            Offset into the backing buffer where the allocation starts.

        Raises:
            MemoryError: If the arena does not have enough space.
            ValueError: If size is not positive.
        """
        if size <= 0:
            raise ValueError(f"Allocation size must be positive, got {size}")
        if align is None:
            align = self.alignment
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"Alignment must be a positive power of two, got {align}")

        aligned_offset = self._align_up(self._offset, align)
        new_offset = aligned_offset + size

        if new_offset > self.capacity:
            raise MemoryError(
                f"Arena exhausted: need {new_offset} bytes, capacity {self.capacity}"
            )

        padding = aligned_offset - self._offset
        self._wasted_bytes += padding
        self._offset = new_offset
        self._allocation_count += 1
        return aligned_offset

    def write(self, offset: int, data: bytes) -> None:
        """Write data into the buffer at the given offset.

        Args:
            offset: Start position in the buffer.
            data: Bytes to write.

        Raises:
            IndexError: If write would exceed buffer bounds.
        """
        end = offset + len(data)
        if end > self.capacity or offset < 0:
            raise IndexError(f"Write at [{offset}:{end}) exceeds buffer bounds")
        self._buffer[offset:end] = data

    def read(self, offset: int, size: int) -> bytes:
        """Read size bytes from the buffer at the given offset.

        Args:
            offset: Start position in the buffer.
            size: Number of bytes to read.

        Returns:
            The requested bytes.

        Raises:
            IndexError: If read would exceed buffer bounds.
        """
        end = offset + size
        if end > self.capacity or offset < 0:
            raise IndexError(f"Read at [{offset}:{end}) exceeds buffer bounds")
        return bytes(self._buffer[offset:end])

    def reset(self) -> None:
        """Reset the arena, freeing all allocations at once."""
        self._offset = 0
        self._allocation_count = 0
        self._wasted_bytes = 0

    @property
    def used(self) -> int:
        """Number of bytes currently allocated (including padding)."""
        return self._offset

    @property
    def remaining(self) -> int:
        """Number of bytes still available."""
        return self.capacity - self._offset

    @property
    def utilization(self) -> float:
        """Fraction of used space that is actual payload (not padding)."""
        if self._offset == 0:
            return 1.0
        return (self._offset - self._wasted_bytes) / self._offset

    def stats(self) -> dict[str, int | float]:
        """Return allocator statistics.

        Returns:
            Dictionary with capacity, used, remaining, allocations,
            wasted bytes, and utilization ratio.
        """
        return {
            "capacity": self.capacity,
            "used": self.used,
            "remaining": self.remaining,
            "allocations": self._allocation_count,
            "wasted_bytes": self._wasted_bytes,
            "utilization": round(self.utilization, 4),
        }


def main() -> None:
    """CLI demo for the bump allocator."""
    parser = argparse.ArgumentParser(description="Bump allocator demo")
    parser.add_argument("--size", type=int, default=1048576, help="Arena size in bytes")
    parser.add_argument(
        "--allocations", type=int, default=10000, help="Number of allocations"
    )
    parser.add_argument("--align", type=int, default=8, help="Alignment in bytes")
    args = parser.parse_args()

    arena = BumpAllocator(capacity=args.size, alignment=args.align)
    alloc_size = 64

    successful = 0
    for _ in range(args.allocations):
        try:
            offset = arena.alloc(alloc_size)
            arena.write(offset, struct.pack("Q", successful))
            successful += 1
        except MemoryError:
            break

    print(f"Bump Allocator Demo (capacity={args.size}, align={args.align})")
    print(f"  Attempted: {args.allocations}, Successful: {successful}")
    for key, val in arena.stats().items():
        print(f"  {key}: {val}")

    arena.reset()
    print(f"  After reset — used: {arena.used}, remaining: {arena.remaining}")


if __name__ == "__main__":
    main()
