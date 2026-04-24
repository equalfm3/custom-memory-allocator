"""Growing arena allocator that chains multiple blocks.

When the current block is full, a new block of 2x size is allocated
and linked to the previous one. reset() frees all blocks.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field


@dataclass
class Block:
    """A single contiguous memory block in the arena chain.

    Attributes:
        buffer: The backing bytearray.
        offset: Current write position within this block.
        capacity: Total size of this block.
    """

    buffer: bytearray
    offset: int = 0

    @property
    def capacity(self) -> int:
        """Total size of this block."""
        return len(self.buffer)

    @property
    def remaining(self) -> int:
        """Bytes still available in this block."""
        return self.capacity - self.offset


@dataclass
class GrowingArena:
    """Arena that chains multiple blocks with exponential growth.

    Attributes:
        initial_size: Size of the first block in bytes.
        alignment: Default alignment in bytes (must be power of two).
        growth_factor: Multiplier for each new block size.
    """

    initial_size: int = 4096
    alignment: int = 8
    growth_factor: int = 2
    _blocks: list[Block] = field(init=False, default_factory=list)
    _current_index: int = field(init=False, default=0)
    _total_allocated: int = field(init=False, default=0)
    _allocation_count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Allocate the first block."""
        if self.initial_size <= 0:
            raise ValueError("initial_size must be positive")
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError("alignment must be a positive power of two")
        self._add_block(self.initial_size)

    def _add_block(self, size: int) -> None:
        """Allocate a new block and append it to the chain.

        Args:
            size: Size of the new block in bytes.
        """
        block = Block(buffer=bytearray(size))
        self._blocks.append(block)
        self._current_index = len(self._blocks) - 1
        self._total_allocated += size

    @staticmethod
    def _align_up(offset: int, align: int) -> int:
        """Round offset up to the next alignment boundary."""
        return (offset + align - 1) & ~(align - 1)

    def alloc(self, size: int, align: int | None = None) -> tuple[int, int]:
        """Allocate size bytes, growing the arena if needed.

        Args:
            size: Number of bytes to allocate.
            align: Alignment override.

        Returns:
            Tuple of (block_index, offset) identifying the allocation.

        Raises:
            ValueError: If size is not positive.
        """
        if size <= 0:
            raise ValueError(f"Allocation size must be positive, got {size}")
        if align is None:
            align = self.alignment

        current = self._blocks[self._current_index]
        aligned_offset = self._align_up(current.offset, align)

        if aligned_offset + size <= current.capacity:
            current.offset = aligned_offset + size
            self._allocation_count += 1
            return (self._current_index, aligned_offset)

        new_size = max(
            current.capacity * self.growth_factor,
            size + align,
        )
        self._add_block(new_size)
        new_block = self._blocks[self._current_index]
        new_aligned = self._align_up(new_block.offset, align)
        new_block.offset = new_aligned + size
        self._allocation_count += 1
        return (self._current_index, new_aligned)

    def write(self, block_index: int, offset: int, data: bytes) -> None:
        """Write data into a specific block at the given offset.

        Args:
            block_index: Index of the block in the chain.
            offset: Byte offset within the block.
            data: Bytes to write.
        """
        block = self._blocks[block_index]
        end = offset + len(data)
        if end > block.capacity or offset < 0:
            raise IndexError("Write exceeds block bounds")
        block.buffer[offset:end] = data

    def read(self, block_index: int, offset: int, size: int) -> bytes:
        """Read bytes from a specific block.

        Args:
            block_index: Index of the block in the chain.
            offset: Byte offset within the block.
            size: Number of bytes to read.

        Returns:
            The requested bytes.
        """
        block = self._blocks[block_index]
        end = offset + size
        if end > block.capacity or offset < 0:
            raise IndexError("Read exceeds block bounds")
        return bytes(block.buffer[offset:end])

    def reset(self) -> None:
        """Free all blocks and re-allocate the initial block."""
        self._blocks.clear()
        self._current_index = 0
        self._total_allocated = 0
        self._allocation_count = 0
        self._add_block(self.initial_size)

    @property
    def block_count(self) -> int:
        """Number of blocks in the chain."""
        return len(self._blocks)

    @property
    def total_capacity(self) -> int:
        """Total bytes allocated across all blocks."""
        return self._total_allocated

    @property
    def total_used(self) -> int:
        """Total bytes used across all blocks."""
        return sum(b.offset for b in self._blocks)

    def stats(self) -> dict[str, int | float]:
        """Return allocator statistics."""
        return {
            "blocks": self.block_count,
            "total_capacity": self.total_capacity,
            "total_used": self.total_used,
            "allocations": self._allocation_count,
            "utilization": round(self.total_used / self.total_capacity, 4)
            if self.total_capacity > 0
            else 0.0,
        }


def main() -> None:
    """CLI demo for the growing arena."""
    parser = argparse.ArgumentParser(description="Growing arena demo")
    parser.add_argument(
        "--initial-size", type=int, default=4096, help="Initial block size"
    )
    parser.add_argument(
        "--allocations", type=int, default=10000, help="Number of allocations"
    )
    parser.add_argument("--alloc-size", type=int, default=64, help="Bytes per alloc")
    args = parser.parse_args()

    arena = GrowingArena(initial_size=args.initial_size)

    for i in range(args.allocations):
        block_idx, offset = arena.alloc(args.alloc_size)
        arena.write(block_idx, offset, struct.pack("I", i))

    print(f"Growing Arena Demo (initial={args.initial_size})")
    print(f"  Allocations: {args.allocations} x {args.alloc_size} bytes")
    for key, val in arena.stats().items():
        print(f"  {key}: {val}")

    arena.reset()
    print(f"  After reset — blocks: {arena.block_count}, used: {arena.total_used}")


if __name__ == "__main__":
    main()
