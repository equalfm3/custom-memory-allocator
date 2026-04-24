"""Fixed-size block pool with embedded free list.

Divides a contiguous memory region into N blocks of size S.
The free list is threaded through the blocks themselves (each free
block stores the index of the next free block in its first 4 bytes).
Allocation and deallocation are both O(1).
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field

_FREE_LIST_END: int = 0xFFFFFFFF
_INDEX_FMT: str = "I"  # unsigned 32-bit int
_INDEX_SIZE: int = struct.calcsize(_INDEX_FMT)


@dataclass
class FixedPool:
    """Fixed-size block pool backed by a bytearray.

    Attributes:
        block_size: Size of each block in bytes (minimum 4 for free-list pointer).
        block_count: Number of blocks in the pool.
    """

    block_size: int
    block_count: int
    _buffer: bytearray = field(init=False, repr=False)
    _free_head: int = field(init=False)
    _allocated_count: int = field(init=False, default=0)
    _allocated_set: set[int] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        """Validate parameters and initialize the free list."""
        if self.block_size < _INDEX_SIZE:
            raise ValueError(
                f"block_size must be >= {_INDEX_SIZE} for free-list pointer"
            )
        if self.block_count <= 0:
            raise ValueError("block_count must be positive")

        total = self.block_size * self.block_count
        self._buffer = bytearray(total)
        self._init_free_list()

    def _init_free_list(self) -> None:
        """Thread the free list through all blocks."""
        for i in range(self.block_count - 1):
            offset = i * self.block_size
            struct.pack_into(_INDEX_FMT, self._buffer, offset, i + 1)
        last_offset = (self.block_count - 1) * self.block_size
        struct.pack_into(_INDEX_FMT, self._buffer, last_offset, _FREE_LIST_END)
        self._free_head = 0
        self._allocated_count = 0
        self._allocated_set.clear()

    def _block_offset(self, index: int) -> int:
        """Return the byte offset of block at the given index."""
        return index * self.block_size

    def alloc(self) -> int:
        """Allocate a block from the pool.

        Returns:
            The byte offset of the allocated block.

        Raises:
            MemoryError: If the pool is exhausted.
        """
        if self._free_head == _FREE_LIST_END:
            raise MemoryError("Pool exhausted: no free blocks")

        index = self._free_head
        offset = self._block_offset(index)
        next_free = struct.unpack_from(_INDEX_FMT, self._buffer, offset)[0]
        self._free_head = next_free
        self._allocated_count += 1
        self._allocated_set.add(index)
        return offset

    def free(self, offset: int) -> None:
        """Return a block to the pool.

        Args:
            offset: The byte offset of the block (as returned by alloc).

        Raises:
            ValueError: If the offset is invalid or the block is not allocated.
        """
        if offset < 0 or offset % self.block_size != 0:
            raise ValueError(f"Invalid block offset: {offset}")
        index = offset // self.block_size
        if index >= self.block_count:
            raise ValueError(f"Offset {offset} is outside pool bounds")
        if index not in self._allocated_set:
            raise ValueError(f"Double free detected at offset {offset}")

        struct.pack_into(_INDEX_FMT, self._buffer, offset, self._free_head)
        self._free_head = index
        self._allocated_count -= 1
        self._allocated_set.discard(index)

    def write(self, offset: int, data: bytes) -> None:
        """Write data into an allocated block.

        Args:
            offset: Block offset.
            data: Bytes to write (must fit within block_size).
        """
        if len(data) > self.block_size:
            raise ValueError("Data exceeds block size")
        self._buffer[offset : offset + len(data)] = data

    def read(self, offset: int, size: int) -> bytes:
        """Read bytes from an allocated block.

        Args:
            offset: Block offset.
            size: Number of bytes to read.

        Returns:
            The requested bytes.
        """
        if size > self.block_size:
            raise ValueError("Read size exceeds block size")
        return bytes(self._buffer[offset : offset + size])

    def reset(self) -> None:
        """Reset the pool, returning all blocks to the free list."""
        self._init_free_list()

    @property
    def free_count(self) -> int:
        """Number of free blocks."""
        return self.block_count - self._allocated_count

    @property
    def capacity_bytes(self) -> int:
        """Total pool size in bytes."""
        return self.block_size * self.block_count

    def stats(self) -> dict[str, int | float]:
        """Return pool statistics."""
        return {
            "block_size": self.block_size,
            "block_count": self.block_count,
            "allocated": self._allocated_count,
            "free": self.free_count,
            "capacity_bytes": self.capacity_bytes,
            "utilization": round(self._allocated_count / self.block_count, 4)
            if self.block_count > 0
            else 0.0,
        }


def main() -> None:
    """CLI demo for the fixed pool allocator."""
    parser = argparse.ArgumentParser(description="Fixed pool allocator demo")
    parser.add_argument("--block-size", type=int, default=64, help="Block size")
    parser.add_argument("--pool-size", type=int, default=4096, help="Total pool bytes")
    parser.add_argument(
        "--pattern",
        choices=["sequential", "random", "churn"],
        default="sequential",
        help="Allocation pattern",
    )
    args = parser.parse_args()

    block_count = args.pool_size // args.block_size
    pool = FixedPool(block_size=args.block_size, block_count=block_count)

    print(f"Fixed Pool Demo (block_size={args.block_size}, blocks={block_count})")

    offsets: list[int] = []
    for i in range(block_count):
        off = pool.alloc()
        pool.write(off, struct.pack("I", i) + b"\x00" * (args.block_size - 4))
        offsets.append(off)

    print(f"  Allocated all {block_count} blocks")
    print(f"  Stats: {pool.stats()}")

    for off in offsets[:block_count // 2]:
        pool.free(off)
    print(f"  Freed half — free: {pool.free_count}")

    for _ in range(block_count // 2):
        pool.alloc()
    print(f"  Re-allocated — free: {pool.free_count}")

    pool.reset()
    print(f"  After reset — free: {pool.free_count}")


if __name__ == "__main__":
    main()
