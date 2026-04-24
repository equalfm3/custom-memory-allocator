"""Scratch arena with save/restore points for nested scopes.

Built on top of BumpAllocator, adds the ability to save the current
offset and restore to it later, enabling nested allocation scopes.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field

from .bump_allocator import BumpAllocator


@dataclass
class SavePoint:
    """A saved arena state for later restoration.

    Attributes:
        offset: The bump pointer offset at save time.
        allocation_count: Number of allocations at save time.
        wasted_bytes: Wasted bytes at save time.
    """

    offset: int
    allocation_count: int
    wasted_bytes: int


@dataclass
class ScratchArena:
    """Scratch arena with save/restore points.

    Wraps a BumpAllocator and adds a stack of save points.
    save() records the current state; restore() resets to the
    most recent save point, enabling nested allocation scopes.

    Attributes:
        capacity: Total size of the backing buffer in bytes.
        alignment: Default alignment in bytes.
    """

    capacity: int
    alignment: int = 8
    _allocator: BumpAllocator = field(init=False, repr=False)
    _save_stack: list[SavePoint] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        """Initialize the underlying bump allocator."""
        self._allocator = BumpAllocator(
            capacity=self.capacity, alignment=self.alignment
        )

    def alloc(self, size: int, align: int | None = None) -> int:
        """Allocate size bytes from the scratch arena.

        Args:
            size: Number of bytes to allocate.
            align: Alignment override.

        Returns:
            Offset into the backing buffer.
        """
        return self._allocator.alloc(size, align)

    def write(self, offset: int, data: bytes) -> None:
        """Write data at the given offset.

        Args:
            offset: Start position in the buffer.
            data: Bytes to write.
        """
        self._allocator.write(offset, data)

    def read(self, offset: int, size: int) -> bytes:
        """Read size bytes from the given offset.

        Args:
            offset: Start position in the buffer.
            size: Number of bytes to read.

        Returns:
            The requested bytes.
        """
        return self._allocator.read(offset, size)

    def save(self) -> int:
        """Save the current arena state and return the save point index.

        Returns:
            Index of the save point (for reference).
        """
        sp = SavePoint(
            offset=self._allocator._offset,
            allocation_count=self._allocator._allocation_count,
            wasted_bytes=self._allocator._wasted_bytes,
        )
        self._save_stack.append(sp)
        return len(self._save_stack) - 1

    def restore(self) -> None:
        """Restore the arena to the most recent save point.

        Raises:
            RuntimeError: If no save points exist.
        """
        if not self._save_stack:
            raise RuntimeError("No save points to restore")
        sp = self._save_stack.pop()
        self._allocator._offset = sp.offset
        self._allocator._allocation_count = sp.allocation_count
        self._allocator._wasted_bytes = sp.wasted_bytes

    def restore_to(self, index: int) -> None:
        """Restore the arena to a specific save point, popping all above it.

        Args:
            index: The save point index returned by save().

        Raises:
            ValueError: If the index is invalid.
        """
        if index < 0 or index >= len(self._save_stack):
            raise ValueError(f"Invalid save point index: {index}")
        sp = self._save_stack[index]
        self._save_stack = self._save_stack[:index]
        self._allocator._offset = sp.offset
        self._allocator._allocation_count = sp.allocation_count
        self._allocator._wasted_bytes = sp.wasted_bytes

    def reset(self) -> None:
        """Reset the entire arena and clear all save points."""
        self._allocator.reset()
        self._save_stack.clear()

    @property
    def depth(self) -> int:
        """Number of active save points."""
        return len(self._save_stack)

    @property
    def used(self) -> int:
        """Bytes currently in use."""
        return self._allocator.used

    @property
    def remaining(self) -> int:
        """Bytes still available."""
        return self._allocator.remaining

    def stats(self) -> dict[str, int | float]:
        """Return allocator statistics including save point depth."""
        base = self._allocator.stats()
        base["save_depth"] = self.depth
        return base


def main() -> None:
    """CLI demo for the scratch arena."""
    parser = argparse.ArgumentParser(description="Scratch arena demo")
    parser.add_argument("--size", type=int, default=4096, help="Arena size in bytes")
    args = parser.parse_args()

    arena = ScratchArena(capacity=args.size)

    print(f"Scratch Arena Demo (capacity={args.size})")

    # Outer scope
    off1 = arena.alloc(128)
    arena.write(off1, struct.pack("d", 3.14159))
    print(f"  Outer alloc: offset={off1}, used={arena.used}")

    # Save and enter inner scope
    arena.save()
    off2 = arena.alloc(256)
    arena.write(off2, b"temporary data" + b"\x00" * 242)
    print(f"  Inner alloc: offset={off2}, used={arena.used}, depth={arena.depth}")

    # Nested inner scope
    arena.save()
    off3 = arena.alloc(64)
    print(f"  Nested alloc: offset={off3}, used={arena.used}, depth={arena.depth}")

    # Restore nested
    arena.restore()
    print(f"  After nested restore: used={arena.used}, depth={arena.depth}")

    # Restore outer
    arena.restore()
    print(f"  After outer restore: used={arena.used}, depth={arena.depth}")

    # Verify outer data survived
    val = struct.unpack("d", arena.read(off1, 8))[0]
    print(f"  Outer data intact: {val:.5f}")

    for key, val_s in arena.stats().items():
        print(f"  {key}: {val_s}")


if __name__ == "__main__":
    main()
