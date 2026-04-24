"""Slab cache with partial/full/empty slab lists.

Each slab is a contiguous bytearray region holding k objects.
Allocates from partial slabs first, then empty slabs, then
creates new slabs. Freed objects return to their slab's free list.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field
from enum import Enum, auto

_INDEX_FMT: str = "I"
_INDEX_SIZE: int = struct.calcsize(_INDEX_FMT)
_FREE_END: int = 0xFFFFFFFF


class SlabState(Enum):
    """State of a slab in the cache."""

    EMPTY = auto()
    PARTIAL = auto()
    FULL = auto()


@dataclass
class Slab:
    """A single slab holding k objects of a fixed size.

    Attributes:
        slab_id: Unique identifier for this slab.
        buffer: Backing memory for this slab.
        object_size: Size of each object in bytes.
        object_count: Number of objects that fit in this slab.
        color_offset: Cache coloring offset applied to this slab.
    """

    slab_id: int
    buffer: bytearray
    object_size: int
    object_count: int
    color_offset: int = 0
    _free_head: int = field(init=False, default=0)
    _allocated_count: int = field(init=False, default=0)
    _allocated_set: set[int] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        """Initialize the per-slab free list."""
        self._init_free_list()

    def _obj_offset(self, index: int) -> int:
        """Byte offset of object at the given index."""
        return self.color_offset + index * self.object_size

    def _init_free_list(self) -> None:
        """Thread free list through all object slots."""
        for i in range(self.object_count - 1):
            off = self._obj_offset(i)
            struct.pack_into(_INDEX_FMT, self.buffer, off, i + 1)
        last_off = self._obj_offset(self.object_count - 1)
        struct.pack_into(_INDEX_FMT, self.buffer, last_off, _FREE_END)
        self._free_head = 0
        self._allocated_count = 0
        self._allocated_set.clear()

    @property
    def state(self) -> SlabState:
        """Current state of this slab."""
        if self._allocated_count == 0:
            return SlabState.EMPTY
        if self._allocated_count == self.object_count:
            return SlabState.FULL
        return SlabState.PARTIAL

    def alloc(self) -> tuple[int, int]:
        """Allocate an object from this slab.

        Returns:
            Tuple of (slab_id, byte_offset).

        Raises:
            MemoryError: If the slab is full.
        """
        if self._free_head == _FREE_END:
            raise MemoryError("Slab is full")
        index = self._free_head
        offset = self._obj_offset(index)
        self._free_head = struct.unpack_from(_INDEX_FMT, self.buffer, offset)[0]
        self._allocated_count += 1
        self._allocated_set.add(index)
        return (self.slab_id, offset)

    def free(self, offset: int) -> None:
        """Free an object in this slab.

        Args:
            offset: Byte offset of the object.
        """
        index = (offset - self.color_offset) // self.object_size
        if index not in self._allocated_set:
            raise ValueError(f"Invalid free at offset {offset}")
        struct.pack_into(_INDEX_FMT, self.buffer, offset, self._free_head)
        self._free_head = index
        self._allocated_count -= 1
        self._allocated_set.discard(index)


@dataclass
class SlabCache:
    """Slab cache managing partial, full, and empty slab lists.

    Attributes:
        object_size: Size of each cached object in bytes.
        slab_size: Size of each slab's backing buffer in bytes.
        color_offset_fn: Optional callable returning color offset for a slab.
    """

    object_size: int
    slab_size: int = 4096
    color_offset_fn: field(default=None) = None
    _slabs: dict[int, Slab] = field(init=False, default_factory=dict)
    _partial: list[int] = field(init=False, default_factory=list)
    _full: list[int] = field(init=False, default_factory=list)
    _empty: list[int] = field(init=False, default_factory=list)
    _next_slab_id: int = field(init=False, default=0)
    _total_memory: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.object_size < _INDEX_SIZE:
            raise ValueError(f"object_size must be >= {_INDEX_SIZE}")
        if self.slab_size < self.object_size:
            raise ValueError("slab_size must be >= object_size")

    def _objects_per_slab(self, color_offset: int = 0) -> int:
        """Compute how many objects fit in a slab with the given color offset."""
        usable = self.slab_size - color_offset
        return usable // self.object_size

    def _create_slab(self) -> Slab:
        """Create a new slab and add it to the empty list."""
        color_offset = 0
        if self.color_offset_fn is not None:
            color_offset = self.color_offset_fn(self._next_slab_id)
        obj_count = self._objects_per_slab(color_offset)
        if obj_count <= 0:
            raise MemoryError("Slab too small for even one object with coloring")
        buf = bytearray(self.slab_size)
        slab = Slab(
            slab_id=self._next_slab_id,
            buffer=buf,
            object_size=self.object_size,
            object_count=obj_count,
            color_offset=color_offset,
        )
        self._slabs[slab.slab_id] = slab
        self._next_slab_id += 1
        self._total_memory += self.slab_size
        return slab

    def _move_slab(self, slab: Slab) -> None:
        """Move a slab to the correct list based on its state."""
        sid = slab.slab_id
        for lst in (self._partial, self._full, self._empty):
            if sid in lst:
                lst.remove(sid)
        state = slab.state
        if state == SlabState.PARTIAL:
            self._partial.append(sid)
        elif state == SlabState.FULL:
            self._full.append(sid)
        else:
            self._empty.append(sid)

    def alloc(self) -> tuple[int, int]:
        """Allocate an object from the cache.

        Returns:
            Tuple of (slab_id, byte_offset).
        """
        # Try partial slabs first
        if self._partial:
            slab = self._slabs[self._partial[0]]
            result = slab.alloc()
            self._move_slab(slab)
            return result

        # Try empty slabs
        if self._empty:
            sid = self._empty[0]
            slab = self._slabs[sid]
            result = slab.alloc()
            self._move_slab(slab)
            return result

        # Create a new slab
        slab = self._create_slab()
        result = slab.alloc()
        self._move_slab(slab)
        return result

    def free(self, slab_id: int, offset: int) -> None:
        """Free an object back to its slab.

        Args:
            slab_id: The slab containing the object.
            offset: Byte offset of the object within the slab.
        """
        if slab_id not in self._slabs:
            raise ValueError(f"Unknown slab id: {slab_id}")
        slab = self._slabs[slab_id]
        slab.free(offset)
        self._move_slab(slab)

    def write(self, slab_id: int, offset: int, data: bytes) -> None:
        """Write data into an allocated object."""
        slab = self._slabs[slab_id]
        end = offset + len(data)
        slab.buffer[offset:end] = data

    def read(self, slab_id: int, offset: int, size: int) -> bytes:
        """Read bytes from an allocated object."""
        slab = self._slabs[slab_id]
        return bytes(slab.buffer[offset : offset + size])

    def reset(self) -> None:
        """Free all slabs and reset the cache."""
        self._slabs.clear()
        self._partial.clear()
        self._full.clear()
        self._empty.clear()
        self._next_slab_id = 0
        self._total_memory = 0

    def stats(self) -> dict[str, int | float]:
        """Return cache statistics."""
        total_objects = sum(s.object_count for s in self._slabs.values())
        allocated = sum(s._allocated_count for s in self._slabs.values())
        return {
            "object_size": self.object_size,
            "slab_size": self.slab_size,
            "slab_count": len(self._slabs),
            "partial_slabs": len(self._partial),
            "full_slabs": len(self._full),
            "empty_slabs": len(self._empty),
            "total_objects": total_objects,
            "allocated_objects": allocated,
            "total_memory": self._total_memory,
        }


def main() -> None:
    """CLI demo for the slab cache."""
    parser = argparse.ArgumentParser(description="Slab cache demo")
    parser.add_argument("--object-size", type=int, default=128, help="Object size")
    parser.add_argument("--slab-size", type=int, default=4096, help="Slab size")
    parser.add_argument(
        "--pattern",
        choices=["sequential", "churn"],
        default="churn",
        help="Allocation pattern",
    )
    args = parser.parse_args()

    cache = SlabCache(object_size=args.object_size, slab_size=args.slab_size)
    print(f"Slab Cache Demo (obj={args.object_size}, slab={args.slab_size})")

    allocs: list[tuple[int, int]] = []
    for i in range(100):
        sid, off = cache.alloc()
        cache.write(sid, off, struct.pack("I", i) + b"\x00" * (args.object_size - 4))
        allocs.append((sid, off))

    print(f"  Allocated 100 objects")
    for key, val in cache.stats().items():
        print(f"  {key}: {val}")

    for sid, off in allocs[:50]:
        cache.free(sid, off)
    print(f"  Freed 50 objects")
    for key, val in cache.stats().items():
        print(f"  {key}: {val}")

    cache.reset()
    print(f"  After reset — slabs: {cache.stats()['slab_count']}")


if __name__ == "__main__":
    main()
