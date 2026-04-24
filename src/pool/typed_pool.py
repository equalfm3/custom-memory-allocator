"""Type-aware pool with constructor/destructor hooks.

Wraps a FixedPool and associates init/cleanup callbacks with each
allocated object, enabling object lifecycle management on top of
raw block allocation.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field
from typing import Any, Callable

from .fixed_pool import FixedPool


@dataclass
class ObjectHandle:
    """Handle to a typed object in the pool.

    Attributes:
        offset: Byte offset in the backing pool.
        type_name: Name of the object type.
        data: User-facing object data (set by constructor).
    """

    offset: int
    type_name: str
    data: Any = None


InitFunc = Callable[[bytearray, int, int], Any]
CleanupFunc = Callable[[bytearray, int, int, Any], None]


def _default_init(buf: bytearray, offset: int, size: int) -> None:
    """Default constructor: zero-fill the block."""
    buf[offset : offset + size] = b"\x00" * size
    return None


def _default_cleanup(buf: bytearray, offset: int, size: int, data: Any) -> None:
    """Default destructor: zero-fill the block."""
    buf[offset : offset + size] = b"\x00" * size


@dataclass
class TypedPool:
    """Type-aware pool with constructor/destructor hooks.

    Attributes:
        type_name: Name of the object type managed by this pool.
        object_size: Size of each object in bytes.
        count: Number of objects in the pool.
        init_fn: Constructor called on allocation.
        cleanup_fn: Destructor called on deallocation.
    """

    type_name: str
    object_size: int
    count: int
    init_fn: InitFunc = field(default=_default_init)
    cleanup_fn: CleanupFunc = field(default=_default_cleanup)
    _pool: FixedPool = field(init=False, repr=False)
    _handles: dict[int, ObjectHandle] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize the underlying fixed pool."""
        self._pool = FixedPool(block_size=self.object_size, block_count=self.count)

    def alloc(self) -> ObjectHandle:
        """Allocate and construct a typed object.

        Returns:
            Handle to the newly constructed object.

        Raises:
            MemoryError: If the pool is exhausted.
        """
        offset = self._pool.alloc()
        data = self.init_fn(self._pool._buffer, offset, self.object_size)
        handle = ObjectHandle(offset=offset, type_name=self.type_name, data=data)
        self._handles[offset] = handle
        return handle

    def free(self, handle: ObjectHandle) -> None:
        """Destruct and free a typed object.

        Args:
            handle: The handle returned by alloc().

        Raises:
            ValueError: If the handle is invalid.
        """
        if handle.offset not in self._handles:
            raise ValueError(f"Invalid handle: offset {handle.offset}")
        self.cleanup_fn(
            self._pool._buffer, handle.offset, self.object_size, handle.data
        )
        self._pool.free(handle.offset)
        del self._handles[handle.offset]

    def write(self, handle: ObjectHandle, data: bytes) -> None:
        """Write raw bytes into an object's block.

        Args:
            handle: Object handle.
            data: Bytes to write.
        """
        self._pool.write(handle.offset, data)

    def read(self, handle: ObjectHandle, size: int) -> bytes:
        """Read raw bytes from an object's block.

        Args:
            handle: Object handle.
            size: Number of bytes to read.

        Returns:
            The requested bytes.
        """
        return self._pool.read(handle.offset, size)

    def reset(self) -> None:
        """Reset the pool, destroying all objects."""
        for handle in list(self._handles.values()):
            self.cleanup_fn(
                self._pool._buffer, handle.offset, self.object_size, handle.data
            )
        self._handles.clear()
        self._pool.reset()

    @property
    def allocated_count(self) -> int:
        """Number of currently allocated objects."""
        return len(self._handles)

    def stats(self) -> dict[str, int | float | str]:
        """Return pool statistics."""
        base = self._pool.stats()
        base["type_name"] = self.type_name
        base["active_objects"] = self.allocated_count
        return base


def main() -> None:
    """CLI demo for the typed pool."""
    parser = argparse.ArgumentParser(description="Typed pool demo")
    parser.add_argument("--count", type=int, default=100, help="Number of objects")
    parser.add_argument("--size", type=int, default=32, help="Object size in bytes")
    args = parser.parse_args()

    init_counter = {"value": 0}

    def particle_init(buf: bytearray, offset: int, size: int) -> dict[str, float]:
        """Initialize a particle with default position and velocity."""
        init_counter["value"] += 1
        struct.pack_into("fff", buf, offset, 0.0, 0.0, 0.0)  # x, y, z
        return {"id": init_counter["value"], "x": 0.0, "y": 0.0, "z": 0.0}

    def particle_cleanup(
        buf: bytearray, offset: int, size: int, data: Any
    ) -> None:
        """Clean up a particle."""
        buf[offset : offset + size] = b"\x00" * size

    pool = TypedPool(
        type_name="Particle",
        object_size=args.size,
        count=args.count,
        init_fn=particle_init,
        cleanup_fn=particle_cleanup,
    )

    print(f"Typed Pool Demo (type=Particle, size={args.size}, count={args.count})")

    handles = []
    for _ in range(min(10, args.count)):
        h = pool.alloc()
        handles.append(h)
        print(f"  Allocated: offset={h.offset}, data={h.data}")

    for h in handles[:5]:
        pool.free(h)
        print(f"  Freed: offset={h.offset}")

    print(f"  Active objects: {pool.allocated_count}")
    for key, val in pool.stats().items():
        print(f"  {key}: {val}")

    pool.reset()
    print(f"  After reset — active: {pool.allocated_count}")


if __name__ == "__main__":
    main()
