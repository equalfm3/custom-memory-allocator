"""Slab reclamation under memory pressure.

Monitors total memory usage of a SlabCache and frees empty slabs
when the total exceeds a configurable threshold.
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass, field

from .slab_cache import SlabCache, SlabState


@dataclass
class ReclamationStats:
    """Statistics from a reclamation pass.

    Attributes:
        slabs_freed: Number of empty slabs reclaimed.
        memory_freed: Bytes freed.
        memory_before: Total memory before reclamation.
        memory_after: Total memory after reclamation.
    """

    slabs_freed: int
    memory_freed: int
    memory_before: int
    memory_after: int


@dataclass
class SlabReclaimer:
    """Monitors and reclaims empty slabs under memory pressure.

    Attributes:
        cache: The SlabCache to monitor.
        memory_threshold: Maximum total memory (bytes) before reclamation triggers.
        keep_empty: Minimum number of empty slabs to keep (avoids thrashing).
    """

    cache: SlabCache
    memory_threshold: int = 65536
    keep_empty: int = 1
    _total_reclaimed: int = field(init=False, default=0)
    _reclamation_count: int = field(init=False, default=0)

    def should_reclaim(self) -> bool:
        """Check if memory pressure exceeds the threshold.

        Returns:
            True if total memory exceeds the threshold.
        """
        return self.cache._total_memory > self.memory_threshold

    def reclaim(self) -> ReclamationStats:
        """Free empty slabs to reduce memory usage.

        Frees empty slabs until memory is below the threshold or
        only keep_empty empty slabs remain.

        Returns:
            Statistics about the reclamation pass.
        """
        memory_before = self.cache._total_memory
        slabs_freed = 0
        memory_freed = 0

        # Collect empty slab IDs
        empty_ids = list(self.cache._empty)

        # Keep at least keep_empty empty slabs
        reclaimable = empty_ids[: max(0, len(empty_ids) - self.keep_empty)]

        for sid in reclaimable:
            if self.cache._total_memory <= self.memory_threshold:
                break
            slab = self.cache._slabs[sid]
            freed_bytes = len(slab.buffer)

            # Remove from tracking
            self.cache._empty.remove(sid)
            del self.cache._slabs[sid]
            self.cache._total_memory -= freed_bytes

            slabs_freed += 1
            memory_freed += freed_bytes

        self._total_reclaimed += memory_freed
        if slabs_freed > 0:
            self._reclamation_count += 1

        return ReclamationStats(
            slabs_freed=slabs_freed,
            memory_freed=memory_freed,
            memory_before=memory_before,
            memory_after=self.cache._total_memory,
        )

    def auto_reclaim(self) -> ReclamationStats | None:
        """Reclaim only if memory pressure exceeds the threshold.

        Returns:
            ReclamationStats if reclamation occurred, None otherwise.
        """
        if self.should_reclaim():
            return self.reclaim()
        return None

    def stats(self) -> dict[str, int]:
        """Return reclamation statistics."""
        return {
            "memory_threshold": self.memory_threshold,
            "current_memory": self.cache._total_memory,
            "total_reclaimed": self._total_reclaimed,
            "reclamation_passes": self._reclamation_count,
            "empty_slabs": len(self.cache._empty),
            "keep_empty": self.keep_empty,
        }


def main() -> None:
    """CLI demo for slab reclamation."""
    parser = argparse.ArgumentParser(description="Slab reclamation demo")
    parser.add_argument("--object-size", type=int, default=64, help="Object size")
    parser.add_argument("--slab-size", type=int, default=4096, help="Slab size")
    parser.add_argument(
        "--threshold", type=int, default=16384, help="Memory threshold"
    )
    args = parser.parse_args()

    cache = SlabCache(object_size=args.object_size, slab_size=args.slab_size)
    reclaimer = SlabReclaimer(
        cache=cache, memory_threshold=args.threshold, keep_empty=1
    )

    print(f"Slab Reclamation Demo")
    print(f"  Object size: {args.object_size}B, Slab size: {args.slab_size}B")
    print(f"  Threshold: {args.threshold}B")

    # Allocate enough to create multiple slabs
    allocs: list[tuple[int, int]] = []
    objs_per_slab = args.slab_size // args.object_size
    total_allocs = objs_per_slab * 6  # Force ~6 slabs

    for i in range(total_allocs):
        sid, off = cache.alloc()
        cache.write(
            sid, off, struct.pack("I", i) + b"\x00" * (args.object_size - 4)
        )
        allocs.append((sid, off))

    print(f"  Allocated {total_allocs} objects across {cache.stats()['slab_count']} slabs")
    print(f"  Total memory: {cache._total_memory}B")

    # Free all objects to make slabs empty
    for sid, off in allocs:
        cache.free(sid, off)

    print(f"  Freed all objects — empty slabs: {len(cache._empty)}")
    print(f"  Pressure: {reclaimer.should_reclaim()}")

    # Reclaim
    result = reclaimer.reclaim()
    print(f"  Reclaimed {result.slabs_freed} slabs, freed {result.memory_freed}B")
    print(f"  Memory: {result.memory_before}B -> {result.memory_after}B")

    for key, val in reclaimer.stats().items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
