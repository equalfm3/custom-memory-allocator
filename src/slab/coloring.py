"""Cache coloring: offset objects within slabs to reduce cache line conflicts.

Computes optimal color count from object size and cache line size,
and provides a coloring function that can be plugged into SlabCache.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from math import gcd


@dataclass
class CacheColoring:
    """Computes and applies cache coloring offsets for slab allocators.

    Cache coloring spreads objects across different cache sets by
    offsetting the start of objects within each slab by a different
    amount. This reduces conflict misses when multiple slabs hold
    objects that would otherwise map to the same cache lines.

    Attributes:
        object_size: Size of each object in bytes.
        cache_line_size: CPU cache line size in bytes (typically 64).
        slab_size: Size of each slab in bytes.
    """

    object_size: int
    cache_line_size: int = 64
    slab_size: int = 4096
    _num_colors: int = field(init=False)
    _color_step: int = field(init=False)

    def __post_init__(self) -> None:
        """Compute the optimal number of colors and step size."""
        if self.object_size <= 0:
            raise ValueError("object_size must be positive")
        if self.cache_line_size <= 0:
            raise ValueError("cache_line_size must be positive")
        if self.slab_size <= 0:
            raise ValueError("slab_size must be positive")

        self._color_step = self.cache_line_size
        # Maximum offset we can afford without losing an object slot
        max_offset = self.slab_size - self.object_size
        if max_offset <= 0:
            self._num_colors = 1
        else:
            # Number of distinct colors = how many cache-line offsets fit
            # while still leaving room for at least one object
            self._num_colors = max(1, (max_offset // self._color_step) + 1)
            # Cap colors to avoid excessive waste
            # Optimal: enough colors to cover the cache associativity
            # Practical limit: don't waste more than one object's worth
            max_useful = max(1, self.object_size // gcd(self.object_size, self.cache_line_size))
            self._num_colors = min(self._num_colors, max_useful)

    @property
    def num_colors(self) -> int:
        """Number of distinct cache colors available."""
        return self._num_colors

    @property
    def color_step(self) -> int:
        """Byte offset between consecutive colors."""
        return self._color_step

    def color_offset(self, slab_index: int) -> int:
        """Compute the color offset for a given slab.

        Args:
            slab_index: Index or ID of the slab.

        Returns:
            Byte offset to apply at the start of the slab.
        """
        color = slab_index % self._num_colors
        return color * self._color_step

    def objects_per_slab(self, slab_index: int) -> int:
        """Compute how many objects fit in a slab with coloring applied.

        Args:
            slab_index: Index or ID of the slab.

        Returns:
            Number of objects that fit.
        """
        offset = self.color_offset(slab_index)
        usable = self.slab_size - offset
        return max(0, usable // self.object_size)

    def effective_utilization(self) -> float:
        """Average utilization across all color values.

        Returns:
            Average fraction of slab space used for objects.
        """
        total_objects = 0
        for i in range(self._num_colors):
            total_objects += self.objects_per_slab(i)
        avg_objects = total_objects / self._num_colors
        avg_used = avg_objects * self.object_size
        return avg_used / self.slab_size if self.slab_size > 0 else 0.0

    def coloring_function(self) -> callable:
        """Return a coloring function suitable for SlabCache.

        Returns:
            A callable(slab_index) -> color_offset.
        """
        return self.color_offset

    def stats(self) -> dict[str, int | float]:
        """Return coloring statistics."""
        return {
            "object_size": self.object_size,
            "cache_line_size": self.cache_line_size,
            "slab_size": self.slab_size,
            "num_colors": self._num_colors,
            "color_step": self._color_step,
            "effective_utilization": round(self.effective_utilization(), 4),
        }


def main() -> None:
    """CLI demo for cache coloring computation."""
    parser = argparse.ArgumentParser(description="Cache coloring demo")
    parser.add_argument("--object-size", type=int, default=128, help="Object size")
    parser.add_argument("--cache-line", type=int, default=64, help="Cache line size")
    parser.add_argument("--slab-size", type=int, default=4096, help="Slab size")
    args = parser.parse_args()

    coloring = CacheColoring(
        object_size=args.object_size,
        cache_line_size=args.cache_line,
        slab_size=args.slab_size,
    )

    print(f"Cache Coloring Demo")
    print(f"  Object size: {args.object_size}B")
    print(f"  Cache line:  {args.cache_line}B")
    print(f"  Slab size:   {args.slab_size}B")
    print(f"  Colors:      {coloring.num_colors}")
    print(f"  Color step:  {coloring.color_step}B")
    print()

    for i in range(coloring.num_colors):
        offset = coloring.color_offset(i)
        objs = coloring.objects_per_slab(i)
        waste = args.slab_size - offset - objs * args.object_size
        print(f"  Slab color {i}: offset={offset:>4}B, objects={objs}, waste={waste}B")

    print()
    for key, val in coloring.stats().items():
        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
