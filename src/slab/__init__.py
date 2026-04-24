"""Slab-based memory allocators.

Provides slab caching with partial/full/empty slab management,
cache coloring for reduced conflict misses, and memory pressure
reclamation.
"""

from .coloring import CacheColoring
from .reclamation import SlabReclaimer
from .slab_cache import SlabCache

__all__ = ["SlabCache", "CacheColoring", "SlabReclaimer"]
