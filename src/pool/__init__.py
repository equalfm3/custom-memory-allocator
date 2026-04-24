"""Pool-based memory allocators.

Provides fixed-size block pools, type-aware pools with lifecycle hooks,
and multi-size pools that dispatch to the appropriate size class.
"""

from .fixed_pool import FixedPool
from .multi_pool import MultiPool
from .typed_pool import TypedPool

__all__ = ["FixedPool", "TypedPool", "MultiPool"]
