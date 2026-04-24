"""Custom Memory Allocator — arena, pool, and slab allocation strategies.

Implements three fundamental memory allocation strategies:
- Arena (bump) allocators for fast sequential allocation
- Pool allocators for fixed-size objects
- Slab allocators for object caching with cache coloring
"""
