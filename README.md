# Custom Memory Allocator

A from-scratch implementation of three fundamental memory allocation strategies: arena (bump) allocators for fast sequential allocation, pool allocators for fixed-size objects, and slab allocators for object caching. Implemented in Python with ctypes for low-level memory manipulation, simulating the behavior of C/Rust allocators while remaining accessible and benchmarkable. Demonstrates why general-purpose malloc is often the wrong choice — and how specialized allocators achieve 10-100x better performance for specific workloads.

## Theory & Background

### Why Custom Allocators?

The system allocator (malloc/free) is a general-purpose tool designed to handle any allocation pattern reasonably well. But "reasonably well" isn't good enough when you're allocating millions of small objects per second (game engines), need deterministic allocation time (real-time systems), or can't afford fragmentation (embedded systems with limited RAM).

Custom allocators exploit knowledge about the allocation pattern to eliminate overhead. If you know all allocations are the same size, you don't need size headers. If you know everything allocated in a phase can be freed at once, you don't need individual deallocation. If you know objects are reused frequently, you can cache their initialized state. Each allocator trades generality for performance in a specific dimension.

### Arena (Bump) Allocator

The simplest and fastest allocator. An arena pre-allocates a large contiguous block of memory and maintains a single pointer (the "bump pointer") to the next free byte. Allocation just advances the pointer — no metadata, no free lists, no fragmentation.

**Allocation** is a single pointer increment:

```math
\text{alloc}(n) : \quad \text{ptr} \leftarrow \text{offset}, \quad \text{offset} \leftarrow \text{offset} + \text{align}(n, A)
```

where $A$ is the alignment requirement (typically 8 or 16 bytes) and $\text{align}(n, A) = \lceil n / A \rceil \cdot A$ rounds up to the next alignment boundary.

**Deallocation** is not supported individually — the entire arena is freed at once by resetting the bump pointer to the start:

```math
\text{reset}() : \quad \text{offset} \leftarrow 0
```

This makes arenas perfect for phase-based allocation: allocate everything needed for a frame/request/query, then reset the arena when the phase ends.

**Performance**: Allocation is $O(1)$ with a single comparison and pointer increment. No fragmentation within the arena. The tradeoff is that individual objects cannot be freed — it's all or nothing.

**Memory utilization**: With alignment padding, the worst-case overhead per allocation is $A - 1$ bytes. For $k$ allocations of average size $\bar{s}$:

```math
\text{utilization} = \frac{k \bar{s}}{k (\bar{s} + A - 1)} \geq \frac{\bar{s}}{\bar{s} + A - 1}
```

For allocations averaging 64 bytes with 16-byte alignment, utilization is at least 81%.

### Pool Allocator

A pool allocator manages a collection of fixed-size blocks. All blocks are the same size, so allocation and deallocation are $O(1)$ — just pop from or push to a free list. No fragmentation, no size headers, no coalescing.

The pool is initialized by dividing a memory region into $N$ blocks of size $S$ and threading a free list through them:

```math
\text{block}_i = \text{base} + i \cdot S, \quad i = 0, \ldots, N-1
```

Each free block stores a pointer to the next free block in its first bytes (since the block is unused, this costs no extra memory):

```math
\text{free\_list}: \text{block}_0 \to \text{block}_1 \to \cdots \to \text{block}_{N-1} \to \text{null}
```

**Allocation** pops the head of the free list:

```math
\text{alloc}() : \quad \text{ptr} \leftarrow \text{head}, \quad \text{head} \leftarrow \text{head} \to \text{next}
```

**Deallocation** pushes the block back onto the free list:

```math
\text{free}(\text{ptr}) : \quad \text{ptr} \to \text{next} \leftarrow \text{head}, \quad \text{head} \leftarrow \text{ptr}
```

Both operations are $O(1)$ with excellent cache behavior since the free list is embedded in the blocks themselves.

### Slab Allocator

The slab allocator (Bonwick, 1994) extends the pool concept with object caching. Instead of returning raw memory, slabs return pre-initialized objects. When an object is "freed," it's returned to the cache in its initialized state, avoiding the cost of re-initialization on the next allocation.

A slab allocator manages three types of slabs:
- **Full slabs**: All objects in use (no free objects)
- **Partial slabs**: Some objects in use, some free (allocation source)
- **Empty slabs**: No objects in use (can be returned to the system)

Each slab is a contiguous memory region containing $k$ objects of size $S$:

```math
k = \left\lfloor \frac{\text{slab\_size} - \text{metadata\_size}}{S} \right\rfloor
```

The allocator maintains a free list per slab and a list of slabs per state. Allocation first checks partial slabs, then empty slabs, and only requests new memory from the system as a last resort.

**Cache coloring** offsets objects within different slabs to reduce cache line conflicts:

```math
\text{color\_offset}_i = (i \bmod C) \cdot L
```

where $C$ is the number of colors and $L$ is the cache line size (typically 64 bytes). This spreads objects across cache sets, reducing conflict misses by 10-30% for cache-sensitive workloads.

### Fragmentation: The Hidden Cost

General-purpose allocators suffer from two types of fragmentation:

**External fragmentation**: Free memory exists but is split into non-contiguous chunks too small to satisfy a request. After many alloc/free cycles, the heap becomes a Swiss cheese of small holes.

```math
\text{external\_frag} = 1 - \frac{\text{largest\_free\_block}}{\text{total\_free\_memory}}
```

**Internal fragmentation**: Allocated blocks are larger than requested due to alignment, size headers, or minimum block sizes.

```math
\text{internal\_frag} = \frac{\text{allocated\_bytes} - \text{requested\_bytes}}{\text{allocated\_bytes}}
```

Arena allocators have zero external fragmentation (contiguous allocation). Pool allocators have zero external fragmentation (fixed-size blocks). Both trade internal fragmentation (alignment padding or fixed block sizes) for the elimination of external fragmentation.

### Allocator Architecture

```mermaid
flowchart TD
    App["Application Code"]
    Dispatch["Allocator Dispatcher"]
    Arena["Arena Allocator"]
    Pool["Pool Allocator"]
    Slab["Slab Allocator"]
    SysMalloc["System malloc / mmap"]

    App -->|"alloc(size)"| Dispatch
    Dispatch -->|"Phase-based, bulk free"| Arena
    Dispatch -->|"Fixed-size objects"| Pool
    Dispatch -->|"Frequent alloc/free of typed objects"| Slab

    Arena -->|"Large backing allocation"| SysMalloc
    Pool -->|"Block region allocation"| SysMalloc
    Slab -->|"Slab page allocation"| SysMalloc

    subgraph Arena["Arena Allocator"]
        AB["Bump Pointer"]
        AM["Contiguous Memory Block"]
        AB --> AM
    end

    subgraph Pool["Pool Allocator"]
        PF["Free List Head"]
        PB["Fixed-Size Blocks"]
        PF --> PB
    end

    subgraph Slab["Slab Allocator"]
        SP["Partial Slabs"]
        SF["Full Slabs"]
        SE["Empty Slabs"]
    end

    style Arena fill:#2ecc71,color:#fff
    style Pool fill:#3498db,color:#fff
    style Slab fill:#e74c3c,color:#fff
```

### Pool Allocator Alloc/Free Sequence

```mermaid
sequenceDiagram
    participant C as Client
    participant P as Pool Allocator
    participant FL as Free List
    participant M as Memory Region

    Note over P,M: Initialization: divide region into N blocks
    P->>M: Partition into fixed-size blocks
    P->>FL: Thread free list through blocks

    C->>P: alloc()
    P->>FL: Pop head
    FL->>P: Block pointer
    P->>C: Return block pointer

    C->>P: alloc()
    P->>FL: Pop head
    FL->>P: Block pointer
    P->>C: Return block pointer

    C->>P: free(ptr1)
    P->>FL: Push ptr1 as new head
    Note over FL: ptr1 → old_head → ...

    C->>P: alloc()
    P->>FL: Pop head (returns ptr1)
    FL->>P: ptr1 (reused!)
    P->>C: Return ptr1
```

### Slab Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Empty: Slab allocated from system
    Empty --> Partial: First object allocated
    Partial --> Partial: Alloc or free (some objects in use)
    Partial --> Full: Last free object allocated
    Full --> Partial: Object freed
    Partial --> Empty: Last object freed
    Empty --> [*]: Slab returned to system (memory pressure)

    note right of Full: No allocations possible
    note right of Empty: Candidate for reclamation
    note right of Partial: Primary allocation source
```

### Allocation Performance Comparison

```mermaid
gantt
    title Allocation Latency by Strategy (nanoseconds, log scale)
    dateFormat X
    axisFormat %s

    section Arena (Bump)
        alloc (pointer increment)     :0, 2
        free (not supported)          :0, 0
        reset (single write)          :0, 1

    section Pool (Free List)
        alloc (pop free list)         :0, 3
        free (push free list)         :0, 3

    section Slab (Object Cache)
        alloc (pop + cache check)     :0, 5
        free (push + cache return)    :0, 5

    section System malloc
        alloc (search + split + metadata) :0, 30
        free (coalesce + metadata)        :0, 20
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Arena** | Linear bump allocator | Stack allocator (LIFO free) | Bump allocator is simpler and faster; stack allocator allows partial deallocation in LIFO order |
| **Pool** | Embedded free list | Bitmap-based free tracking | Free list is $O(1)$ alloc/free; bitmap uses less memory per block but requires scanning for free bits |
| **Slab** | Per-slab free list + coloring | Magazine-based (Bonwick & Adams, 2001) | Per-slab is simpler; magazine layer adds per-CPU caches for better scalability on multi-core systems |
| **Backing allocator** | Python ctypes + mmap simulation | Direct C/Rust implementation | Python is portable and debuggable; C/Rust gives real performance numbers and system-level control |
| **Fragmentation strategy** | Specialized allocators (zero external frag) | Buddy allocator, TLSF | Buddy allocator handles variable sizes with bounded fragmentation; TLSF provides $O(1)$ allocation for real-time systems |

### Key References

- Bonwick, "The Slab Allocator: An Object-Caching Kernel Memory Allocator" (1994) — [USENIX](https://www.usenix.org/legacy/publications/library/proceedings/bos94/bonwick.html)
- Bonwick & Adams, "Magazines and Vmem: Extending the Slab Allocator to Many CPUs and Arbitrary Resources" (2001) — [USENIX](https://www.usenix.org/legacy/event/usenix01/bonwick.html)
- Knuth, "The Art of Computer Programming, Vol. 1: Fundamental Algorithms" (1997) — Section 2.5: Dynamic Storage Allocation
- Masmano et al., "TLSF: A New Dynamic Memory Allocator for Real-Time Systems" (2004) — [IEEE](https://doi.org/10.1109/ECRTS.2004.35)
- Berger, McKinley & Blumofe, "Hoard: A Scalable Memory Allocator for Multithreaded Applications" (2000) — [ASPLOS](https://doi.org/10.1145/356989.357000)

## Real-World Applications

Memory allocation is one of the most performance-critical operations in systems software. The default allocator is designed for correctness and generality, but specialized allocators can deliver order-of-magnitude improvements for workloads with predictable allocation patterns. Understanding allocator design is essential for anyone building performance-sensitive systems.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Game engines** | Per-frame arena allocators for temporary objects (particles, UI elements, physics contacts) that are bulk-freed every 16ms | Eliminates allocation overhead from the hot path; engines like Unity and Unreal use custom allocators throughout |
| **Embedded systems** | Pool allocators for fixed-size message buffers in RTOS environments where malloc is forbidden due to non-deterministic latency | Guarantees worst-case allocation time, meeting hard real-time deadlines (e.g., automotive ECUs, avionics) |
| **Database engines** | Slab allocators for connection objects, query plan nodes, and buffer pool pages that are frequently allocated and freed | Reduces allocation overhead by 80-90% for high-throughput OLTP workloads processing millions of transactions per second |
| **Real-time systems** | TLSF or pool allocators in audio processing, robotics control loops, and trading systems where allocation jitter causes audible glitches or missed deadlines | Provides $O(1)$ worst-case allocation time, eliminating the tail latency spikes caused by malloc's occasional coalescing |
| **High-performance computing** | Arena allocators for per-iteration scratch space in numerical simulations, avoiding millions of individual malloc/free calls per timestep | Reduces memory management overhead from 15-20% of runtime to under 1%, directly improving simulation throughput |

## Project Structure

```
custom-memory-allocator/
├── src/
│   ├── __init__.py
│   ├── arena/
│   │   ├── __init__.py
│   │   ├── bump_allocator.py      # Linear bump allocator with alignment
│   │   ├── growing_arena.py       # Arena that chains multiple blocks
│   │   └── scratch.py             # Scratch arena with save/restore points
│   ├── pool/
│   │   ├── __init__.py
│   │   ├── fixed_pool.py          # Fixed-size block pool with embedded free list
│   │   ├── typed_pool.py          # Type-aware pool with constructor/destructor hooks
│   │   └── multi_pool.py          # Multi-size pool (dispatches to size-appropriate pool)
│   ├── slab/
│   │   ├── __init__.py
│   │   ├── slab_cache.py          # Slab cache with partial/full/empty slab lists
│   │   ├── coloring.py            # Cache coloring for reduced conflict misses
│   │   └── reclamation.py         # Slab reclamation under memory pressure
│   └── benchmarks/
│       ├── __init__.py
│       ├── throughput.py           # Allocation/deallocation throughput benchmarks
│       ├── fragmentation.py        # Fragmentation measurement over allocation patterns
│       └── comparison.py           # Side-by-side comparison with system allocator
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run arena allocator demo with allocation pattern visualization
python -m src.arena.bump_allocator --size 1048576 --allocations 10000

# Pool allocator with fixed-size blocks
python -m src.pool.fixed_pool --block-size 64 --pool-size 4096 --pattern random

# Slab allocator with object caching
python -m src.slab.slab_cache --object-size 128 --slab-size 4096 --pattern churn

# Benchmark all allocators against system malloc
python -m src.benchmarks.comparison --allocations 100000 --pattern mixed

# Measure fragmentation over time
python -m src.benchmarks.fragmentation --allocator pool --duration 10000 --pattern adversarial
```

## Implementation Details

### What makes this non-trivial

- **Alignment-aware bump allocation**: The arena allocator must respect alignment requirements (8-byte for most types, 16-byte for SIMD). The implementation computes the aligned offset using bitwise operations: `aligned = (offset + align - 1) & ~(align - 1)`, which is branchless and handles all power-of-two alignments correctly.
- **Embedded free list without extra memory**: The pool allocator stores the free list pointer inside each free block's first bytes. This means the free list costs zero additional memory — but requires careful handling to avoid corrupting the pointer when the block is in use. The implementation validates pointer integrity on free to detect double-free and use-after-free bugs.
- **Growing arena with block chaining**: When the arena's current block is exhausted, a new block is allocated and linked to the previous one. The implementation uses a linked list of blocks with exponential growth (each new block is 2x the previous), amortizing the cost of system allocations while keeping the bump-pointer fast path unchanged.
- **Cache coloring implementation**: The slab allocator offsets objects within each slab by a different amount to spread them across CPU cache sets. The implementation computes the optimal number of colors based on the object size and cache line size, and rotates colors across slabs to minimize conflict misses in L1/L2 cache.
- **Fragmentation analysis tooling**: The benchmark suite tracks internal and external fragmentation over time for different allocation patterns (sequential, random, adversarial). It visualizes the memory layout as a heatmap showing allocated, free, and fragmented regions, making it easy to see why certain patterns cause fragmentation in general-purpose allocators but not in specialized ones.
