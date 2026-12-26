---
layout: post
title: "How to Think About Optimizing Matrix Multiplication on a CPU"
lang: en
translation_key: cpu-matmul
permalink: /en/cpu-matmul/
date: 2026-12-05 16:20:36 +0900
last_modified_at: 2026-12-26 11:44:37 +0900
---

This is the explanation I wish I'd had when I was learning how to optimize matrix multiplication.

I learned primarily from the following articles.

- <https://cs.stanford.edu/people/shadjis/blas.html>
- <https://siboehm.com/articles/22/Fast-MMM-on-CPU>
- <https://salykova.github.io/matmul-cpu>

As I read through them, I realized I didn't know enough about how CPUs access memory, and I found it difficult to visualize what the code was actually computing. In this article, I'll try to fill in those gaps.

Understanding the CPU's memory hierarchy helps us answer two questions that will guide our optimizations.

- How can we make efficient use of the data we've already loaded?
- Given how the data is laid out in memory, in what order should we read it?

We'll first look at the CPU's memory hierarchy and then optimize our matrix multiplication code step by step, keeping these questions in mind.

> The code and memory-access patterns in this article are deliberately simplified to illustrate the optimizations. Actual register and cache usage, as well as performance, depend on the CPU, compiler, and matrix dimensions.

**Table of contents**

* Contents
{:toc}

## 1. Matrix Multiplication Recap

Each element of the product `C = A × B` is the dot product of one row of `A` and one column of `B`.

```text
// A is M x K and B is K x N.
C[m, n] =
    A[m, 0] * B[0, n]
  + A[m, 1] * B[1, n]
  + ...
  + A[m, K-1] * B[K-1, n]
```

We repeat this for all `M × N` elements of `C`, for a total of roughly `2 × M × N × K` arithmetic operations counting both multiplications and additions.

The optimizations here leave that operation count essentially the same. They make the same arithmetic more efficient by changing the order of computation, how much work the CPU does at once, and how the implementation moves and reuses data. [Strassen's algorithm](https://en.wikipedia.org/wiki/Strassen_algorithm) is outside the scope of this article.

## 2. The CPU Memory Hierarchy and Data Access

### 2.1 The Memory Hierarchy

A CPU gets the data it needs from a hierarchy of registers, caches, and main memory. A simplified view looks like this.

```text
(fast, small)
    Registers
       ↓
    L1 cache
       ↓
    L2 cache
       ↓
    Main memory
(slow, large)
```

In general, the closer a level of the memory hierarchy is to the CPU's execution units, the faster it is to access and the smaller its capacity. On a cache hit, the CPU can get the data from the cache. On a miss, it has to fetch the data from a lower level of the memory hierarchy, which takes longer. Cache space is limited, so bringing in new data can evict data that was already there.

### 2.2 Data Reuse and Contiguous Memory Access

#### 2.2.1 Reuse Data Soon After Loading It

Suppose we want to compute both the sum and the sum of squares of the elements in an array called `data`. One way is to make two passes through it.

```c
for (i = 0; i < N; i++) {
    sum += data[i];
}
for (i = 0; i < N; i++) {
    sum_sq += data[i] * data[i];
}
```

The second loop comes back to `data[0]` after the first loop has scanned the whole array. For a small `N`, that element may still be in cache. For a large `N`, it may have been evicted by then, so the CPU has to fetch it again from a lower level of the memory hierarchy.

We can combine the two passes.

```c
for (i = 0; i < N; i++) {
    x = data[i];
    sum += x;
    sum_sq += x * x;
}
```

Each iteration now loads `data[i]` once for both calculations, reducing the need to reload it. This illustrates **temporal locality**, the tendency to access the same data repeatedly within a short period of time. Actual memory accesses depend on compiler optimizations.

We'll apply the same idea to tiling in Section 3.4.

#### 2.2.2 Access Contiguous Elements

**Data in memory is laid out linearly.** This lets us describe pieces of data as adjacent or far apart based on their addresses.

Accessing nearby memory addresses in succession helps the CPU use its cache efficiently.

Caches move data in fixed-size chunks called [cache lines](https://gameprogrammingpatterns.com/data-locality.html). When the CPU loads an element into cache, it also brings in any neighboring elements that share that cache line.

Suppose `data` is stored contiguously. Accessing `data[0]` can bring `data[1]` and `data[2]` into cache at the same time, so they may already be there by the time we access them.

```text
Memory layout

... | data[0] | data[1] | data[2] | data[3] | ...
    |_______________ cache line ________________|
```

With widely spaced accesses, we may use just one element from each cache line we fetch. Accessing nearby elements lets us use more of each cache line. This access pattern exhibits **spatial locality**.

As we optimize matrix multiplication, we'll look for ways to reuse data soon after loading it and to access nearby memory addresses in succession.

### 2.3 Matrix Memory Layout: Row-Major, Column-Major
{: id="23-matrix-memory-layout"}

A matrix is conceptually a two-dimensional array of elements.

```text
1 2 3
4 5 6
```

As discussed above, memory addresses are one-dimensional, so we need a way to lay out the elements of a two-dimensional matrix in a linear sequence. Two common layouts are **row-major**, which places the elements of each row next to one another, and **column-major**, which does the same for each column.

```text
# Row-major order in memory
| 1 | 2 | 3 | 4 | 5 | 6 |

# Column-major order in memory
| 1 | 4 | 2 | 5 | 3 | 6 |
```

> The layout depends on the language or library. Fortran uses column-major order. NumPy uses row-major order by default and also supports column-major order.

For a row-major `K × N` matrix `B`, the element at row `k` and column `n` has the flat index `k*N+n`. Scanning across a row accesses consecutive elements.

```text
# Accessing elements in one row (row-major order)
B[k*N+n], B[k*N+(n+1)], B[k*N+(n+2)], ...  // elements at (k,n), (k,n+1), (k,n+2), ...
```

Scanning down a column advances by `N` elements at a time.

```text
# Accessing elements in one column (row-major order)
B[0*N+n], B[1*N+n], B[2*N+n], ...  // elements at (0,n), (1,n), (2,n), ...
```

With row-major storage, scanning across a row usually makes better use of each cache line. With column-major storage, the contiguous direction is down a column. The relationship between memory layout and access order helps explain the loop reordering and SIMD optimizations in the next sections.

## 3. Optimizing Matrix Multiplication

All matrices in the following examples use row-major storage.

### 3.1 Baseline: Naive Matrix Multiplication

The baseline computes one output element at a time. The innermost loop takes the dot product of a row of `A` and a column of `B`, then stores the result in `C`.

```c
for (m = 0; m < M; m++) {
    for (n = 0; n < N; n++) {
        sum = 0;
        for (k = 0; k < K; k++) {
            sum += A[m, k] * B[k, n];
        }
        C[m, n] = sum;
    }
}
```

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-naive-ver3.jpg' | relative_url }}" alt="Naive matrix multiplication computing one output element at a time" style="width: 80%; max-width: 800px; height: auto;">

_The naive implementation computes the elements of `C` one at a time._
{: align="center"}

**Benefits**

- The loop reads a row of `A` contiguously, making good use of each cache line it fetches.

**Drawbacks**

- Accesses to `B` are spaced `N` elements apart, so each access may use only a small part of the cache line it brings in.
- Computing the next element of `C` in the same row scans the row of `A` again. If its data has been evicted, the CPU has to fetch it again from a lower level of the memory hierarchy.

### 3.2 Loop Reordering

Switching the loop order from `m → n → k` to `m → k → n` changes the access pattern. We load a single element of `A`, multiply it by consecutive elements in a row of `B`, and add the products to the corresponding elements in a row of `C`.

```c
// C is initialized to zero.
for (m = 0; m < M; m++) {
    for (k = 0; k < K; k++) {
        a = A[m, k];
        for (n = 0; n < N; n++) {
            C[m, n] += a * B[k, n];
        }
    }
}
```

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-loop-order-ver3.jpg' | relative_url }}" alt="Reordered loops reading contiguous elements across a row of B" style="width: 80%; max-width: 800px; height: auto;">

_Changing the loop order makes reads from `B` contiguous._
{: align="center"}

**Benefits**

- Each loaded element of `A` is used in `N` multiplications.
- Contiguous accesses to `B` make better use of cache lines.

**Drawbacks**

- Each iteration of the `k` loop loads the partial sums for the same row of `C` into registers and stores them back, even when the row stays in cache.
- For long rows, some elements of `C` may be evicted from cache before the next update.

Section 3.4 tackles those repeated loads and stores.

### 3.3 SIMD Vectorization

The reordered inner loop updates consecutive elements of `C`.

```c
for (n = 0; n < N; n++) {
    C[m, n] += a * B[k, n];   // a = A[m, k]
}
```

Those updates are independent and can be performed in parallel using **SIMD (single instruction, multiple data)**. Processing four elements per instruction reduces the number of arithmetic instructions for those updates to roughly a quarter.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-simd-image-ver2.jpg' | relative_url }}" alt="One SIMD instruction operating on several elements in parallel" style="width: 80%; max-width: 800px; height: auto;">

_One SIMD instruction operates on multiple elements._
{: align="center"}

Four lanes don't guarantee a fourfold speedup. The amount of data to load and store stays the same, and performance also depends on how quickly the CPU can execute the instructions. The vector width depends on the hardware. For example, AVX2 provides 256-bit vectors that can hold eight 32-bit floating-point values.

Suppose a vector can hold `W` elements. We broadcast a scalar from `A` into all its lanes, load `W` consecutive elements from `B` and `C`, and update the vector of partial sums.

```c
a_vec = broadcastW(A[m, k]);   // Fill W lanes with the same value: [a, a, ..., a].
b_vec = loadW(B[k, n:n+W]);   // Load W elements of B: [b1, b2, ..., bW].
c_vec = loadW(C[m, n:n+W]);   // Load W elements of C: [c1, c2, ..., cW].

// On CPUs with fused multiply-add (FMA), a single instruction can multiply and add.
c_vec = multiply_add(a_vec, b_vec, c_vec);  // [c1, c2, ..., cW] += [a*b1, a*b2, ..., a*bW]

storeW(C[m, n:n+W], c_vec);   // Store the W updated elements of C.
```

#### Pseudocode

```c
// C is initialized to zero.
// Assume N is divisible by W. A full implementation also handles any remaining elements.
for (m = 0; m < M; m++) {
    for (k = 0; k < K; k++) {
        a_vec = broadcastW(A[m, k]);
        for (n = 0; n < N; n += W) {
            b_vec = loadW(B[k, n:n+W]);
            c_vec = loadW(C[m, n:n+W]);
            c_vec = multiply_add(a_vec, b_vec, c_vec);
            storeW(C[m, n:n+W], c_vec);
        }
    }
}
```

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-simd-ver3.jpg' | relative_url }}" alt="Vectorized inner loop updating consecutive elements of C in groups" style="width: 80%; max-width: 800px; height: auto;">

_The loop follows the same access pattern as in Section 3.2 and updates `W` elements per iteration._
{: align="center"}

The inner loop now executes `N/W` iterations. Vector loads and stores also reduce the number of instructions needed to move elements of `B` and `C`. The implementation still loads and stores the same parts of `C` on every iteration of the `k` loop.

### 3.4 Register Blocking

The SIMD version highlights two opportunities for reuse in registers.

- **R1. Inputs from `B`.** Each row of `B` contributes to several rows of `C`. The current loop uses each vector of `B` for just one output row, then reloads that same vector for the next row.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-b_vec.jpg' | relative_url }}" alt="The same vector from B being loaded for two output rows" style="width: 90%; max-width: 800px; height: auto;">

_The loop loads the same data from `B` again for each output row._
{: align="center"}

- **R2. Partial sums in `C`.** On each iteration of the `k` loop, the inner `n` loop loads, updates, and stores the vectors of partial sums for the current row of `C`.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-c_write.jpg' | relative_url }}" alt="Partial sums being read from and written back to C at every step" style="width: 90%; max-width: 800px; height: auto;">

_The loop repeatedly loads and stores the same elements of `C`._
{: align="center"}

We can tackle R1 by computing a tile of output elements together, then address R2 by keeping that tile's partial sums in registers.

#### Reuse Inputs Across an Output Tile

The diagram shows the elements of `A` and `B` needed for two different groups of output elements. Treat each square as one matrix element.

<img src="{{ '/assets/images/cpu-matmul/triton-tiling.jpg' | relative_url }}" alt="Input elements needed to compute nine outputs in a row and in a three-by-three tile" style="width: 80%; max-width: 800px; height: auto;">

_Figure from the [Triton matrix multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)._
{: align="center"}

With `K = 9`, computing nine elements in a single row of `C` (top) requires 90 distinct input elements (9 from `A` and 81 from `B`), while a 3 × 3 tile (bottom) requires 54 (27 from each matrix). Both groups of nine outputs take the same number of arithmetic operations. In the row, each element of `A` contributes to nine outputs and each element of `B` contributes to one. In the tile, each element from either input contributes to three outputs.

The actual number of loads depends on what stays in registers and cache. Splitting the output into small regions and computing one region at a time is called **tiling**. When a tile spans several output rows, we can load a vector from `B` once and reuse it across those rows.

#### Keep Partial Sums in Registers

To address R2, we can keep a tile's partial sums in SIMD registers throughout the loop over `k`. Once all contributions have been added, we store the completed tile to `C`.

```text
Before: load and store C on each iteration over k
C (memory)         Register
    |                  |
    | ---- load -----> |
    |                  | += A[0] * B[0]
    | <---- store ---- |
    |                  |
    | ---- load -----> |
    |                  | += A[1] * B[1]
    | <---- store ---- |
    |                  |
    | ---- load -----> |
    |                  | += A[2] * B[2]
    | <---- store ---- |
    |                  |
    ...                ...

After: keep the partial sum in a register
C (memory)         Register
                       |
                       | = 0
                       | += A[0] * B[0]
                       | += A[1] * B[1]
                       | += A[2] * B[2]
                       | ...
                       |
    | <---- store ---- |
```

Each output element in the tile needs space for its accumulator. If the tile is too large, the compiler may spill some of those values to memory, reintroducing the memory traffic we were trying to avoid. Tile size therefore balances input reuse against register pressure. The appropriate size depends on the SIMD width and the number of available registers.

This technique is called **register blocking**. A small output tile lets us reuse both input vectors and partial sums directly in registers.

#### Pseudocode

```c
// W is the number of elements in a SIMD vector.
// Choose R based on the number of available registers.
// Wider tiles can use multiple SIMD vectors per row.
// Assume M and N are divisible by R and W, respectively.
for (m = 0; m < M; m += R) {
    for (n = 0; n < N; n += W) {
        C_tile = 0;    // Initialize the R x W tile.
        for (k = 0; k < K; k++) {
            B_vec = SIMD_load(B[k, n:n+W]); // Load W consecutive elements from one row of B.
            // Reuse the same B_vec across R rows.
            for (r = 0; r < R; r++) {
                a = A[m + r, k];
                A_vec = broadcast(a);
                C_tile[r, :] += A_vec * B_vec;
            }
        }
        // Store the tile after all K contributions have been accumulated.
        for (r = 0; r < R; r++) {
            SIMD_store(C[m + r, n:n+W], C_tile[r, :]);
        }
    }
}
```

The loops are easier to follow from the inside out. For a given `k`, the innermost loop over `r` adds a contribution to each row of an `R × W` output tile.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-ver4-r.jpg' | relative_url }}" alt="Register blocking showing one contribution to an output tile" style="width: 30%; max-width: 400px; height: auto;">

_One step along `k` contributes to every element in the output tile. The final store after the loop over `k` is omitted from the diagram._
{: align="center"}

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-ver4-k.jpg' | relative_url }}" alt="Accumulation over K completing one register tile" style="width: 30%; max-width: 400px; height: auto;">

_After `K` iterations, the `R × W` tile is complete and can be stored._
{: align="center"}

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-ver4-n.jpg' | relative_url }}" alt="Register tiles moving across the columns of C" style="width: 30%; max-width: 400px; height: auto;">

_The `n` loop moves across `C` in steps of `W` columns._
{: align="center"}

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-register-blocking-ver4-m.jpg' | relative_url }}" alt="Register tiles moving down the rows of C" style="width: 30%; max-width: 400px; height: auto;">

_The outermost loop over `m` advances by `R` rows at a time until all of `C` is covered._
{: align="center"}

Compared with the previous version, this loop reuses each element of `A` across fewer output columns at a time. In return, it reuses vectors from `B` across several output rows and eliminates the repeated transfers of partial sums between registers and memory inside the loop over `k`.

### 3.5 Cache Blocking

Register blocking accumulates over the entire `K` dimension for each output tile before moving to the next. This leaves two opportunities to improve cache reuse.

- **C1. Moving across columns.** The next output tile needs some of the same elements of `A`.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-cache-blocking-n-ver2.jpg' | relative_url }}" alt="Neighboring register tiles along N reusing the same part of A" style="width: 60%; max-width: 800px; height: auto;">

_The elements of `A` may be evicted from cache before the next tile uses them._
{: align="center"}

- **C2. Moving down rows.** When we move to a new group of output rows, we need to access the same elements of `B` again.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-cache-blocking-m-ver2.jpg' | relative_url }}" alt="Neighboring register tiles along M reusing the same part of B" style="width: 60%; max-width: 800px; height: auto;">

_The elements of `B` may be evicted from cache before the loop needs them again._
{: align="center"}

With large matrices, these inputs may be evicted from cache as the CPU accesses other data before reusing them. We want to do more work with each block of input while it's still cached. The examples below treat cache as a single level. A production implementation may tune separately for L1, L2, and L3.

#### Reuse Inputs While They're in Cache

Take a larger `MC × NC` region of `C` and compute all the `R × W` register tiles within it as a group. Also split the `K` dimension into chunks of size `KC`, so the relevant `MC × KC` block of `A` and `KC × NC` block of `B` can fit in cache.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-cache-blocking1-ver2.jpg' | relative_url }}" alt="A cache-sized output block divided into smaller register tiles" style="width: 50%; max-width: 800px; height: auto;">

_A cache-sized output block contains several smaller register tiles._
{: align="center"}

We update each register tile as before, accumulating contributions from a chunk of length `KC` along the `K` dimension. Working inside one block limits the amount of other data we access between uses of the same input. The red circle in the diagram shows how we reuse part of `A` when moving across columns within the block (C1). The blue circle shows how we reuse part of `B` when moving down rows (C2).

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-cache-blocking-register.jpg' | relative_url }}" alt="Reuse of A and B as register tiles move within a cache block" style="width: 80%; max-width: 800px; height: auto;">

_One pass through the register tiles adds the contributions for a single `KC` chunk._
{: align="center"}

After that pass, the output block still contains partial sums. We keep the location of the `C` block fixed, move the blocks of `A` and `B` forward by `KC` along the `K` dimension, and repeat.

<img src="{{ '/assets/images/cpu-matmul/cpu-matmul-cache-blocking3-ver2.jpg' | relative_url }}" alt="Input blocks advancing along K while the output block remains fixed" style="width: 60%; max-width: 800px; height: auto;">

_The input blocks advance along `K` while the output block stays in place._
{: align="center"}

Once all chunks along `K` are processed, the `MC × NC` output block is complete. We repeat the computation for the remaining blocks across the rows and columns of `C`.

> Register blocking kept each output tile's partial sums in registers while accumulating over the entire `K` dimension. Cache blocking stores them after each `KC` chunk and reloads them for the next one. This adds loads and stores of `C` and improves reuse of `A` and `B` from cache.

This is **cache blocking**. It limits the amount of data the computation works on at once so inputs can be reused before they're evicted.

#### Choosing Block Sizes

Register tile dimensions depend on the vector width and register count. For cache blocking, choose `MC`, `NC`, and `KC` based on the cache capacity and how much reuse the block sizes allow. The code controls the range of addresses it accesses. The CPU decides which data stays in cache.

#### Pseudocode

```c
// C is initialized to zero.
// Assume M, N, and K are divisible by MC, NC, and KC. Also assume R divides MC and W divides NC.
// The microkernel updates one R x W register tile as in the previous section.
// For each KC chunk, it loads the current partial sums of C, accumulates, and stores them back.
for (m0 = 0; m0 < M; m0 += MC) {
    for (n0 = 0; n0 < N; n0 += NC) {
        for (k0 = 0; k0 < K; k0 += KC) {
            // Update the MC x NC block one R x W register tile at a time.
            for (m = m0; m < m0 + MC; m += R) {
                for (n = n0; n < n0 + NC; n += W) {
                    microkernel(
                        C[m:m+R, n:n+W],
                        A[m:m+R, k0:k0+KC],
                        B[k0:k0+KC, n:n+W]
                    );
                }
            }
        }
    }
}
```

The outer loops are written in `m0 → n0 → k0` order to make the connection with register blocking easier to see. Other orders can favor reuse of different input blocks. The same microkernel performs the arithmetic on each register tile, while the surrounding loops determine how much input data can be reused from cache.

## 4. Implementation and Benchmarks

I used Codex to implement all five versions. The code is available in the [benchmark repository](https://github.com/takomasan/blog-matmul-cpu/blob/main/README_en.md).

### 4.1 Experimental Setup

The five implementations from Sections 3.1 to 3.5 were written in C and benchmarked using a single thread on an Apple M4 processor. The inputs were square, row-major matrices of single-precision values (`float`). All versions were compiled with Apple Clang using `-O3 -mcpu=apple-m4` with automatic vectorization disabled. All used fused multiply-add (FMA), and the SIMD versions used Arm NEON intrinsics. The two blocked implementations shared the same `4 × 8` register tile and kernel. The cache-blocked version used fixed block sizes of `MC = 64`, `NC = 128`, and `KC = 128`.

I measured all five versions at eight sizes from `N = 32` to `N = 2048`, and measured only the two blocked versions at `N = 2304`, `2560`, and `3072`. After warm-up, I randomized the order in which the implementations ran and took the median of seven samples for each implementation and size. Timings included zeroing the output where required. Memory allocation, input generation, reference calculation, and validation were outside the timed portion. After each sample, I checked that every output element was within tolerance of a double-precision reference.

### 4.2 Benchmark Results

Times are in milliseconds. Speedup is the execution time of `register_4x8` divided by that of `cache_4x8`, so a value above 1 means cache blocking was faster. A dash indicates that the version wasn't measured at that size.

| Matrix size N | 3.1 (naive) | 3.2 (loop_order) | 3.3 (SIMD) | 3.4 (register_4x8) | 3.5 (cache_4x8) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.0180 | 0.0111 | 0.0095 | 0.0015 | 0.0017 | 0.875× |
| 64 | 0.1899 | 0.0736 | 0.0402 | 0.0125 | 0.0138 | 0.909× |
| 128 | 2.0809 | 0.5667 | 0.2867 | 0.1150 | 0.1169 | 0.984× |
| 256 | 20.0850 | 5.1650 | 2.1841 | 0.9807 | 0.9676 | 1.014× |
| 512 | 186.8510 | 39.9080 | 19.0010 | 7.9895 | 7.9295 | 1.008× |
| 1024 | 1687.6490 | 301.4400 | 146.2570 | 64.7580 | 66.4380 | 0.975× |
| 1536 | 5743.6200 | 999.7670 | 473.1200 | 223.3010 | 209.0710 | 1.068× |
| 2048 | 21136.8820 | 2351.9430 | 1111.0060 | 825.6850 | 570.5060 | 1.447× |
| 2304 | — | — | — | 1360.3220 | 716.7530 | 1.898× |
| 2560 | — | — | — | 1913.7650 | 984.5010 | 1.944× |
| 3072 | — | — | — | 6579.0000 | 1792.2120 | 3.671× |

At all eight matrix sizes tested with all five implementations, loop reordering reduced execution time, followed by further reductions from NEON vectorization and register blocking.

Register blocking and cache blocking performed similarly on the smaller matrices. The gap widened at the largest sizes. Cache blocking was about 1.45× as fast at `N = 2048` and about 3.67× as fast at `N = 3072`.

One likely explanation is that, for smaller matrices, much of the input data can stay in cache with register blocking alone. Cache blocking then offers little additional benefit and adds loop overhead and extra loads and stores of partial sums. As the matrices grow, the register-blocked version accesses more data between successive uses of the same input, making eviction more likely. Cache blocking limits how much data is accessed between those uses. For larger matrices, the benefit of improved data reuse appears to outweigh the additional overhead.

## 5. Summary

| Optimization | Main benefit |
|---|---|
| Loop reordering | Accesses consecutive memory addresses and reuses a loaded input element across an output row |
| SIMD | Uses fewer instructions to perform multiply-adds across multiple elements |
| Register blocking | Reuses input vectors and partial sums in registers |
| Cache blocking | Reuses input blocks while they're still cached |

The common theme is to get more work out of each load. Optimizing matrix multiplication is as much about moving and reusing data as it is about performing arithmetic.

I plan to cover packing, prefetching, multithreading, and GPU matrix multiplication in future articles.
