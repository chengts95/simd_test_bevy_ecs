 

# High-Performance ECS, SIMD, and Parallelism Benchmarks in Rust & Bevy

This repository demonstrates how to achieve **real high-performance computation** in Rust and Bevy ECS—beyond the shallow “DOD caching advantage” that many workloads rely on.

Through a series of controlled benchmarks, we analyze:

* The real cost of Bevy’s ECS abstraction layers
* The hidden performance implications of Rust/Bevy safety and convenience
* How manual SIMD (AVX2) and low-overhead parallel runtimes outperform generic systems by **4×+**
* Why peak performance requires direct data access and precise control over iteration and threading

> **TL;DR**
> Rust and Bevy do *not* automatically give zero-cost abstractions.
> Achieving C/OpenMP-level performance requires explicit control over memory, aliasing, changed ticks, and parallel scheduling—which often involves `unsafe`.

---

## ⚙️ 1. Test Setup

**Hardware:**

> *CPU: Intel 10700K @4.7Ghz, 8 cores.*

**Command:**

```bash
cargo run --release
```

**Configuration:**
OS: Win11
Bevy: 0.17.2
* **1,000,000 entities** simple move systems
* **1000 iterations**
* 8 physical cores for parallel execution
* All tests use identical data with preheated cache
* Global flag `-C target-cpu=native`
* [fork_union](https://github.com/ashvardanian/ForkUnion) is used as the compute thread pool

---

##  2. Final Benchmark Results

| #   | Test Name                             | Avg Time | Summary                                                   |
| --- | ------------------------------------- | -------- | --------------------------------------------------------- |
| 1   | Bevy App serial (query for)           | 1.641 ms | Standard `for` loop; high abstraction overhead.           |
| 2   | Bevy App serial (query iter for each) | 937.6 µs | Cost of writing changed ticks.                            |
| 3   | Bevy World serial (QueryState, table) | 471.2 µs | Bypasses changed ticks → allows AVX2 auto-vectorization.       |
| 4   | Bevy App parallel (query par_iter)    | 945.5 µs | Default parallel API performs similarly to [2].        |
| 5   | Own App serial (scheduler)            | 915.3 µs | Custom scheduler baseline (close to Bevy API cost).       |
| 6   | Own App Table serial (AVX2)           | 507.7 µs | No changed ticks + AVX2.                                  |
| 7   | ECS Evil Table serial + AVX2          | 498.6 µs | Unsafe raw-pointer table; similar to QueryState.          |
| 8   | ECS Table parallel (FUPool) + AVX2    | 171.4 µs | **Fastest**: low-overhead parallelism + AVX2.             |
| 9   | ECS Bevy Task Table parallel + AVX2   | 487.6 µs | `bevy_tasks` overhead keeps performance close to serial.  |
| 10  | BadEvilHack Vec parallel (4 threads)  | 224.6 µs | Chunked Vec + fixed-thread FUPool; competitive with best. |

---

## 3. Analysis: Rust/Bevy “Performance Taxes”

These benchmarks show several sources of overhead that appear in Rust/Bevy when targeting **high-throughput numerical workloads**.

---

###  **(1) SIMD auto-vectorization is affected by changed ticks**

Rust’s auto-vectorizer requires extremely simple aliasing and write patterns.
Bevy’s default query iterators perform **change-tick writes**, which introduce memory stores that block the best vectorization.

Comparing:

* `[2]` 937 µs
* `[3]` 471 µs

Accessing tables directly via `QueryState` avoids tick writes (with better AVX2 auto-vectorization) and nearly **halves** the execution time.

**Conclusion:**
For high-intensity numerical kernels, direct table access is currently the most SIMD-friendly path.

---

###  **(2) System abstraction layers influence hot-loop performance**

Features like `IntoSystem` and automatic system wrapping provide excellent ergonomics.
However, they also restrict the use of:

```rust
#[target_feature(enable = "avx2")]
```

and introduce additional dynamic wrappers that matter in microbenchmarks.

**A table-based iterator API could enable the best of both worlds.**

---

### **(3) `bevy_tasks` has significant scheduling overhead**

Bevy’s task pool is general-purpose and async-friendly, which is ideal for gameplay logic but less optimal for dense numerical kernels.

Comparing:

* `[9]` Bevy Task Parallel = **487 µs**
* `[6]` Serial AVX2 = **507 µs**

→ No meaningful parallel gain in this workload pattern.

---

###  **(4) `fork_union` achieves HPC-level parallel throughput**

`FUPool` delivers:

* `[8]` = **171 µs** (fastest)

Its low scheduling overhead and fork-join-optimized design make it well-suited for wide vector loops.

This suggests that HPC-style workloads benefit from specialized thread pools.

---

## 4. Conclusion: Out-of-Box Zero-Cost Is Hard

###  High-frequency simulation is µs-sensitive

For the simple move system with 1M entities:

* `[8]` 171 µs → **~97 iterations per frame**
* `[2]` 937 µs → **~17 iterations per frame**

Parallel computing + AVX2 can produce a **5×** difference.

---

### Cache layout matters more than algorithmic differences

All high-speed results (`[3]`, `[6]`, `[8]`) rely on:

* contiguous slices
* stable aliasing
* no metadata writes
* predictable stride
* table-level iteration

This aligns strongly with DOD-style ECS.

---

### CPU-bound workloads differ from game workloads

Games are often GPU-limited, CPU-GPU communication could be the bottleneck and might not benefit much from CPU caches.
But for:

* scientific computing
* real-time digital twins
* physics solvers
* HPC micro-kernels
* 
CPU-side throughput is decisive. Our DOD-oriented ECS and SIMD kernels can fully utilize large L3-cache CPUs like AMD X3D, achieving performance gains far beyond what typical game workloads can exploit.

---

## 🧩 Notes on Bevy ECS Performance Characteristics

This project focuses on a narrow domain: **high-throughput numerical kernels inside ECS**.
Bevy is designed for a much broader range of workloads, with different priorities.

Our findings highlight situations where developers may wish to use lower-level APIs for peak performance.

### 1. Change detection and SIMD

Tick writes are necessary for change tracking but add memory pressure.
Direct table reads avoid this and allow full vectorization.

### 2. System abstraction layers

They provide safety and ergonomics but make it harder to use features like manual SIMD.
A table iterator API would open new possibilities.

### 3. Parallel scheduling differences

General-purpose pools optimize for flexibility; HPC-style code benefits from minimal-overhead parallel dispatch.

---

## 🧪 Purpose of This Repository

This repository aims to provide:

* reproducible benchmarks
* reference implementations of SIMD-friendly ECS loops
* demonstrations of different parallel runtimes
* guidance for users with simulation-heavy or CPU-bound workloads

If these insights help Bevy improve—great.
If they help simulation developers reach the limits of Rust performance—even better.

 
