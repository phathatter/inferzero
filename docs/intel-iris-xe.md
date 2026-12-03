# The Iris Xe integrated GPUs (11th-13th Core, Xe-LP)

inferzero is written and tested on Core Ultra iGPUs (Xe-LPG and newer) and discrete Arc cards. The iGPUs sold as
**Intel Iris Xe** on 11th, 12th and 13th generation Core CPUs are a different family (Xe-LP, the GPU of Tiger, Alder
and Raptor Lake): same brand, older architecture, and they have never been measured here. This page records what one
of them shows, so the next person with one knows where to start.

**Nothing below says the engine runs on such a GPU. It says what the machine answers.** A measured run is asked for
(issues: the Hardware results template); the open questions this page cannot answer are: does a current driver expose
every extension the kernels need, and which model sizes fit a 16 GB Iris Xe machine.

## The machine, measured 2026-11-18 (phathatter)

HP Spectre x360 14-ef2xxx, 13th Gen Core i5-1335U (the iGPU: **Intel Iris Xe, 80 EUs, Xe-LP**), 16 GB of RAM,
Windows 11 26200. Graphics driver **31.0.101.4255** — an old driver that came with the machine's Windows Update
path, not from Intel's download center. No other GPU, no discrete card.

`bin\clinfo.exe` from release 2026.11.18.08:

```text
platform: Intel(R) OpenCL HD Graphics
  device: Intel(R) Iris(R) Xe Graphics
  version: OpenCL 3.0 NEO  | driver 31.0.101.4255
  compute units (EUs): 80
  max clock: 1250 MHz
  global mem: 6.3 GiB | max alloc: 3.1 GiB
  local mem (SLM): 64 KiB | L3: 2880 KiB
  max work-group: 512 | host unified mem: 1
  sub-group sizes: 8 16 32
  cl_khr_fp16                                      yes
  cl_khr_integer_dot_product                       -
  cl_intel_subgroups                               yes
  cl_intel_subgroups_short                         yes
  cl_intel_subgroups_char                          yes
  cl_intel_required_subgroup_size                  yes
  cl_intel_subgroup_matrix_multiply_accumulate     -
  cl_intel_split_work_group_barrier                yes
  cl_intel_subgroup_2d_block_io                    -
  cl_khr_subgroup_shuffle                          yes
  cl_intel_unified_shared_memory                   yes
  cl_intel_bfloat16_conversions                    -
  cl_khr_subgroup_extended_types                   yes
```

`bin\gpu_bench.exe` on the same machine ends before it starts:

```text
the Level Zero loader: zeCommandListHostSynchronize missing
cannot load ze_loader.dll (Level Zero)
```

## What the output says

**The good half: the GPU answers the way a 125H does.** OpenCL 3.0 on NEO, sub-groups of 8 (the engine's 8-lane
kernels), `cl_intel_subgroups*`, `cl_khr_fp16`, `cl_intel_split_work_group_barrier`. No XMX and no 2D block IO —
exactly the 125H's shape, which the engine handles as its default path ([install.md](install.md)). Xe-LP's int8
dot-product instruction (DP4a) is in the hardware's ISA (Gen 12).

**The two blocks are the driver, not the GPU:**

1. **No Level Zero.** The driver installed the OpenCL runtime but not the oneAPI GPU components, so there is no
   `ze_loader.dll` and nothing can run (`clinfo` sees the GPU; `gpu_bench` stops at once). The engine now says so in
   words instead of only the line above.
2. **No `cl_khr_integer_dot_product`.** Every int8 dot product in the kernels goes through that extension's built-ins
   (`dot_4x8packed_ss_int` and friends in `zero/kernels/gemm.cl`, `decode.cl`, `moe.cl` and their companions, nine
   kernel files). They are used as OpenCL C 3.0 core-optional built-ins (the kernels build with `-cl-std=CL3.0`), so
   a driver without the extension does not refuse them at the option — it fails them at every kernel build, a few
   seconds into a model load, with a log of unresolved built-ins. The engine now names the missing extension at
   start instead.

Both blocks are of the driver's era: the extension and the Level Zero loader are in the compute runtime that came
with the newer drivers (the engine itself has been tested on 32.0.101.9033, [install.md](install.md)). The hardware
has the instruction; this branch of the driver never exposes the built-ins.

## The fix measured: driver 32.0.101.7092 (2026-12-02)

The same laptop, after the current Intel DCH driver was installed. `clinfo` now reads `cl_khr_integer_dot_product`
**yes** and `gpu_bench` runs — both blocks are indeed of the driver's era, and one driver install clears them:

```text
GPU: Intel(R) Iris(R) Xe Graphics (0xA7A1), Xe-LP, Tiger Lake / Alder Lake (IP 12.3.0), 80 EUs (5 Xe-cores), 7 threads per EU, maximum clock 1250 MHz, 6.9 GiB, shared with the CPU, driver 32.0.101.7092

                             measured       on paper    share
INT8 (XMX)                     no XMX
FP16 (XMX)                     no XMX
BF16 (XMX)                     no XMX
FP32 (vector)               1.38 TFLOPS      1.60 TFLOPS      86%   at 1249 MHz:  86%, held by current
FP16 (vector)               2.77 TFLOPS      3.20 TFLOPS      87%
INT8 DP4a (vector)          3.03 TOPS       6.40 TOPS       47%   at 1249 MHz:  47%, held by current
Memory read                 54.5 GB/s   (the best: block reads, 2 KB in flight a sub-group)
```

Three numbers that shape what such a machine can do:

- **INT8 DP4a at 3.03 TOPS — 47 % of paper** at full clock, so it is the engines, not a held clock. The 125H
  reaches 82 % of its paper DP4a; Xe-LP's DP4a path is further from paper than Xe-LPG's, so prompt processing on a
  laptop iGPU of this kind sits well below the Core Ultra machines even in kind.
- **Memory read 54.5 GB/s** against the 125H's 76.2: generation, which is bound by reading the weights, has
  roughly this ratio to the Core Ultra laptops.
- The iGPU's share grew with the driver: 6.9 GiB total, 3.5 GiB maximum allocation (from 6.3 / 3.1) — still the
  tightest constraint on a 16 GB machine, see the memory section below.

The first measured `runz` model run, and the `ARC_BATCH` answer, are in the next section.

## The first measured model run: Qwen3.5-4B Q4_K_XL (2026-12-03)

The driver of the section above, an HP Spectre x360 (i5-1335U), Windows 11 WDDM, model unsloth
Qwen3.5-4B-MTP-GGUF UD-Q4_K_XL (2.99 GB), the usual measure. Two things decide how the model sits on this GPU
before any number can be read:

- **Resident W8 never fits here.** The resident form keeps the raw Q4 weights and a decoded int8 copy of every
  matrix, about 6.7 GiB before the context — over the 6.44 GiB (the 6.9 GiB share less the driver's half-gig), at
  any `--ctx`: `--bench-pp 4096` lifts the context to 4240, and that shape reported "does not fit: 6.79 GiB" and
  paged anyway. Paged throughput (54 pp / 7.1 tg) sat on top of the JIT numbers below, so nothing was measured
  by paging it — the answer is "do not".
- **`--budget 0` is the only shape that fits on a 16 GB machine:** weights stay Q4 on the GPU and decode in the
  GEMM kernels, 3.80 GiB of GPU buffers at ctx 4240.

```text
Qwen3.5-4B UD-Q4_K_XL, ctx 4240, W8 just-in-time (--budget 0), pp4096 x3 then tg128
                          pp4096        tg128         weight read in generation
default                   ~53 t/s       6.92 tok/s    20.0 GB/s  (36 % of the measured 54.5)
ARC_BATCH=64              ~54 t/s       9.06 tok/s    26.2 GB/s  (48 %)
ARC_BATCH=64, repeated    ~54 t/s       8.53 tok/s    24.6 GB/s  (45 %)
```

- **`ARC_BATCH=64` pays on the iGPU too**, in generation only: 6.92 → 8.5-9.1 tok/s (+25-30 %, two runs), prompt
  processing within noise. The same split it shows on Windows discrete cards (CHANGELOG 2026-11-18), now measured
  on Xe-LP for the first time. Windows: `set ARC_BATCH=64` before `runz`.
- Prefill sits at ~0.5 TOPS of the 3.03 DP4A TOPS (17 %) — neither compute-bound nor bandwidth-bound — and
  generation at 45-48 % of the measured read rate with `ARC_BATCH`. There is headroom in these kernels on this
  class of GPU; the two levers visible from the profile are the resident W8 form (which is what does not fit) and
  whatever keeps prefill 17 % deep in the DP4a paper figure.

Reproduce from the package root (the kernels are opened relative to it), driver 32.0.101.7092:
`bin\runz.exe <model.gguf> --bench-pp 4096 --n 128 --prof --ctx 4096 --budget 0`.


## To try such a machine

1. Install the current Intel graphics driver ("Intel Arc & Iris Xe Graphics – Windows", the DCH package, supports
   these iGPUs), restart, and re-run `bin\clinfo.exe`: the two `-` lines above should read `yes`.
2. `bin\gpu_bench.exe` — DP4a and the memory bandwidth, with the paper figures beside them.
3. A model and the usual measure (CONTRIBUTING step 1): `bin\runz.exe <model.gguf> --bench-pp 4096 --n 128 --prof`.
   On a 16 GB Iris Xe machine, start small: see the next section.
4. Report on the Hardware results issue. Worth including: whether `ARC_BATCH` changes anything (it halves the
   kernel-queue waits on Windows discrete cards, CHANGELOG 2026-11-18; measured on the iGPU in the section above —
   it lifts generation ~25 %, prompt processing not at all).

## Memory: the 16 GB row of the catalog does not mean this machine

`global mem: 6.3 GiB | max alloc: 3.1 GiB` is what Windows leaves an iGPU on a 16 GB machine (WDDM: half of RAM,
less what the system holds; no BIOS UMA setting on this model; a current driver moves it to 6.9 / 3.5 GiB). The
"16 GB laptops" note on the 4B / 9B / E4B rows was written on a 32 GB Core Ultra laptop whose iGPU keeps ~18 GiB.
On this machine the 3.0 GB of the 4B alone approaches the ceiling, so what fits at all, and at which context size,
is **open** — a first run should use a small
`--ctx` and say what it took. A model that reports "out of memory" there is the machine being 16 GB, not a bug.

## An idea, recorded but not built

An engine could run where the extension is missing by emulating the built-ins: four vector multiplies and adds per
`dot_4x8packed_*` is the same exact integer arithmetic, so the results are bit for bit by construction, and AGENTS.md
asks no KL check beyond that. Two unknowns: older compilers may or may not lower such a dot to the hardware dp4a they
were not asked for by name (if they do, the fallback costs nothing and runs at full speed; if not, prompts run on
several times the instructions of the DP4a path and generation, which is bound by memory, about the same), and it
touches the GEMM, decode and MoE kernels — nine files. Until someone measures, a current driver is the honest way to
run on these GPUs.
