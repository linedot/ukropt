# ukropt

Scripts for tuning [ukrgen](https://github.com/FZJ-JSC/jukefa-ukrgen)'s
settings by measuring the microkernels it generates. ukrgen's settings
(issue model, distances, buckets, order, unroll, registers, ...) model a core
only roughly; these scripts measure what they produce instead.

## Installing

ukropt uses ukrgen and asmgen as installed in the current environment - they
are not declared as dependencies (PyPI's `asmgen` is an unrelated package):

    pip install -e /path/to/asmgen
    pip install -e /path/to/jukefa-ukrgen
    pip install -e /path/to/ukropt

## ukropt-sweep - a family's settings searched over a grid

Each combination of a grid's values (every one, or `--sample N`) builds a
kernel of one family and size with blisgen's family builder; all variants go
into one benchmark binary, which times each through its BLIS wrapper with A
and B packed in L1 at several values of k (`--k 16,32,48,64,80`, a
least-squares line through them): cycles per k step, cycles per call outside
the loop, the worst residual (a bent line says the panels left L1). The
variants are ranked and the best printed as YAML for the family file.

    ukropt-sweep ukrconfig/rvv/fma_vf/dgemm.yaml --family vm --size 2x14 \
        --grid examples/grid-k1-vm.yaml --sample 40 \
        --remote k1:/tmp --cc riscv64-linux-gnu-gcc \
        --cflags "-O2 -march=rv64gcv -static"

The grid (YAML) maps family keys or flow parameters to lists of values;
`null` removes the option:

    sched-cycle-slots: ["2:vl|vs|vf,sl,i", "2:vf,vl|vs|vf,sl,sl,i;vf-sl"]
    schedule: [["RAW:data::::13"], ["RAW:data:freg:::6", "RAW:data:vreg:::12"]]
    buckets: [null, "vf:3", "vf:5"]
    order: [null, knm]
    unroll: [2, 4]

A kernel of mixed data types - A and B narrow, the accumulator and C wide -
is not a family's: a BLIS configuration's data type is one for every
component. `--flow` takes a fixture of ukrgen's flow parameters instead
(`isa`, and `params` as the stages take them), builds each variant with
`run_flow` and sizes each component's buffers by its own element type. There
is no BLIS wrapper, so `--family`, `--case` and `--dt` don't apply, and the
grid is of flow parameters; the timing is any-kernel mode's (`--loop`,
`--levels`):

    ukropt-sweep examples/gemm-mixedp.yaml --flow --size 4x1 \
        --grid examples/grid-mixedp.yaml \
        --cc riscv64-linux-gnu-gcc --cflags "-O2 -march=rv64gcv_zvfh -static" \
        --runner "qemu-riscv64-static -cpu rv64,v=true,vlen=256,elen=64,zvfh=true"

Options:

- `-j N` - variants generated in parallel (all cores by default).
- `--align 0,4,8,12,16,32` - each variant built at each byte offset from a
  64-byte boundary; its best and worst reported. A difference between
  variants smaller than their own spread is placement, not settings.
- `--remote HOST:DIR` - generate and cross-compile here, copy the one binary
  there (scp), run it (ssh), rank here. With a cross compiler, `-static`
  saves a sysroot.
- `--build-only` - build the binary and stop; run `bench k1 k2 ...` on the
  target yourself (`variants.yaml` maps variant numbers to settings).
- `--perf-lib DIR` - count with
  [performance_counters](https://github.com/linedot/performance_counters)
  (`--perf-backend perf|papi|m1|simple`, `--event`, `--cxx`) instead of the
  built-in perf_event_open timer (wall-clock where counters aren't there).

- `--cpu N` or `--cpu 1,5` - measure on those cores: the benchmark pins
  itself (sched_setaffinity, inherited by the variants' processes), once
  per core. On the K1 the two clusters differ by a few cycles a k step, in
  either direction depending on the kernel.
- `--rank mean|max|min|N` - with several cores, rank by the mean (the
  default), the worst core (`max`: a kernel good everywhere), the best, or
  one core; the table has a column per core.
- `--use-prologue NAME` - prepare the core before anything else runs:
  `src/ukropt/prologues/NAME.h`, or a header's path. A prologue defines
  `UKRSWEEP_PROLOGUE(argc, argv)`, which the benchmark's main runs first.
  `k3_ai`: the SpacemiT K3's AI cores (8-15) - the benchmark registers its
  PID with `/proc/set_ai_thread` and re-executes itself, so nothing has
  used the vector unit before (as https://github.com/brucehoult/k3_ai does);
  then `--cpu 8` and on.
- `--measurements N` (default 20; formerly `--reps`) - timed measurements
  per variant and k in one run, the fastest kept.
- `--iterations N` (default 64) - kernel calls back to back in one
  measurement.
- `--runs N` (default 1; formerly `--repeat`) - the whole benchmark run N
  times, each point the median of the runs' fastest.
- `--max-residual P` (default 2) - fits whose worst residual exceeds P
  percent are marked `?` and not chosen best: their points aren't a line.

Each variant runs in a child process of its own: one that crashes is
reported (variant, offset, signal) and the others still run.

The BLIS declarations the wrappers compile against come from ukrgen where it
ships them, else from the copy in `src/ukropt/data/blis_stub.h`.

### What each kind of instruction costs: ablation

With ukrgen's hooks (its patch 0155: scripts run around the flow's stages),
`hooks` is a grid key like any other. `examples/grid-ablate.yaml` builds a
kernel as is and without its vector loads, its scalar loads, its address
arithmetic, or several - ukrgen's `examples/hooks/ablate.py` taking them out
of the k loop. The kernels compute nonsense; their cycles show what each kind
costs. Run it from the ukrgen checkout, where the hooks' paths are:

```
ukropt-sweep ukrconfig/rvv/fma_vf/dgemm.yaml --family vm --size 2x14 \
    --grid ../ukropt/examples/grid-ablate.yaml --cpu 2,6 --runs 5 ...
```

## ukropt-pairs - how a core executes instruction mixes

Microbenchmarks generated through asmgen: an experiment is written once, in
ISA-neutral roles, and runs on every ISA asmgen has (RVV, NEON, SVE, AVX2,
AVX-512, ...). The built-in experiments measure FMA throughput by the number
of vector sources, FMA latency (dependency chains), and FMAs mixed with
scalar loads, vector loads and integer adds at several ratios, and vector
loads close to their readers (RAW) or to the reads they overwrite (WAR):

```
ukropt-pairs rvv --cc riscv64-linux-gnu-gcc --cflags "-O2 -march=rv64gcv -static" \
    --remote host:/tmp --cpu 8,11 --use-prologue k3_ai
ukropt-pairs avx512 --only "fma*,chain-*"          # native
ukropt-pairs neon --list                           # the experiments
```

It reports per experiment the cycles per loop iteration on each core, cycles
per FMA and instructions per cycle. `--show-asm` prints each loop.

Experiments of your own go in a YAML file (`--experiments`); see
`examples/pairs-gemm-mixes.yaml`, the instruction mixes of GEMM microkernels
without dependences - a kernel's cycles per k step against its mix's:

```yaml
mix-2vx14:
  about: "28 FMAs, 14 scalar loads, 2 vector loads"
  repeat: 14                       # the body expanded for i = 0..13
  body:
    - "fma c{(2*i)%C} a0 s{i%S}"   # C += A * S, S a scalar operand
    - "fma c{(2*i+1)%C} a1 s{i%S}"
    - "sload t{i%T} {8*i}"         # a scalar loaded, OFFSET bytes in
    - {op: "vload v{i%2}", every: 7}   # only where i % 7 == 6
```

The roles: `fma C A S` (RVV vfmacc.vf, NEON/SVE fmla by element; x86 has no
scalar form, S is a vector there), `vfma C A B`, `vload V`, `sload S OFFSET`,
`iadd G IMM`. Register names give their class: `c` accumulators, `a b`
vector sources, `v` vector load targets, `s t` scalar operands, `g` general
registers; each name is a register of its own, allocated through asmgen. An
experiment needing more registers than the ISA has is reported. `{...}` is
an expression of `i` and of `C S T`, the accumulators and scalar operands
there is room for (16, 8, 4 with 32 vector registers; 8, 4, 2 with 16).

Loads can go through pointers instead of the buffer's start (2 MB):
`vload V P`, `sload S OFFSET P`, with `p` registers set before the loop to
the buffer plus `pointers: {p0: OFFSET}` and moved with `iadd`. `when:` places
an entry by an expression of `i` (`{op: "vload v0 p0", when: "i%14 == 6"}`),
and `{VB}` is a vector's bytes - fixed on NEON and x86, `--vector-bytes` on
RVV and SVE. `examples/pairs-memory.yaml` uses them: where scalar loads with
large offsets cost, and whether streaming through A and B, or switching
between them, costs what the mixes don't show.

Where code lies can matter: `--loop-offset 0,4,8,12` builds each experiment
once per offset, its loop's head that many bytes past a 64-byte boundary
(padded with nops written as their encodings, run once). Two instructions
that issue together only from one aligned 8 or 16 bytes show it;
`examples/pairs-fetch.yaml` has pairs of an FMA and another instruction, in
both orders. On RISC-V, `-march=rv64gv` keeps every instruction 4 bytes (the
loop's counter would be a 2-byte `c.addi` with the C extension); offsets of 2
mod 4 need the C extension's 2-byte nops.

Each loop runs n and 2n iterations; the difference per iteration counts, the
call's cost gone. The building, running and counting options are
ukropt-sweep's (`--cpu`, `--runs`, `--use-prologue`, `--remote`,
`--perf-lib`), shared through `ukropt/harness.py`.

## ukropt-fmaload - FMA throughput with loads among the FMAs

FLOP per cycle at FMA-to-load ratios, by data type and FMA form: the
measurement behind the FMA throughput table of our paper, built on
ukropt-pairs.

```
ukropt-fmaload rvv --ratios 0,1,4,14,26 --dt FP64,FP32,FP16 --form vf,vv \
    --cpu 8,9 --use-prologue k3_ai --remote host:/tmp \
    --cc riscv64-linux-gnu-gcc --cflags "-O2 -march=rv64gcv -static"
```

A loop's body updates N accumulators (`--accumulators`, by default as many
as the registers allow), each once per N FMAs, with a vector load after
every R-th FMA - counted across the loop's edge too: the body is lcm(N, R)
FMAs long, so the loads are exactly R FMAs apart everywhere. (The paper's
tool counted within one body of N FMAs: with N = 26, ratio 14 put one load in
it, as ratio 26 did - the two columns measured the same thing.) Ratio 0 is
the baseline, FMAs only. The loads go round-robin into `--load-regs`
registers no FMA reads, from a 4096-aligned buffer of the type's 1.0; FLOP
per cycle uses the vector length the core reports at run time. Each timing
runs at least `--min-fmas` FMAs, short bodies more iterations. On RVV, FP16
adds `_zfh_zvfh` to `-march` and turns asmgen's `ZVFH` on; `--isa-param`
sets a generator's parameters (RVV's `LMUL=2`) - in ukropt-pairs too.
