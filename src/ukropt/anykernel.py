"""
ukropt-sweep's any-kernel mode: a built kernel - gemm, packm - called as it
is, through its own symbol, its parameters given from what it says of
itself: the loop's count (k, n - in vector lengths where its loop counts
them), each component's base and strides (bytes) from the family's layouts
('m:c', 'n:s', 'k:p': the first index contiguous, each after it strided by
the extents before - packed tightly) and its sizes (m: MR or cdim, n: NR,
the loop's index: its count). Timed at loop counts - a line fitted, as for
gemm's k - or at working sets: the loop count whose components fill a
level's bytes (L1=32K,L2=1M,L3=16M,MEM=1G), its rate in bytes a cycle.

Each component's buffers take its own data type's element size: mixed
precision's A and B are narrow and the accumulator and C wide, so a stride
in elements is multiplied by that component's size, not one WT's.
"""
import copy
import statistics

from ukrgen.injectors.blis.families import configuration, build_gemm, build_packm, key_params
from ukrgen.injectors.blis.cgen import asm_source, asm_symbol, vl_helpers, c_expr
from ukrgen.flow.isa_map import make_generator

CTYPE = {"FP64": "double", "FP32": "float", "FP16": "_Float16"}
ESIZE = {"FP64": 8, "FP32": 4, "FP16": 2}


def ctype_of(esize: int) -> str:
    """The C type an element size is: half, single or double precision"""
    try:
        return {2: "_Float16", 4: "float", 8: "double"}[esize]
    except KeyError:
        raise ValueError(f"no C type for an element size of {esize} bytes") from None


ANY_DRIVER = r"""
#ifndef UKRSWEEP_PROLOGUE
#define UKRSWEEP_PROLOGUE(argc, argv) ((void)0)
#endif
typedef void (*callf)(dim_t, char**);
typedef size_t (*footf)(dim_t);
typedef size_t (*countf)(int, dim_t);
typedef size_t (*esizef)(int);
static double bytes_of(const char* s)
{
    char* end; double v = strtod(s, &end);
    if (*end == 'K' || *end == 'k') v *= 1024.0;
    else if (*end == 'M' || *end == 'm') v *= 1024.0 * 1024.0;
    else if (*end == 'G' || *end == 'g') v *= 1024.0 * 1024.0 * 1024.0;
    return v;
}
/* a buffer's elements take its own type's size: 1.0 in half, single or double
   precision - a value that keeps products normal, whatever the kernel does */
static void fill_ones(char* p, size_t bytes, size_t esize)
{
    uint64_t pat = 2 == esize ? 0x3C00ull : (4 == esize ? 0x3F800000ull : 0x3FF0000000000000ull);
    for (size_t at = 0; at + esize <= bytes; at += esize) memcpy(p + at, &pat, esize);
}
static double best_any(callf f, dim_t L, char** bufs, int reps, int iters)
{
    double t = 1e300;
    for (int r = 0; r < reps; ++r) {
#ifdef USE_PCLIB
        pc_tic();
        for (int i = 0; i < iters; ++i) f(L, bufs);
        double d = (double)pc_toc() / iters;
#else
        double t0 = now();
        for (int i = 0; i < iters; ++i) f(L, bufs);
        double d = (now() - t0) / iters;
#endif
        if (d < t) t = d;
    }
    return t;
}
/* --k1-tcm: every component buffer comes out of the K1's scratchpad instead of the cache
   hierarchy. 512 KiB, 128-bit per-core ports, reachable ONLY from cores 0-3. The budget is checked
   here so a run whose parameters need more TCM than exists fails loudly (exit 2) rather than
   silently measuring something else; /dev/tcm must be readable (0600 root by default). */
#ifdef UKROPT_K1_TCM
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#define K1_TCM_BYTES 524288u
static unsigned char* g_tcm_base;
static size_t g_tcm_used, g_tcm_size;
/* map only the whole 128 KiB blocks the masked buffers need - see sweep.py's note: mapping all four
   blocks for a few KB hands remap_pfn_range extra paddr ranges, and the driver's merge path can
   leave a stale one, which a touch escalates into a bus error. */
static void buf_reserve(size_t need)
{
    if (need == 0 || g_tcm_base) return;
    if (need > K1_TCM_BYTES) {
        fprintf(stderr, "ukropt --k1-tcm: %zu B of TCM buffers needed, %u B exists "
                        "- reduce k or the component list\n", need, K1_TCM_BYTES);
        exit(2);
    }
    size_t want = (need + 131071) / 131072 * 131072;
    int fd = open("/dev/tcm", O_RDWR|O_SYNC);
    if (fd < 0) { perror("ukropt --k1-tcm: open /dev/tcm (needs read access)"); exit(3); }
    g_tcm_base = mmap(NULL, want, PROT_READ|PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (g_tcm_base == MAP_FAILED) { perror("ukropt --k1-tcm: mmap /dev/tcm"); exit(3); }
    g_tcm_size = want; g_tcm_used = 0;
}
static void* buf_alloc(int idx, size_t bytes)
{
    if (!(UKROPT_K1_TCM_MASK < 0 || ((UKROPT_K1_TCM_MASK >> idx) & 1)))
        return aligned_alloc(256, (bytes + 255) / 256 * 256);
    size_t sz = (bytes + 63) / 64 * 64;
    if (!g_tcm_base) { fprintf(stderr, "ukropt: buf_reserve() must precede buf_alloc()\n"); exit(5); }
    if (g_tcm_used + sz > g_tcm_size) {
        fprintf(stderr, "ukropt --k1-tcm: %zu B of TCM buffers needed, %zu B mapped\n",
                g_tcm_used + sz, g_tcm_size);
        exit(2);
    }
    void* p = g_tcm_base + g_tcm_used;
    g_tcm_used += sz;
    return p;
}
#else
static void* buf_alloc(int idx, size_t bytes) { (void)idx; return aligned_alloc(256, bytes); }
#endif
/* a variant at each request: a loop count, or NAME=BYTES - the count whose
   working set fills them; buffers for the largest. The counts and the work
   are bytes, each buffer's elements its own type's. */
static void measure(int v, int o, callf f, footf foot, countf count, esizef esize,
                    int nbufs, int nreq, char** req, int reps)
{
    dim_t Ls[64]; int named[64]; int n = 0; dim_t Lmax = 1;
    size_t f0 = foot(0), step = foot(1) - foot(0);
    for (int r = 0; r < nreq && n < 64; ++r) {
        const char* eq = strchr(req[r], '=');
        named[n] = eq != NULL;
        if (eq) { double b = bytes_of(eq + 1); Ls[n] = (step && b > (double)f0) ? (dim_t)((b - (double)f0) / (double)step) : 1; }
        else Ls[n] = atol(req[r]);
        if (Ls[n] < 1) Ls[n] = 1;
        if (Ls[n] > Lmax) Lmax = Ls[n];
        ++n;
    }
    char* bufs[16];
#ifdef UKROPT_K1_TCM
    {
        size_t need = 0;
        for (int j = 0; j < nbufs && j < 16; ++j) {
            size_t bytes = count(j, Lmax) + 64 * esize(j);
            if (UKROPT_K1_TCM_MASK < 0 || ((UKROPT_K1_TCM_MASK >> j) & 1))
                need += (bytes + 63) / 64 * 64;
        }
        buf_reserve(need);
    }
#endif
    for (int j = 0; j < nbufs && j < 16; ++j) {
        size_t bytes = count(j, Lmax) + 64 * esize(j);
        bufs[j] = buf_alloc(j, bytes);
        fill_ones(bufs[j], bytes, esize(j));
    }
    for (int r = 0; r < n; ++r) {
        size_t bytes = foot(Ls[r]);
        /* a level's call may move a gigabyte: fewer of them; loop counts as
           given, every one with ITERS calls (a line fitted through them) */
        double scaled = (double)ITERS * 32768.0 / (double)(bytes ? bytes : 1);
        int iters = !named[r] || scaled >= ITERS ? ITERS : (scaled < 1 ? 1 : (int)scaled);
        double t = best_any(f, Ls[r], bufs, reps, iters);
        if (named[r])
            printf("level %d %d %.*s %ld %.2f %zu\n", v, o, (int)(strchr(req[r], '=') - req[r]), req[r],
                   (long)Ls[r], t, bytes);
        else
            printf("variant %d %d %ld %.2f\n", v, o, (long)Ls[r], t);
    }
    fflush(stdout);
}
int main(int argc, char** argv)
{
    UKRSWEEP_PROLOGUE(argc, argv);
    const char *cpu = getenv("UKRSWEEP_CPU");
    if (cpu && *cpu) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(atoi(cpu), &set);
        if (sched_setaffinity(0, sizeof set, &set))
            perror("sched_setaffinity");
    }
#ifdef USE_PCLIB
#define OPEN_COUNTER() pc_init(PC_EVENT)
    printf("# unit %s\n", PC_EVENT);
#else
#define OPEN_COUNTER() counter_open()
    counter_open();
    if (cycles_fd >= 0) { printf("# unit cycles\n"); close(cycles_fd); cycles_fd = -1; }
    else printf("# unit ns\n");
#endif
    fflush(stdout);
VARIANTS
    return 0;
}
"""


def layouts_of(params: dict) -> dict:
    """every component's layout: X-layout ['n:c', 'm:s'] - [('n', 'c'), ('m', 's')]"""
    return {key[:-len("-layout")]: [tuple(entry.split(":")) for entry in value]
            for key, value in params.items() if key.endswith("-layout") and value}


def kernel_c(info: dict, sym: str) -> dict:
    """
    A kernel's C: its declaration, a call taking the loop's count and the
    components' buffers, each buffer's bytes and element size for a count, its
    working set's bytes - from its parameters, layouts, sizes and the element
    size of each component (mixed precision's A and B narrow, C wide)

    :param info: params, layouts, mr/nr, the loop's unit, the components'
                 element sizes (esize) and the element size a VL counts in per
                 index (vesize)
    :param sym: the kernel's symbol as this copy is called
    """
    esize = info["esize"]
    vl_fn = info["vl_fn"]

    def vl(index) -> int:
        """the element size a 'VL' in an extent of this index counts in"""
        return info.get("vesize", {}).get(index) or esize.get("C") or min(esize.values())

    def expr(text, index) -> str:
        text = str(text).replace(" ", "")
        if "VL" not in text:
            return text
        return text.replace("VL", f"{vl_fn}( {vl(index)} )")

    layouts = info["layouts"]
    loops = [p for p in info["params"] if "(" not in p]
    if 1 != len(loops):
        raise ValueError(f"{sym}: not one loop count among {info['params']}")
    loop = loops[0]
    unit = expr("VL", loop) if "VL" == info["loop_unit"] else "1"
    extent = {loop: f"((dim_t)L * {unit})"}
    for index, size in (("m", info["mr"]), ("n", info["nr"])):
        if index != loop:
            extent[index] = f"((dim_t)({expr(size, index)}))"
    comps = [c for c in layouts if f"base({c})" in info["params"]]

    def along(index):
        if index not in extent:
            raise ValueError(f"{sym}: no extent for index {index} (m, n and the loop's are known)")
        return extent[index]

    def count(c):
        return " * ".join(along(i) for i, _ in layouts[c])

    def stride(c, index):
        before = []
        for i, _ in layouts[c]:
            if i == index:
                return " * ".join(before) or "1"
            before.append(along(i))
        raise ValueError(f"{sym}: {c} has no index {index}")

    # the scalars (alpha, beta): one value of their own type, where the kernel
    # takes one that isn't a packed component
    scalars = [p[5:-1] for p in info["params"] if p.startswith("base(") and p[5:-1] not in comps]
    ones = "".join(f"static {ctype_of(esize.get(c, esize.get('C', 4)))} one_{sym}_{c} = 1;\n"
                   for c in scalars)

    types, args = [], []
    for p in info["params"]:
        if p == loop:
            types.append("dim_t")
            args.append("L")
        elif p.startswith("base("):
            c = p[5:-1]
            types.append("void*")
            args.append(f"bufs[{comps.index(c)}]" if c in comps else f"(void*)&one_{sym}_{c}")
        elif p.startswith("stride("):
            c, index = p[7:-1].split(",")
            types.append("inc_t")
            args.append(f"(inc_t)({stride(c, index)}) * (inc_t){esize[c]}")
        else:
            raise ValueError(f"{sym}: no argument for its parameter {p}")
    # each buffer: its bytes for a count, and the size its elements take
    counts = [f"(size_t)({count(c)}) * {esize[c]}" for c in comps]
    cases = " ".join(f"case {j}: return {n};" for j, n in enumerate(counts))
    esizes = " ".join(f"case {j}: return {esize[c]};" for j, c in enumerate(comps))
    return {"decl": ones + f"void {sym}( {', '.join(types)} );\n",
            "funcs": f"static void call_{sym}( dim_t L, char** bufs ) {{ {sym}( {', '.join(args)} ); }}\n"
                     f"static size_t foot_{sym}( dim_t L ) {{ return ({' + '.join(counts) or '0'}); }}\n"
                     f"static size_t count_{sym}( int j, dim_t L ) {{ switch (j) {{ {cases} }} return 0; }}\n"
                     f"static size_t esize_{sym}( int j ) {{ switch (j) {{ {esizes} }} return 1; }}\n",
            "nbufs": len(comps), "loop": loop}


def apply_settings(kind: str, params: dict, settings: dict):
    """a family key maps to its flow parameter, anything else is one; null removes it"""
    for key, value in settings.items():
        mapped = key_params(kind, {key: value if value is not None else "x"})
        names = list(mapped) or [key]
        if value is None:
            for name in names:
                params.pop(name, None)
        elif mapped:
            params.update(mapped)
        else:
            params[key] = value


def build_any_variant(job):
    """
    One variant of any kind, in a worker process: its assembly, vector-length
    helpers and what kernel_c needs (picklable), or why it didn't build
    """
    i, settings, config, kind, dtype, family_name, case, size = job
    cfg = configuration.from_files({(kind, dtype): config})
    base = next(f for f in cfg.families if f.name == family_name)
    fam = copy.deepcopy(base)
    fam.name = f"{base.name}{i}"
    try:
        if "gemm" == kind:
            m, n = size
            fam.sizes = {"m": [m], "n": [n]}
            apply_settings(kind, fam.params, settings)
            ok, skipped = build_gemm(cfg.isa, cfg.name, fam)
            params = fam.params
        else:
            m = size[0]
            chosen = [c for c in fam.cases if c[0] == case and m in c[1]]
            if not chosen:
                return {"i": i, "settings": settings, "error": f"no {case} case of {m} rows in {family_name}"}
            kind_, _, cparams = chosen[0]
            cparams = dict(cparams)
            apply_settings(kind, cparams, settings)
            fam.cases = [(kind_, [m], cparams)]
            ok, skipped = build_packm(cfg.isa, cfg.name, fam)
            params = dict(fam.params, **cparams)
    except Exception as err:            # a variant's failure is its own
        return {"i": i, "settings": settings, "error": str(err)[:200]}
    if not ok:
        return {"i": i, "settings": settings, "error": str(skipped[0][2])[:200]}
    k = ok[0]
    # one data type for every component: this path's kernels are a family's,
    # whose data type is the configuration's (a mixed one goes through the flow)
    esize = {c: ESIZE[dtype] for c in set(layouts_of(params)) | {"C", "AB", "alpha", "beta"}}
    return {"i": i, "settings": settings, "asm": asm_source(k), "symbol": k.symbol, "asm_symbol": asm_symbol(k),
            "helpers": vl_helpers([k], make_generator(cfg.isa)),
            "info": {"params": list(k.params), "mr": k.mr, "nr": k.nr, "vl_fn": k.vl_fn,
                     "loop_unit": k.loop_unit, "layouts": layouts_of(params),
                     "esize": esize, "vesize": {"m": ESIZE[dtype], "n": ESIZE[dtype], "k": ESIZE[dtype]}}}


def any_driver(built: list, offsets: list, reps: int) -> tuple[str, str, list]:
    """
    The benchmark's declarations and functions (before the driver), its
    VARIANTS (a child each) and the assembly sources' renamings: (head,
    variants, [(variant, offset, symbol)])
    """
    head, calls, placed = [], [], []
    for r in built:
        for o in offsets:
            # the copy's symbols: the kernel's renamed, and the one its
            # assembly defines (its own, or _asm after it)
            sym = f"{r['symbol']}_a{o}"
            c = kernel_c(r["info"], r["asm_symbol"].replace(r["symbol"], sym))
            head.append(c["decl"] + c["funcs"])
            placed.append((r, o, sym))
            fn = r["asm_symbol"].replace(r["symbol"], sym)
            calls.append(f'    {{ pid_t p = fork(); if (0 == p) {{ OPEN_COUNTER(); measure({r["i"]}, {o}, '
                         f'call_{fn}, foot_{fn}, count_{fn}, esize_{fn}, {c["nbufs"]}, argc - 1, argv + 1, {reps}); '
                         f'_exit(0); }} int st = 0; waitpid(p, &st, 0); if (!WIFEXITED(st) || WEXITSTATUS(st)) '
                         f'{{ printf("crashed {r["i"]} {o} %d\\n", WIFSIGNALED(st) ? WTERMSIG(st) : '
                         f'WEXITSTATUS(st)); fflush(stdout); }} }}')
    return "".join(head), "\n".join(calls), placed


def report_levels(runs: dict, settings: dict, unit: str):
    """
    Per variant and level: the loop count, the time a loop step and the
    bytes a unit of time - each the fastest placement, the median of runs -
    ranked by the first level's time a step
    """
    import re
    per = {}
    for cpu, text in runs.items():
        for i, o, name, L, t, nbytes in re.findall(r"level (\d+) (\d+) (\S+) (\d+) ([-\d.]+) (\d+)", text):
            per.setdefault((int(i), name), {}).setdefault(int(o), []).append((int(L), float(t), int(nbytes)))
    if not per:
        raise SystemExit("the benchmark printed no level")
    names = list(dict.fromkeys(name for _, name in per))
    table = {}
    for (i, name), by_offset in per.items():
        best = min((statistics.median(t for _, t, _ in pts), pts[0][0], pts[0][2])
                   for pts in by_offset.values())
        table.setdefault(i, {})[name] = best
    first = names[0]
    rows = sorted(table, key=lambda i: table[i][first][0] / max(1, table[i][first][1])
                  if first in table[i] else float("inf"))
    per = "cycle" if "cycles" == unit else unit
    print(f"{unit} a loop step and bytes a {per}, per level "
          f"({', '.join(names)}) | settings")
    for i in rows:
        cols = []
        for name in names:
            if name not in table[i]:
                cols.append(f"{name}: -")
                continue
            t, L, nbytes = table[i][name]
            cols.append(f"{name}: {t / L:8.2f} ({L}) {nbytes / t:7.2f} B")
        print(f"{' | '.join(cols)} | {settings[i]}")
    return rows
