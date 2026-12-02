"""
ukropt-sweep's flow mode: a kernel ukrgen's flow builds from the parameters a
fixture names - isa, and `params` as the stages take them - rather than from a
BLIS configuration, whose family has one data type for every component.

A mixed-precision kernel is A and B narrow with the accumulator and C wide
(a widening FMA in the loop, the epilogue in C's type), which no family file
can say: its data type is one for every component. Here each component names
its own (A-data-type, B-data-type, AB-data-type, C-data-type), and the
kernel's buffers take each component's element size - a stride in elements
multiplied by its own size, not one WT's.

The fixture (YAML):

    isa: rvv
    params:
      ukr: gemm
      rvv-ZVFH: '1'
      tileop-preset: gemm_fma_vf_widen
      tileop-vectorize: n
      A-data-type: HALF
      B-data-type: HALF
      AB-data-type: SINGLE
      C-data-type: SINGLE
      A-layout: ['m:c', 'k:p']
      B-layout: ['n:c', 'k:p']

`m` and `n` are --size's; a `symbol:` is ignored (each variant is ukrN).
"""
import yaml

from asmgen.registers import adt_size
from ukrgen.injectors.blis.families import extent_of, run_flow
from ukrgen.injectors.blis.cgen import vl_helper
from ukrgen.flow.isa_map import make_generator

from ukropt.anykernel import apply_settings, layouts_of


def load_fixture(path: str) -> dict:
    """A flow fixture: isa and params, and its own symbol if it names one"""
    with open(path) as f:
        spec = yaml.safe_load(f) or {}
    for key in ("isa", "params"):
        if key not in spec:
            raise ValueError(f"{path}: a flow fixture needs {key} (isa, params as the flow takes them)")
    return spec


def component_types(ctx) -> dict:
    """
    Each component's element size in bytes, from the types the flow gave it:
    mixed precision's A and B 2, the accumulator and C 4
    """
    return {name: adt_size(dt) for name, dt in ctx.component_dts.items()}


def vector_sizes(ctx, esize: dict) -> dict:
    """
    The element size a 'VL' in an index's extent counts in: the type of the
    component whose vector runs along that index - the narrow one, where a
    widened accumulator is a group of it (mixed precision's n: B's half, not
    C's single)
    """
    program = ctx.programs[0]
    groups = getattr(program, "groups", {}) or {}
    out = {}
    for comp, index in (getattr(program, "vector_indices", {}) or {}).items():
        if not index or comp not in esize:
            continue
        if comp in groups:
            continue                        # a widened group's VL is its narrow parts'
        out[index] = min(out.get(index, esize[comp]), esize[comp])
    return out


def build_flow_variant(job):
    """
    One variant, in a worker process: the flow with the fixture's parameters
    and the combination's over them, the kernel's assembly, vector-length
    helper and what kernel_c needs (picklable) - or why it didn't build
    """
    i, settings, path, m, n = job
    try:
        spec = load_fixture(path)
        params = dict(spec["params"], **{"isa": spec["isa"], "m": str(m), "n": str(n)})
        apply_settings("gemm", params, settings)
        if "C-layout" not in params and params.get("C-storage"):
            # the storages are branches of one kernel: its C-layout the last's,
            # the default's (the storage stage's LAYOUTS)
            from ukrgen.flow.stages.ukr.storage import LAYOUTS
            params["C-layout"] = list(LAYOUTS[params["C-storage"][-1]])
    except Exception as err:            # a variant's failure is its own
        return {"i": i, "settings": settings, "error": str(err)[:200]}
    symbol = f"ukr{i}"
    try:
        ctx, result = run_flow(params)
    except Exception as err:
        return {"i": i, "settings": settings, "error": str(err)[:200]}
    if not result.completed or not ctx.emitted:
        return {"i": i, "settings": settings,
                "error": "\n".join(result.output.splitlines()[:3])[:200] or "the flow didn't complete"}
    esize = component_types(ctx)
    return {"i": i, "settings": settings,
            "asm": "\n".join(ctx.emitted[0].function(symbol)) + "\n",
            "symbol": symbol, "asm_symbol": symbol,
            "helpers": vl_helper(make_generator(spec["isa"])),
            "info": {"params": list(ctx.emitted[0].params),
                     "mr": str(extent_of(ctx, "m")), "nr": str(extent_of(ctx, "n")),
                     "vl_fn": "ukrgen_vl",
                     "loop_unit": "VL" if "VL" in str(extent_of(ctx, "k")) else "1",
                     "layouts": layouts_of(params),
                     "esize": esize, "vesize": vector_sizes(ctx, esize)}}
