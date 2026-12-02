"""ukropt-sweep's parts that need no hardware"""

import subprocess
import sys
import unittest

from ukropt.sweep import blis_stub, combinations
from ukropt.anykernel import kernel_c


class test_sweep(unittest.TestCase):

    def test_combinations(self):
        grid = {"a": [1, 2], "b": ["x", None, "y"]}
        every = combinations(grid, None, 1)
        self.assertEqual(6, len(every))
        self.assertIn({"a": 2, "b": None}, every)
        # a sample: that many, reproducibly
        self.assertEqual(combinations(grid, 3, 7), combinations(grid, 3, 7))
        self.assertEqual(3, len(combinations(grid, 3, 7)))

    def test_stub(self):
        self.assertIn("dim_t", blis_stub())


class test_kernel_c(unittest.TestCase):
    """
    A kernel's C: each component's strides and buffers in its own element size
    - mixed precision's A and B narrow, the accumulator and C wide - and the
    VL an extent counts in that of the component whose vector runs along it
    """
    info = {"params": ["k", "base(A)", "base(B)", "base(C)", "base(alpha)", "base(beta)",
                       "stride(C,m)", "stride(C,n)"],
            "mr": "4", "nr": "VL", "vl_fn": "ukrgen_vl", "loop_unit": "1",
            "layouts": {"A": [("m", "c"), ("k", "p")], "B": [("n", "c"), ("k", "p")],
                        "C": [("m", "s"), ("n", "s")]},
            "esize": {"A": 2, "B": 2, "AB": 4, "C": 4, "alpha": 4, "beta": 4},
            "vesize": {"n": 2}}

    def test_mixed_strides(self):
        c = kernel_c(self.info, "ukr")
        # C's strides: one element (m) and four (n), in single precision
        self.assertIn("(inc_t)(1) * (inc_t)4", c["funcs"])
        self.assertIn("(inc_t)(((dim_t)(4))) * (inc_t)4", c["funcs"])
        # the scalars take their own type, not one WT
        self.assertIn("static float one_ukr_alpha = 1;", c["decl"])
        self.assertNotIn("WT", c["decl"] + c["funcs"])

    def test_mixed_sizes(self):
        c = kernel_c(self.info, "ukr")
        # A: mr 4 elements a k, at 2 bytes; B: VL of half; C: the tile, single
        self.assertIn("case 0: return (size_t)(((dim_t)(4)) * ((dim_t)L * 1)) * 2;", c["funcs"])
        self.assertIn("ukrgen_vl( 2 )", c["funcs"])
        self.assertIn("case 1: return 2; case 2: return 4;", c["funcs"])
        self.assertEqual(3, c["nbufs"])

    def test_one_type(self):
        # one data type throughout: every stride and buffer in it
        info = dict(self.info, esize={"A": 8, "B": 8, "AB": 8, "C": 8, "alpha": 8, "beta": 8},
                    vesize={})
        c = kernel_c(info, "ukr")
        self.assertIn("(inc_t)(1) * (inc_t)8", c["funcs"])
        self.assertIn("ukrgen_vl( 8 )", c["funcs"])
        self.assertIn("case 1: return 8; case 2: return 8;", c["funcs"])


class test_options(unittest.TestCase):
    """
    An option a mode doesn't use, or two that don't go together: the sweep
    stops and says why, before reading the family file - the modes and
    their options in its help
    """
    def last(self, *args):
        r = subprocess.run([sys.executable, "-m", "ukropt.sweep", *args, "--out", "/nonexistent"],
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(0, r.returncode)
        return (r.stderr or r.stdout).strip().splitlines()[-1]

    def test_refused(self):
        for args, said in (
                (["x/dgemm.yaml", "--family", "f", "--size", "1x4", "--levels", "L1=8K"],
                 "--levels: not in gemm mode"),
                (["x/dpackm.yaml", "--family", "f", "--size", "4", "--levels", "L1=8K", "--loop", "64"],
                 "--levels or --loop"),
                (["x/dpackm.yaml", "--family", "f", "--blis", "cdim=4", "--size", "4"], "--size: not in blis mode"),
                (["x/dpackm.yaml", "--family", "f", "--blis", "cdim=4", "--k", "64"], "--k: not in blis mode"),
                (["x/dpackm.yaml", "--family", "f", "--blis", "cdim=4", "--cpu", "1,2"], "--cpu: --blis"),
                (["x/dgemm.yaml", "--family", "f", "--size", "1x4", "--any", "--case", "vec"],
                 "--case: a gemm family has no cases"),
                (["x/dpackm.yaml", "--family", "f", "--size", "4", "--levels", "L1=8K", "--rank", "max"],
                 "with --levels no line is fitted"),
                (["x/dgemm.yaml", "--family", "f", "--size", "1x4", "--event", "X"], "with --perf-lib")):
            with self.subTest(said=said):
                self.assertIn(said, self.last(*args))

    def test_help(self):
        r = subprocess.run([sys.executable, "-m", "ukropt.sweep", "--help"], capture_output=True, text=True,
                           timeout=120)
        self.assertIn("options by mode - gemm | any-kernel | BLIS-like", r.stdout)



if __name__ == "__main__":
    unittest.main()
