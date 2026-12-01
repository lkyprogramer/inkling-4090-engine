# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent

CARGO = """#!/usr/bin/env python3
import os
from pathlib import Path
import sys
layout = os.environ["FIXTURE_LAYOUT"]
out = Path(sys.argv[-1]) / "release/build" / layout / "out"
out.mkdir(parents=True)
for source in Path("crates/kernels-src/cu").glob("*.cu"):
    (out / (source.stem + ".fatbin")).touch()
"""

CUOBJDUMP = """#!/usr/bin/env python3
import os
from pathlib import Path
import sys
mode = os.environ["FIXTURE_MODE"]
module = Path(sys.argv[-1]).stem
if sys.argv[1] == "--list-elf":
    for arch in os.environ["ASTRAL_CUDA_ARCHS"].split(","):
        if mode != "missing-arch" or arch != "89" or module != "gemv":
            print(f"ELF file 1: fixture.sm_{arch}.cubin")
    sys.exit()
arch = sys.argv[3].removeprefix("sm_")
print("Fatbin elf code:")
print("================")
print("arch = sm_" + ("80" if mode == "wrong-arch-header" and module == "gemv" else arch))
functions = {
    "p0_basic": {"astral_rmsnorm_f32": ["SHFL.BFLY"], "astral_read_bw_f32x4": ["LDG.E.128"]},
    "gemv": {"astral_gemm_nvfp4_items": ["IDP.4A.S8.S8"], "astral_gemm_nvfp4_mma": ["IMMA.16816"]},
    "inkling": {"astral_ink_attn_split": ["SHFL.BFLY"], "astral_ink_attn_split_kv8": ["F2FP.F16.E4M3"]},
    "mxfp4": {"astral_gemv_mxfp4_f32_b1": ["LDG.E.128", "LDS.128"]},
    "mxfp4_mma": {
        "astral_gemm_mxfp4_mma_f32_w4u8t1024": ["HMMA.16816.F32"],
        "astral_gemm_mxfp4_mma_f16x_w4u8t1024": ["HMMA.16816.F32"],
        "astral_gemm_mxfp4_mma_f16x_w8u8t1024": ["HMMA.16816.F32", "LDGSTS.E.128"],
    },
}
for kernel, instructions in functions.get(module, {"unrelated": ["MOV"]}).items():
    selected = module == "gemv" and kernel == "astral_gemm_nvfp4_items"
    if selected and mode == "missing-symbol":
        kernel = "unrelated"
    print("        Function : " + kernel)
    for opcode in instructions:
        if selected and mode == "missing-opcode":
            print(f"        /* fake comment-only instruction {opcode} */")
            opcode = "MOV"
        print(f"        /*0000*/ @P0 {opcode} R1, R2 ; /* 0x0000000000000000 */")
if mode == "failed-disassembly" and module == "gemv":
    print("cuobjdump fatal: mocked failure after producing output", file=sys.stderr)
    sys.exit(42)
"""


class FatbinGateTest(unittest.TestCase):
    def run_gate(self, mode, archs="89", layout="astral-kernels-src/fixture"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ci").mkdir()
            for item in ("check_fatbin.sh", "sass_expectations.txt"):
                shutil.copy(HERE / item, root / "ci")
            source = root / "crates/kernels-src/cu"
            source.mkdir(parents=True)
            for item in (HERE.parent / "crates/kernels-src/cu").glob("*.cu"):
                (source / item.name).touch()
            for name, script in (("cargo", CARGO), ("cuobjdump", CUOBJDUMP)):
                command = root / name
                command.write_text(script)
                command.chmod(0o755)
            return subprocess.run(
                ["bash", str(root / "ci/check_fatbin.sh")],
                env={**os.environ, "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
                     "ASTRAL_CUDA_ARCHS": archs, "FIXTURE_MODE": mode, "FIXTURE_LAYOUT": layout},
                capture_output=True, text=True, check=False,
            )

    def test_accepts_scoped_opcodes_on_each_requested_architecture(self):
        for layout in ("astral-kernels-src-fixture", "astral-kernels-src/fixture"):
            with self.subTest(layout=layout):
                result = self.run_gate("valid", "80,89", layout)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn("PASS", result.stdout)

    def test_rejects_missing_or_failed_evidence(self):
        for mode, expected in (
            ("missing-arch", "gemv missing sm_89 cubin"),
            ("wrong-arch-header", "no sm_89 functions"),
            ("missing-symbol", "expected one gemv:astral_gemm_nvfp4_items"),
            ("missing-opcode", "does not match /IDP/"),
            ("failed-disassembly", "cuobjdump -sass failed for gemv sm_89"),
        ):
            with self.subTest(mode=mode):
                result = self.run_gate(mode)
                self.assertNotEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
