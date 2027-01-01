"""Build one fat shared library per source, without importing torch or loading a CUDA driver."""

import argparse
import runpy
import subprocess
import tempfile
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "flashim/backends/cuda"


# Per-source architecture constraints matching runtime registration in flashim/backends/cuda/.
# - depthwise_sm90.cu uses FP8 cvt.e4m3x2.f32 / mma.sync (requires sm_89+, registered for sm_90).
# - sdpa_sm90.cu uses Hopper WGMMA PTX (requires sm_90a, compiled with compute_90a/sm_90a at runtime).
MIN_ARCH: dict[str, int] = {"depthwise_sm90.cu": 89}
EXACT_GENCODE: dict[str, tuple[int, str]] = {"sdpa_sm90.cu": (90, "-gencode=arch=compute_90a,code=sm_90a")}


def _targets_for(source: Path, architectures: list[int]) -> tuple[list[str], str]:
    if source.name in EXACT_GENCODE:
        req_cc, flag = EXACT_GENCODE[source.name]
        return ([flag], f"[{req_cc}a]") if req_cc in architectures else ([], "[]")
    min_cc = MIN_ARCH.get(source.name, 0)
    arches = [cc for cc in architectures if cc >= min_cc]
    return [f"-gencode=arch=compute_{cc},code=sm_{cc}" for cc in arches], str(arches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument(
        "--all-supported", action="store_true", help="all supported SMs between sm_80 and sm_120"
    )
    parser.add_argument("architectures", type=int, nargs="*")
    args = parser.parse_args()
    flags = runpy.run_path(str(BACKEND / "_flags.py"))["FLAGS"]
    if bool(args.architectures) == args.all_supported:
        parser.error("supply architectures or --all-supported")
    architectures = args.architectures
    if args.all_supported:
        codes = subprocess.check_output([args.nvcc, "--list-gpu-code"], text=True).split()
        numerics = (code.removeprefix("sm_") for code in codes)
        architectures = sorted(int(code) for code in numerics if code.isdigit() and 80 <= int(code) <= 120)
        if not {80, 110, 120}.issubset(architectures):
            raise RuntimeError(f"expected an Ampere-through-Thor/Blackwell compiler, got {codes}")
    with tempfile.TemporaryDirectory() as directory:
        for source in sorted((BACKEND / "csrc").glob("*.cu")):
            targets, label = _targets_for(source, architectures)
            if not targets:
                continue
            print(f"{source.name}: {label}", flush=True)
            output = Path(directory, source.stem + ".so")
            subprocess.run([args.nvcc, *flags, *targets, source, "-o", output], check=True)


if __name__ == "__main__":
    main()
