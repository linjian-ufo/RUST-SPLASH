"""Select native targets and check the code images in the finished CUDA library."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path
import re
import subprocess


def select(spec: str, available: set[int]) -> str:
    """Accept SM numbers or dotted compute capabilities. Keep one PTX fallback."""
    targets: set[int] = set()
    for value in re.split(r"[,;]", spec):
        value = value.strip()
        if not re.fullmatch(r"[1-9]\d?\.?\d", value):
            raise ValueError("Use 'portable' or a list of compute capabilities such as '86,89,120'")
        sm = int(value.replace(".", ""))
        if sm < 80 or sm not in available:
            valid = ", ".join(str(n) for n in sorted(available) if n >= 80)
            raise ValueError(f"Unsupported CUDA target {value}. Available targets: {valid}")
        targets.add(sm)
    return ";".join([*(f"{n}-real" for n in sorted(targets)), f"{min(targets)}-virtual"])


def configured(cache: Path) -> tuple[set[str], set[str]]:
    match = re.search(r"^CMAKE_CUDA_ARCHITECTURES:\w+=(.+)$", cache.read_text(encoding="utf-8"), re.M)
    if not match:
        raise ValueError("Missing CMAKE_CUDA_ARCHITECTURES in the build cache")
    native, ptx = set(), set()
    for entry in match.group(1).strip().split(";"):
        parts = re.fullmatch(r"(\d+)(?:-(real|virtual))?", entry)
        if not parts:
            raise ValueError(f"Unexpected architecture {entry!r} in the build cache")
        sm, mode = parts.groups()
        if mode != "virtual":
            native.add(sm)
        if mode != "real":
            ptx.add(sm)
    return native, ptx


def run(*args) -> str:
    return subprocess.check_output(args, encoding="utf-8", errors="replace")


def images(tool: Path, library: Path) -> tuple[Counter, Counter]:
    # List only image names without extracting device code.
    cubins = run(tool, "--list-elf", library)
    ptx = run(tool, "--list-ptx", library)
    return (Counter(re.findall(r"\.sm_(\d+[af]?)\.cubin\b", cubins)),
            Counter(re.findall(r"\.(?:sm|compute)_(\d+[af]?)\.ptx\b", ptx)))


def check(expected: tuple[set[str], set[str]], actual: tuple[Counter, Counter]) -> None:
    for kind, needed, found in zip(("native", "PTX"), expected, actual):
        missing = sorted(needed.difference(found))
        if missing:
            raise ValueError(f"Missing {kind} CUDA code for SM {', '.join(missing)}")
    if not expected[0] or not expected[1]:
        raise ValueError("Expected native code and at least one PTX fallback")
    # Extra Blackwell-specific objects may contribute more images on 12.x.
    minimum = max(actual[1][sm] for sm in expected[1])
    # Ordinary translation units contain one image per requested target.
    # Blackwell also has native-only objects, so it can exceed this count.
    if any(actual[1][sm] != minimum for sm in expected[1]):
        raise ValueError("Inconsistent PTX image counts")
    if any(actual[0][sm] > minimum for sm in expected[0] if sm not in {"120", "121"}):
        raise ValueError("Incomplete PTX coverage")
    for sm in expected[0]:
        if actual[0][sm] < minimum:
            raise ValueError(f"Incomplete native coverage for sm_{sm}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    arch = commands.add_parser("select")
    arch.add_argument("targets")
    arch.add_argument("--nvcc", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("build", type=Path)
    verify.add_argument("--tool", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "select":
            supported = {int(n) for n in re.findall(r"\bsm_(\d+)\b", run(args.nvcc, "--list-gpu-code"))}
            print(select(args.targets, supported))
        else:
            expected = configured(args.build / "CMakeCache.txt")
            library = "splash_cuda.dll" if os.name == "nt" else "libsplash_cuda.so"
            actual = images(args.tool, args.build / library)
            check(expected, actual)
            for kind, found in zip(("Native", "PTX"), actual):
                print(kind, ", ".join(f"sm_{sm} ({count})" for sm, count in found.items()))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
