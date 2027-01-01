"""Gives the check wrong files and tests that it refuses each one and names the kernel.
usage, in a clone after `bash build.sh`: python wrong.py"""
import re, subprocess, sys, tempfile
from pathlib import Path

here = Path(__file__).parent
go = here / "../../../go"
check = here / ".lake/build/bin" / ("check.exe" if sys.platform == "win32" else "check")
rust = (here / "../src/x86_avx2.rs").read_text(encoding="utf-8")
table = (go / "galois_gf256_amd64.s").read_text(encoding="utf-8")
built = (go / "galois_gf256cbit_amd64.s").read_text(encoding="utf-8")
K = "mulAvx2_12x4_cbit_u4"
glue = f"TEXT ·{K}(SB)"
at = built.index(glue)


def swap(text, old, new, start=0):
    i = text.index(old, start)
    return text[:i] + new + text[i + len(old):]


def flip(text, name):
    """The machine code of a kernel in the Rust file with another byte in the middle."""
    i = text.index(".byte", text.index(f"fn {name}(") + 1500) + 6
    return text[:i] + f"0x{int(text[i + 2:i + 4], 16) ^ 1:02x}" + text[i + 4:]


kernel_in_go = built.index(f"TEXT ·{K}Kernel(SB)")
tests = {
    "nothing changed": (rust, table, built, None),
    "a byte of the kernel": (flip(rust, K), table, built, K),
    "a byte of the Go file": (rust, table, swap(built, "BYTE\t$0x55\t// push rbp", "BYTE\t$0x54\t// push rsp", kernel_in_go), K),
    # The kernel leaves 8 of its 616 bytes unused.
    "a smaller stack in the Go file": (rust, table, built.replace(f"616 bytes of stack.\nTEXT ·{K}Kernel", f"600 bytes of stack.\nTEXT ·{K}Kernel"), K),
    "glue that moves the stack too little": (rust, table, swap(built, "ADDQ\t$640, SP", "ADDQ\t$624, SP", at), K),
    "glue that does not move the stack": (rust, table, swap(built, "\tADDQ\t$640, SP\n", "", at), K),
    "glue with a small frame": (rust, table, swap(built, f"{glue}, $768-88", f"{glue}, $632-88"), K),
    "glue that swaps two arguments": (rust, table, swap(built, "in_base+24(FP), SI", "out_base+48(FP), SI", at), K),
    "glue without the way back": (rust, table, swap(built, "\tMOVQ\tBX, SP\n", "", at), K),
    "a kernel without a row": (re.sub(r"\n    Row \{ inputs: 12, outputs: 4, bytes: 128, fixed: Some.*?\},", "", rust, count=1), table, built, K),
    "another built-in matrix": (swap(rust, "static FIXED_12X4: &[u8] = &[0xaf", "static FIXED_12X4: &[u8] = &[0xae"), table, built, K),
    "another pass in a row": (swap(rust, "Row { inputs: 12, outputs: 4, bytes: 128, fixed: Some", "Row { inputs: 12, outputs: 4, bytes: 64, fixed: Some"), table, built, K),
    "an empty file": ("", table, built, "no kernel found"),
}
wrong = 0
with tempfile.TemporaryDirectory() as d:
    r, t, b = (Path(d) / n for n in ("x.rs", "table.s", "built.s"))
    for name, (rs, ts, bs, want) in tests.items():
        for path, text in ((r, rs), (t, ts), (b, bs)):
            path.write_text(text, encoding="utf-8", newline="\n")
        p = subprocess.run([check, r, t, b], capture_output=True, text=True, encoding="utf-8")
        faults = [l for l in p.stdout.splitlines() if ": " in l and "kernels pass" not in l]
        ok = p.returncode == 0 and not faults if want is None else p.returncode == 1 and len(faults) == 1 and want in faults[0]
        wrong += not ok
        print("ok  " if ok else "FAIL", name, "|", *(faults or ["every kernel passes"]))
sys.exit(1 if wrong else 0)
