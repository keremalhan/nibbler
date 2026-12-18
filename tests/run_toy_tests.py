"""Run every toy-scale test: random small models with this checkpoint's architecture and quantization, so no 20 GB
download and no large memory are needed (10-20 minutes on an M-series Mac; the tokenizer files, a few MB, come from
Hugging Face unless NIBBLER_QWEN points at a local copy of the checkpoint).

  python tests/run_toy_tests.py                 # everything
  python tests/run_toy_tests.py --only serve    # tests whose path contains "serve"
  python tests/run_toy_tests.py --list

A test passes when it exits 0, prints a PASS / OK line and prints no FAIL line (some tests report failures in their
output and still exit 0).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = os.path.join(ROOT, "nibbler")
PLAIN = (["tests/test_model_parity.py"]
         + [f"nibbler/mtp/{t}.py" for t in (
             "test_kernels", "test_toy", "test_session", "test_compile", "test_boundary", "test_cancel", "test_grow",
             "test_exact_end", "test_suffix", "test_budget", "test_think_loop", "test_rows_hook", "test_paged",
             "test_presence_paged", "test_presence", "test_sampling", "test_sampling_q")]
         + [f"nibbler/fused_moe/{t}.py" for t in ("test_layers", "test_rows", "test_patch")]
         + [f"nibbler/longctx/{t}.py" for t in (
             "test_kernel", "test_kernel2", "test_kernel3", "test_rows", "test_select", "test_select2", "test_short",
             "test_toy", "test_toy2", "test_toy3", "test_toy4", "test_convert", "test_yarn")]
         + [f"nibbler/serve/{t}.py" for t in (
             "test_planning_offline", "test_privacy", "test_stray_think", "test_snapshot_bound", "test_sessions")])
WITH_TOY_PACKAGE = [f"nibbler/serve/{t}.py" for t in (
    "test_serve", "test_extras", "test_budget", "test_longspec", "test_longmarks", "test_longmarks_state",
    "test_carry", "test_longplan", "test_longmode", "test_longreuse")]
FAIL = re.compile(r"\bFAIL(ED)?\b")
PASS = re.compile(r"PASS|passed|^OK\b|ALL PASS", re.M)


def run(cmd, env, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        out, rc = (e.stdout or b"").decode(errors="replace") + "\nTIMEOUT", -1
    ok = rc == 0 and not FAIL.search(out) and bool(PASS.search(out))
    return ok, time.time() - t0, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="run the tests whose path contains this text")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per test")
    ap.add_argument("--keep", action="store_true", help="keep the toy package and the logs")
    a = ap.parse_args()
    tests = [t for t in PLAIN + WITH_TOY_PACKAGE if a.only in t and os.path.exists(os.path.join(ROOT, t))]
    if a.list:
        print("\n".join(tests))
        return
    work = tempfile.mkdtemp(prefix="nibbler-toy-")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    pkg = os.path.join(work, "pkg")
    if any(t in WITH_TOY_PACKAGE for t in tests):
        ok, s, out = run([sys.executable, "nibbler/serve/make_toy_package.py", pkg], env, a.timeout)
        if not os.path.exists(os.path.join(pkg, "model.safetensors")):
            sys.exit("could not build the toy package:\n" + out[-3000:])
        print(f"toy package built in {s:.0f} s: {pkg}", flush=True)
    failed = []
    t_all = time.time()
    for t in tests:
        cmd = [sys.executable, t] + (["--toy-dir", pkg] if t in WITH_TOY_PACKAGE else [])
        ok, s, out = run(cmd, env, a.timeout)
        log = os.path.join(work, os.path.basename(os.path.dirname(t)) + "_" + os.path.basename(t) + ".log")
        with open(log, "w") as f:
            f.write(out)
        print(f"{'PASS' if ok else 'FAIL'}  {s:6.1f} s  {t}" + ("" if ok else f"   (log: {log})"), flush=True)
        if not ok:
            failed.append(t)
    print(f"\n{len(tests) - len(failed)} of {len(tests)} passed in {(time.time() - t_all) / 60:.1f} min")
    if failed:
        print("failed:", *failed, sep="\n  ")
        sys.exit(1)
    if not a.keep:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
