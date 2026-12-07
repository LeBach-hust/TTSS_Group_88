#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin"
RESULTS = ROOT / "results"
EXE = ".exe" if os.name == "nt" else ""

BLOCK = 64          # block size mac dinh
BASELINE = ("matmul_seq", "ikj_simd")   # moc T1 de tinh speedup cho nhan ma tran
DOT_BASELINE = ("dot_seq", "seq")
TILE_BASELINE = ("matmul_seq", "tile_simd")   # moc T1 cho KB3, KB4

class Job:
    def __init__(self, label, prog, args, procs=1, threads=1, mpi=False):
        self.label = label       
        self.prog = prog          
        self.args = list(args)    
        self.procs = procs        
        self.threads = threads    
        self.mpi = mpi           

    def command(self, mpiexec, runs, warm, csv_path):
        exe = str(BIN / (self.prog + EXE))
        cmd = [exe] + self.args + ["-runs", str(runs), "-warm", str(warm), "-csv", str(csv_path)]
        if self.mpi:
            cmd = shlex.split(mpiexec) + ["-n", str(self.procs)] + cmd
        return cmd


def seq(n, order, block=None):
    args = ["-n", str(n), "-order", order]
    if block:
        args += ["-block", str(block)]
    return Job(f"SEQ-{order}" + (f"-b{block}" if block else ""), "matmul_seq", args)


def omp(n, mode, t, block=BLOCK):
    return Job(f"OMP-{mode}-t{t}", "matmul_omp",
               ["-n", str(n), "-mode", mode, "-threads", str(t), "-block", str(block)], threads=t)


def cannon(n, p, nb=False, block=BLOCK):
    prog = "cannon_mpi_nb" if nb else "cannon_mpi"
    return Job(f"MPI-{'nb' if nb else 'cannon'}-p{p}", prog,
               ["-n", str(n), "-block", str(block)], procs=p, mpi=True)


def hybrid(n, p, t, nb=False, chunk=0, block=BLOCK):
    prog = "cannon_hybrid_nb" if nb else "cannon_hybrid"
    args = ["-n", str(n), "-block", str(block), "-threads", str(t)]
    if nb:
        args += ["-chunk", str(chunk)]
    label = f"HYB{'-nb' if nb else ''}-{p}x{t}" + (f"-c{chunk}" if nb else "")
    return Job(label, prog, args, procs=p, threads=t, mpi=True)


def scenario_dot(quick):
    sizes = [100_000, 1_000_000] if quick else [1_000_000, 10_000_000, 100_000_000]
    threads = [1, 2, 4, 8]
    jobs = []
    for n in sizes:
        jobs.append(Job("DOT-seq", "dot_seq", ["-n", str(n)]))
        for t in threads:
            jobs.append(Job(f"DOT-omp-t{t}", "dot_omp", ["-n", str(n), "-threads", str(t)], threads=t))
        jobs.append(Job("DOT-mpi-p4", "dot_mpi", ["-n", str(n)], procs=4, mpi=True))
        jobs.append(Job("DOT-hyb-2x2", "dot_hybrid", ["-n", str(n), "-threads", "2"],
                        procs=2, threads=2, mpi=True))
    return jobs


def scenario_kb1(quick):
    sizes = [128, 256] if quick else [512, 1024, 2048]
    jobs = []
    for n in sizes:
        jobs.append(seq(n, "ijk"))      
        jobs.append(seq(n, "ikj"))         
        jobs.append(seq(n, "kij"))
        jobs.append(seq(n, "tile", BLOCK))
        jobs.append(omp(n, "row", 4))
        jobs.append(omp(n, "tile2d", 4))
        jobs.append(cannon(n, 4))
        jobs.append(hybrid(n, 4, 2))
    return jobs


def scenario_kb2(quick):
    n = 256 if quick else 1024
    blocks = [16, 32, 64, 128, 256, 512]
    jobs = [seq(n, "ikj")]                   # moc T1
    for b in blocks:
        jobs.append(seq(n, "tile", b))
        jobs.append(omp(n, "tile1d", 8, block=b))
        jobs.append(omp(n, "tile2d", 8, block=b))
        jobs.append(cannon(n, 4, block=b))
        jobs.append(hybrid(n, 4, 2, block=b))
    return jobs


def scenario_kb3(quick):
    #Co dinh n, tang dan so don vi xu ly.
    n = 256 if quick else 2048
    jobs = [seq(n, "tile", BLOCK)]                  
    for t in [1, 2, 4, 8]:
        jobs.append(omp(n, "tile1d", t))
        jobs.append(omp(n, "tile2d", t))
    for p in [1, 4, 9]:
        jobs.append(cannon(n, p))
        jobs.append(cannon(n, p, nb=True))
    jobs.append(hybrid(n, 4, 2))
    jobs.append(hybrid(n, 4, 2, nb=True))
    return jobs


def scenario_kb4(quick):
    #So sanh truyen thong blocking va non-blocking cua Cannon.
    sizes = [256] if quick else [1024, 2048]
    jobs = []
    for n in sizes:
        jobs.append(seq(n, "tile", BLOCK))           # moc T1
        for p in (4, 9):
            jobs.append(cannon(n, p))
            jobs.append(cannon(n, p, nb=True))
        jobs.append(hybrid(n, 4, 2))
        for c in (0, 64):
            jobs.append(hybrid(n, 4, 2, nb=True, chunk=c))
    return jobs


SCENARIOS = {
    "dot": (scenario_dot, DOT_BASELINE),
    "kb1": (scenario_kb1, BASELINE),
    "kb2": (scenario_kb2, BASELINE),
    "kb3": (scenario_kb3, TILE_BASELINE),
    "kb4": (scenario_kb4, TILE_BASELINE),
}


def run_job(job, mpiexec, runs, warm, raw_csv, dry_run, timeout):
    cmd = job.command(mpiexec, runs, warm, raw_csv)
    print("  $ " + " ".join(cmd), flush=True)
    if dry_run:
        return True
    env = dict(os.environ, OMP_NUM_THREADS=str(job.threads))
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, env=env)
    print(f" DONE {time.time() - t0:.1f} s", flush=True)

    return True


def read_raw(raw_csv):
    if not raw_csv.exists():
        return []
    with open(raw_csv, newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, baseline):
    """Gom cac lan chay theo cau hinh -> median/min/max, speedup, efficiency."""
    groups = {}
    for r in rows:
        key = (r["prog"], r["variant"], int(r["n"]), int(r["procs"]), int(r["threads"]),
               int(r["block"]), int(r["chunk"]))
        groups.setdefault(key, []).append(r)

    # moc T1 theo tung n
    t1 = {}
    for key, rs in groups.items():
        if (key[0], key[1]) == baseline:
            t1[key[2]] = statistics.median(float(x["total_sec"]) for x in rs)

    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1],
                                                          kv[0][3], kv[0][4], kv[0][5])):
        prog, variant, n, procs, threads, block, chunk = key
        tot = [float(x["total_sec"]) for x in rs]
        comp = [float(x["comp_sec"]) for x in rs]
        comm = [float(x["comm_sec"]) for x in rs]
        med = statistics.median(tot)
        units = procs * threads
        sp = t1[n] / med if n in t1 and med > 0 else float("nan")
        eff = sp / units if units > 0 else float("nan")
        gflops = 2.0 * n ** 3 / med / 1e9 if prog.startswith(("matmul", "cannon")) and med > 0 else float("nan")
        out.append({
            "prog": prog, "variant": variant, "n": n, "procs": procs, "threads": threads,
            "units": units, "block": block, "chunk": chunk, "runs": len(rs),
            "median_s": med, "min_s": min(tot), "max_s": max(tot),
            "stdev_s": statistics.stdev(tot) if len(tot) > 1 else 0.0,
            "comp_median_s": statistics.median(comp), "comm_median_s": statistics.median(comm),
            "speedup": sp, "efficiency": eff, "gflops": gflops,
            "checksum": rs[-1]["checksum"],
        })
    return out


def write_summary(summary, path):
    if not summary:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in s.items()})


def print_table(summary):
    print(f"  {'prog/variant':<28}{'n':>7}{'p':>4}{'t':>4}{'bs':>5}"
          f"{'median(s)':>12}{'min':>10}{'max':>10}{'S':>7}{'E':>7}")
    for s in summary:
        name = f"{s['prog']}/{s['variant']}" + (f"/c{s['chunk']}" if s["chunk"] else "")
        print(f"  {name:<28}{s['n']:>7}{s['procs']:>4}{s['threads']:>4}{s['block']:>5}"
              f"{s['median_s']:>12.4f}{s['min_s']:>10.4f}{s['max_s']:>10.4f}"
              f"{s['speedup']:>7.2f}{s['efficiency']:>7.2f}")


def save_machine_info(path):
    lines = [
        f"thoi_gian: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"he_dieu_hanh: {platform.platform()}",
        f"cpu: {platform.processor() or platform.machine()}",
        f"so_luong_logic: {os.cpu_count()}",
        f"python: {platform.python_version()}",
    ]
    for tool in (["g++", "--version"], ["mpiexec", "-help"]):
        try:
            out = subprocess.run(tool, capture_output=True, text=True, timeout=10)
            first = (out.stdout or out.stderr).strip().splitlines()
            lines.append(f"{tool[0]}: {first[0] if first else '?'}")
        except Exception:
            lines.append(f"{tool[0]}: khong tim thay")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Chay thuc nghiem nhan ma tran / tich vo huong")
    ap.add_argument("scenarios", nargs="*", default=list(SCENARIOS), help="dot kb1 kb2 kb3 kb4 (mac dinh: tat ca)")
    ap.add_argument("--runs", type=int, default=5, help="so lan do moi cau hinh (mac dinh 5)")
    ap.add_argument("--warm", type=int, default=1, help="so lan chay nong (mac dinh 1)")
    ap.add_argument("--mpiexec", default="mpiexec", help='lenh MPI, vd "mpiexec" hoac "mpirun --oversubscribe"')
    ap.add_argument("--timeout", type=int, default=3600, help="gioi han giay cho 1 cau hinh")
    ap.add_argument("--quick", action="store_true", help="n nho, 1 lan do - de thu script")
    ap.add_argument("--dry-run", action="store_true", help="chi in lenh, khong chay")
    a = ap.parse_args()

    if a.quick:
        a.runs, a.warm = 1, 0
    unknown = [s for s in a.scenarios if s not in SCENARIOS]
    if unknown:
        ap.error(f"kich ban khong hop le: {unknown}; chon trong {list(SCENARIOS)}")

    RESULTS.mkdir(exist_ok=True)
    if not a.dry_run:
        save_machine_info(RESULTS / "machine_info.txt")

    for name in a.scenarios:
        build, baseline = SCENARIOS[name]
        jobs = build(a.quick)
        raw_csv = RESULTS / f"{name}_raw.csv"
        print(f"\n===== {name.upper()}: {len(jobs)} cau hinh x {a.runs} lan =====")
        if raw_csv.exists() and not a.dry_run:
            raw_csv.unlink()              # moi lan chay lai thi ghi de ket qua cu
        for job in jobs:
            print(f"- {job.label}")
            run_job(job, a.mpiexec, a.runs, a.warm, raw_csv, a.dry_run, a.timeout)
        if a.dry_run:
            continue
        summary = summarize(read_raw(raw_csv), baseline)
        write_summary(summary, RESULTS / f"{name}_summary.csv")
        print(f"\nTong hop {name.upper()} (speedup so voi {baseline[0]}/{baseline[1]})")
        print_table(summary)
        print(f"  -> {raw_csv.name}, {name}_summary.csv")

    return 0


if __name__ == "__main__":
    sys.exit(main())
