#!/usr/bin/env python3

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = RESULTS / "fig"

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

NAMES = {
    ("matmul_seq", "ijk"): "Tuần tự ijk",
    ("matmul_seq", "ikj"): "Tuần tự ikj",
    ("matmul_seq", "kij"): "Tuần tự kij",
    ("matmul_seq", "tile"): "Tuần tự chia khối",
    ("matmul_omp", "row"): "OpenMP theo hàng",
    ("matmul_omp", "tile1d"): "OpenMP dải hàng",
    ("matmul_omp", "tile2d"): "OpenMP lưới 2D",
    ("cannon_mpi", "blocking"): "Cannon MPI",
    ("cannon_mpi_nb", "nonblocking"): "Cannon MPI non-blocking",
    ("cannon_hybrid", "blocking"): "Hybrid MPI+OpenMP",
    ("cannon_hybrid_nb", "nonblocking"): "Hybrid non-blocking",
}
COLOR = {
    "Tuần tự ijk": PALETTE[7], "Tuần tự ikj": PALETTE[3], "Tuần tự kij": PALETTE[5],
    "Tuần tự chia khối": PALETTE[2],
    "OpenMP theo hàng": PALETTE[4], "OpenMP dải hàng": PALETTE[4], "OpenMP lưới 2D": PALETTE[0],
    "Cannon MPI": PALETTE[6], "Cannon MPI non-blocking": PALETTE[5],
    "Hybrid MPI+OpenMP": PALETTE[1], "Hybrid non-blocking": PALETTE[7],
    # tich vo huong
    "OpenMP 1 luồng": PALETTE[0], "OpenMP 2 luồng": PALETTE[1], "OpenMP 4 luồng": PALETTE[2],
    "OpenMP 8 luồng": PALETTE[3], "MPI 4 tiến trình": PALETTE[6], "Hybrid 2×2": PALETTE[5],
}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def name_of(row):
    prog, var = row["prog"], row["variant"]
    var = var.replace("_simd", "").replace("_novec", "")
    return NAMES.get((prog, var), f"{prog}/{var}")


def color_of(label, fallback_idx=0):
    return COLOR.get(label, PALETTE[fallback_idx % len(PALETTE)])


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7, "axes.axisbelow": True,
    })


def load(kb):
    path = RESULTS / f"{kb}_summary.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n", "procs", "threads", "units", "block", "runs", "chunk"):
            r[k] = int(float(r[k]))
        for k in ("median_s", "min_s", "max_s", "comp_median_s", "comm_median_s",
                  "speedup", "efficiency", "gflops"):
            r[k] = float(r[k])
    return rows


def group(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  -> results/fig/{name}")


def line_chart(series, xlabel, ylabel, title, fname, logx=False, logy=False,
               ideal=False, xticks=None, yerr=False):
    """series: {label: [(x, y, ymin, ymax), ...]}"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (label, pts) in enumerate(series.items()):
        pts = sorted(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = color_of(label, i)
        if yerr:
            lo = [p[1] - p[2] for p in pts]
            hi = [p[3] - p[1] for p in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=c, marker=MARKERS[i % 8], label=label,
                        capsize=3, markeredgecolor="white", markeredgewidth=1.2)
        else:
            ax.plot(xs, ys, color=c, marker=MARKERS[i % 8], label=label,
                    markeredgecolor="white", markeredgewidth=1.2)
    if ideal:
        allx = sorted({p[0] for pts in series.values() for p in pts})
        if allx:
            ax.plot(allx, allx, color=TEXT2, linestyle="--", linewidth=1.2, label="Lý tưởng (S = p)")
    if logx:
        ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    if xticks:
        ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.minorticks_off() if not logy else None
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, fname)


def md_table(rows, path, title):
    cols = ["Phiên bản", "n", "p", "t", "bs", "median (s)", "min (s)", "max (s)", "S", "E", "GFLOP/s"]
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        g = "" if math.isnan(r["gflops"]) else f"{r['gflops']:.2f}"
        s = "" if math.isnan(r["speedup"]) else f"{r['speedup']:.2f}"
        e = "" if math.isnan(r["efficiency"]) else f"{100 * r['efficiency']:.1f}%"
        nm = name_of(r)
        if r["prog"] == "cannon_hybrid_nb":
            nm += f" (chunk={r['chunk']})"
        lines.append(f"| {nm} | {r['n']} | {r['procs']} | {r['threads']} | {r['block'] or ''} | "
                     f"{r['median_s']:.4f} | {r['min_s']:.4f} | {r['max_s']:.4f} | {s} | {e} | {g} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> results/{path.name}")


# ---------------------------------------------------------------------------
# Tung kich ban
# ---------------------------------------------------------------------------
def plot_dot(rows):
    def label(r):
        if r["prog"] == "dot_omp":
            return f"OpenMP {r['threads']} luồng"
        if r["prog"] == "dot_mpi":
            return f"MPI {r['procs']} tiến trình"
        if r["prog"] == "dot_hybrid":
            return f"Hybrid {r['procs']}×{r['threads']}"
        return None
    series = {}
    for r in rows:
        lb = label(r)
        if lb:
            series.setdefault(lb, []).append((r["n"], r["speedup"], 0, 0))
    ns = sorted({r["n"] for r in rows})
    line_chart(series, "Kích thước vector n", "Speedup so với tuần tự",
               "Tích vô hướng: speedup theo kích thước", "dot_speedup.png", logx=True)
    # bang
    for r in rows:
        r["variant_name"] = label(r) or "Tuần tự"
    lines = ["### Tích vô hướng", "", "| Phiên bản | n | median (s) | min (s) | max (s) | S | E |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["n"], r["units"], r["prog"])):
        lines.append(f"| {r['variant_name']} | {r['n']} | {r['median_s']:.5f} | {r['min_s']:.5f} | "
                     f"{r['max_s']:.5f} | {r['speedup']:.2f} | {100 * r['efficiency']:.1f}% |")
    (RESULTS / "dot_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  -> results/dot_table.md")
    _ = ns


def plot_kb1(rows):
    ns = sorted({r["n"] for r in rows})
    t_series, s_series = {}, {}
    for r in rows:
        lb = name_of(r)
        t_series.setdefault(lb, []).append((r["n"], r["median_s"], r["min_s"], r["max_s"]))
        if lb != "Tuần tự ikj":
            s_series.setdefault(lb, []).append((r["n"], r["speedup"], 0, 0))
    line_chart(t_series, "Kích thước ma trận n", "Thời gian median (s, thang log)",
               "KB1: thời gian theo kích thước ma trận", "kb1_time.png",
               logx=True, logy=True, xticks=ns, yerr=True)
    line_chart(s_series, "Kích thước ma trận n", "Speedup so với tuần tự ikj",
               "KB1: speedup theo kích thước ma trận", "kb1_speedup.png", logx=True, xticks=ns)
    md_table(sorted(rows, key=lambda r: (r["n"], r["units"], name_of(r))),
             RESULTS / "kb1_table.md", "KB1 — thay đổi kích thước ma trận")


def plot_kb2(rows):
    def lab(r):
        if r["prog"] == "matmul_seq":
            return "Tuần tự chia khối"
        if r["prog"] == "matmul_omp":
            return f"{name_of(r)} {r['threads']} luồng"
        if r["prog"] == "cannon_hybrid":
            return f"Hybrid {r['procs']}×{r['threads']}"
        if r["prog"] == "cannon_mpi":
            return f"Cannon MPI p={r['procs']}"
        return name_of(r)
    tiled = [r for r in rows if r["block"] > 0]
    base = [r for r in rows if r["variant"].startswith("ikj")]
    if not tiled:
        print("  (kb2: khong co du lieu chia khoi)")
        return
    series = {}
    for r in tiled:
        series.setdefault(lab(r), []).append(r)
    for v in series.values():
        v.sort(key=lambda r: r["block"])
    colors = {"Tuần tự chia khối": color_of("Tuần tự chia khối"),
              "OpenMP dải hàng 8 luồng": color_of("OpenMP dải hàng"),
              "OpenMP lưới 2D 8 luồng": color_of("OpenMP lưới 2D"),
              "Cannon MPI p=4": color_of("Cannon MPI")}
    bs = sorted({r["block"] for r in tiled})
    n = tiled[0]["n"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # --- trai: tuan tu ---
    ax = axes[0]
    seqs = series.get("Tuần tự chia khối", [])
    if seqs:
        c = colors["Tuần tự chia khối"]
        med = [r["median_s"] for r in seqs]
        ax.errorbar([r["block"] for r in seqs], med,
                    yerr=[[m - r["min_s"] for m, r in zip(med, seqs)],
                          [r["max_s"] - m for m, r in zip(med, seqs)]],
                    color=c, marker="o", capsize=3, markeredgecolor="white", markeredgewidth=1.2,
                    label="Tuần tự chia khối")
        best = min(seqs, key=lambda r: r["median_s"])
        ax.plot([best["block"]], [best["median_s"]], marker="o", markersize=12, color=c,
                markeredgecolor=TEXT, markeredgewidth=1.5, linestyle="none")
        if base:
            ax.axhline(base[0]["median_s"], color=TEXT2, linestyle="--", linewidth=1.2,
                       label="Tuần tự ikj (không chia khối)")
        ax.set_title(f"Tuần tự (n = {n}), tốt nhất bs = {best['block']}", loc="left")
    ax.set_ylabel("Thời gian median (s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    # --- phai: GFLOP/s moi phien ban ---
    ax2 = axes[1]
    for i, (lb, rs) in enumerate(series.items()):
        c = colors.get(lb, color_of(lb, i + 5))
        xs = [r["block"] for r in rs]
        ys = [r["gflops"] for r in rs]
        ax2.plot(xs, ys, color=c, marker=MARKERS[i % 8], label=lb,
                 markeredgecolor="white", markeredgewidth=1.2)
        best = max(rs, key=lambda r: r["gflops"])
        ax2.plot([best["block"]], [best["gflops"]], marker=MARKERS[i % 8], markersize=12, color=c,
                 markeredgecolor=TEXT, markeredgewidth=1.5, linestyle="none")
    ax2.set_title("Hiệu năng theo block size (điểm viền đậm = tốt nhất)", loc="left")
    ax2.set_ylabel("GFLOP/s (cao hơn là tốt hơn)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for a in axes:
        a.set_xscale("log", base=2)
        a.set_xticks(bs)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        a.minorticks_off()
        a.set_xlabel("Block size bs")
    save(fig, "kb2_blocksize.png")
    md_table(sorted(rows, key=lambda r: (r["prog"], r["variant"], r["block"])),
             RESULTS / "kb2_table.md", "KB2 — thay đổi block size")
    kb2_choose_bs(series, bs)


def kb2_choose_bs(series, bs):
    par = {lb: {r["block"]: r["gflops"] for r in rs}
           for lb, rs in series.items() if lb != "Tuần tự chia khối"}
    if not par:
        return
    lines = ["", "### KB2 — chọn block size cho các bản song song", "",
             "Mức giảm GFLOP/s so với bs tốt nhất của chính phiên bản đó (0% = tốt nhất):", "",
             "| Phiên bản | bs tốt nhất | " + " | ".join(f"bs={b}" for b in bs) + " |",
             "|---|---|" + "---|" * len(bs)]
    worst = {b: 0.0 for b in bs}
    for lb, g in par.items():
        best_b = max(g, key=g.get)
        cells = []
        for b in bs:
            if b in g:
                loss = 100 * (1 - g[b] / g[best_b])
                worst[b] = max(worst[b], loss)
                cells.append(f"{loss:.0f}%")
            else:
                cells.append("")
        lines.append(f"| {lb} | {best_b} | " + " | ".join(cells) + " |")
    lines.append("| **Giảm lớn nhất (xấu nhất)** | | " +
                 " | ".join(f"**{worst[b]:.0f}%**" for b in bs) + " |")
    choice = min(bs, key=lambda b: worst[b])
    lines += ["", f"=> bs được chọn cho KB1, KB3, KB4: **{choice}** "
              f"(mức giảm xấu nhất {worst[choice]:.0f}%, nhỏ nhất trong các bs đã thử).", ""]
    with open(RESULTS / "kb2_table.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  KB2: bs de nghi cho ban song song = {choice} (giam xau nhat {worst[choice]:.0f}%)")


def plot_kb3(rows):
    par = [r for r in rows if r["prog"] != "matmul_seq"]
    s_series, e_series = {}, {}
    for r in par:
        lb = name_of(r)
        if r["prog"] == "cannon_hybrid":
            lb = f"Hybrid {r['procs']}×{r['threads']}"
        s_series.setdefault(lb, []).append((r["units"], r["speedup"], 0, 0))
        e_series.setdefault(lb, []).append((r["units"], 100 * r["efficiency"], 0, 0))
    for lb in list(s_series):
        if lb.startswith("Hybrid") and lb not in COLOR:
            COLOR[lb] = COLOR["Hybrid MPI+OpenMP"]
    units = sorted({r["units"] for r in par})
    n = par[0]["n"] if par else 0
    line_chart(s_series, "Số đơn vị xử lý (luồng × tiến trình)", "Speedup so với tuần tự chia khối",
               f"KB3: speedup theo số đơn vị xử lý (n = {n})", "kb3_speedup.png",
               ideal=True, xticks=units)
    line_chart(e_series, "Số đơn vị xử lý (luồng × tiến trình)", "Efficiency (%)",
               f"KB3: efficiency theo số đơn vị xử lý (n = {n})", "kb3_efficiency.png",
               xticks=units)

    mpi = sorted([r for r in par if r["prog"].startswith("cannon")],
                 key=lambda r: (r["prog"], r["units"]))
    if mpi:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        comp_comm_bars(ax, mpi)
        ax.set_title(f"KB3: tính toán và truyền thông của Cannon (n = {n})", loc="left")
        save(fig, "kb3_comp_comm.png")
    md_table(sorted(rows, key=lambda r: (r["units"], name_of(r))),
             RESULTS / "kb3_table.md", "KB3 — thay đổi số đơn vị xử lý")


def short_label(r):
    lb = name_of(r).replace("Hybrid MPI+OpenMP", "Hybrid").replace("Cannon MPI", "Cannon")
    lb += f"\np={r['procs']}" + (f", t={r['threads']}" if r["threads"] > 1 else "")
    if r["prog"].endswith("_nb") and r["prog"].startswith("cannon_hybrid"):
        lb += f", chunk={r['chunk']}"
    return lb


def comp_comm_bars(ax, rs):
    """Cot chong: tinh toan (duoi) + truyen thong (tren), ghi % truyen thong."""
    comp = [r["comp_median_s"] for r in rs]
    comm = [r["comm_median_s"] for r in rs]
    x = list(range(len(rs)))
    ax.bar(x, comp, width=0.6, color=PALETTE[0], label="Tính toán", edgecolor="white", linewidth=2)
    ax.bar(x, comm, width=0.6, bottom=comp, color=PALETTE[1], label="Truyền thông",
           edgecolor="white", linewidth=2)
    for i, (a, b) in enumerate(zip(comp, comm)):
        tot = a + b
        if tot > 0:
            ax.text(i, tot, f"{100 * b / tot:.0f}% comm", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(r) for r in rs], fontsize=7.5)
    ax.set_ylabel("Thời gian median (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")


def plot_kb4(rows):
    mpi = [r for r in rows if r["prog"].startswith("cannon")]
    ns = sorted({r["n"] for r in mpi})
    if not ns:
        print("  (kb4: khong co du lieu Cannon)")
        return
    fig, axes = plt.subplots(len(ns), 1, figsize=(9, 3.6 * len(ns)), squeeze=False)
    order = {"cannon_mpi": 0, "cannon_mpi_nb": 1, "cannon_hybrid": 2, "cannon_hybrid_nb": 3}
    for ax, n in zip(axes[:, 0], ns):
        rs = sorted([r for r in mpi if r["n"] == n],
                    key=lambda r: (r["prog"].startswith("cannon_hybrid"), r["procs"],
                                   order.get(r["prog"], 9), r["chunk"]))
        comp_comm_bars(ax, rs)
        ax.set_title(f"KB4: blocking và non-blocking (n = {n})", loc="left")
    save(fig, "kb4_nonblocking.png")
    md_table(sorted(rows, key=lambda r: (r["n"], r["prog"], r["procs"], r["chunk"])),
             RESULTS / "kb4_table.md", "KB4 — blocking và non-blocking")


PLOTS = {"dot": plot_dot, "kb1": plot_kb1, "kb2": plot_kb2, "kb3": plot_kb3,
         "kb4": plot_kb4}


def main():
    wanted = sys.argv[1:] or list(PLOTS)
    bad = [w for w in wanted if w not in PLOTS]
    if bad:
        print(f"Kich ban khong hop le: {bad}; chon trong {list(PLOTS)}")
        return 1
    style()
    for kb in wanted:
        rows = load(kb)
        if not rows:
            print(f"[{kb}] chua co results/{kb}_summary.csv - hay chay run_all.py truoc")
            continue
        print(f"[{kb}]")
        PLOTS[kb](rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
