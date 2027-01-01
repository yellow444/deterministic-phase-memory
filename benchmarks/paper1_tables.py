"""Run from the repository root with python -B -m benchmarks.paper1_tables."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageChops
from benchmarks import paper1_release as report

OUT = report.OUT
ARCHIVE = Path("runs/paper1_release")
COLORS = report.colors
plt = report.plt
load = report.load


def table(name, rows, columns, raw=None):
    report.table(name, rows, raw)
    # A compact LaTeX view, with full-precision values in the machine-readable files.
    def cell(value):
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.5g}"
        return str(value).replace("_", r"\_").replace("%", r"\%")
    path = OUT / (name + ".tex")
    lines = [r"\begin{tabular}{l" + "r" * (len(columns)-1) + "}", r"\hline",
             " & ".join(cell(label) for label in columns.values()) + r" \\", r"\hline"]
    header = lines.copy()
    for i, row in enumerate(rows):
        if i and i % 24 == 0:
            lines.extend([r"\hline", r"\end{tabular}", r"\par\medskip", *header])
        lines.append(" & ".join(cell(row[k]) for k in columns) + r" \\")
    prefix = [r"\begingroup\footnotesize\setlength{\tabcolsep}{2pt}"]
    path.write_text("\n".join(prefix + lines + [r"\hline", r"\end{tabular}", r"\endgroup", ""]),
                    encoding="utf-8", newline="\r\n")
    report.outputs.append(path)


def memory():
    rows = []
    def add(source, mode, keys, metric, p50=None, p95=None, success=None, total=None, peak=None):
        rows.append(dict(source=source, mode=mode, keys=keys, metric=metric, p50_ms=p50,
                         p95_ms=p95, count=success, total=total, peak_mib=peak))
    for num, keys, file in [(250, 10000, "index"), (254, 100000, "scale")]:
        source = f"runs/orchestra-{num}/{file}.json"
        data = load(source)
        samples = data["samples"]
        peak = (load("runs/orchestra-250/gpu.json")["peak_allocated"] if num == 250 else data["peak"])/2**20
        times = [s.get("read_ms", s.get("ms")) for s in samples]
        add(source, f"P{num}_native", keys, "read", float(np.median(times)), float(np.percentile(times, 95)),
            sum(s["correct"] for s in samples), len(samples), peak)
    source = "runs/orchestra-254/fast.json"
    values = [s["put_ms"] for s in load(source)["samples"]]
    add(source, "P254_deferred", None, "put", float(np.median(values)), float(np.percentile(values, 95)),
        total=len(values))
    for num in (255, 256):
        source = f"runs/orchestra-{num}/scale.json"
        stats = load(source)["stats"]
        add(source, f"P{num}_" + ("exact" if num == 256 else "native"), 200000, "read",
            stats["read"]["p50"], stats["read"]["p95"], stats["correct"], len(load(source)["samples"]),
            stats["peak_mib"])
    source = "runs/orchestra-256/writes.json"
    for version, data in load(source).items():
        add(source, "P256_insert" if version == "1" else "P256_update", 25000, "put",
            data["stats"]["p50"], data["stats"]["p95"], total=len(data["ms"]))
    for num in (254, 255, 256):
        source = f"runs/orchestra-{num}/semantic.json"
        tests = load(source)
        if num == 254:
            tests = tests["samples"]
        add(source, f"P{num}", None, "leaks", success=sum(t["leak"] for t in tests), total=len(tests))
        add(source, f"P{num}", None, "retained", success=sum(t["kept"] for t in tests), total=len(tests))
    table("table1_memory_200k", rows, dict(mode="Run", keys="Keys", metric="Metric", p50_ms="p50 ms",
          p95_ms="p95 ms", count="Count", total="N", peak_mib="MiB"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    reads = [r for r in rows if r["metric"] == "read"]
    labels = [r["mode"].replace("_", "\n") + "\n" + str(r["keys"]//1000) + "K" for r in reads]
    for ax, metric in zip(axes, ("p50_ms", "p95_ms")):
        bars = ax.bar(labels, [r[metric] for r in reads], color=[COLORS[0]]*3+[COLORS[2]])
        ax.set(yscale="log", ylabel="ms", title=metric[:3].upper() + " read latency", ylim=(.02, 400))
        ax.bar_label(bars, fmt="%.3g", padding=3)
    report.export(fig, "paper1_memory_200k", "Technical keys. P256 exact lookup bypasses model inference. "
                  "P254 deferred write and provenance tests are separate workloads.")


def phase():
    raw = report.read(report.W2 / "W2-article1-025.csv")
    if hashlib.sha256(raw).hexdigest() != report.SHA:
        raise ValueError("W2 freeze hash mismatch")
    rows = [{k: (v if k == "mode" else float(v) if "." in v else int(v)) for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(raw.decode()))]
    table("table2_phase_cpu_w2025", rows, dict(mode="Mode", tokens="Tokens", correct_384="Correct",
          gated_384="Gated", false_1536="False", false_gated_1536="False gated", total_seconds="Seconds",
          relative_to_dictionary="Speedup"), raw)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for i, mode in enumerate(("dictionary", "phase_numpy", "phase_native", "phase_05")):
        part = [r for r in rows if r["mode"] == mode]
        for ax, metric in zip(axes, ("correct_384", "relative_to_dictionary")):
            ax.plot([r["tokens"] for r in part], [r[metric] for r in part],
                    marker="o", color=COLORS[i], label=mode)
            ax.set(xticks=[4096, 8192, 16384], xlabel="Tokens")
    axes[0].set_ylabel("Correct chains of 384")
    axes[1].set_ylabel("Speedup vs dictionary")
    axes[1].legend(frameon=False, fontsize=9)
    report.export(fig, "paper1_phase_cpu", "W2-025. Total write and read time. "
                  "At 16,384 tokens phase_native reached 37.434x with 339/384 correct and 0/1,536 false.")


def curves():
    rows = []
    def add(source, model, seed, lr, point, params):
        val, test = point["val"], point.get("test")
        assert val["windows"] == 546 and (not test or test["windows"] == 624)
        rows.append(dict(source=source, model=model, seed=seed, lr=lr, tokens=point["tokens"],
                         step=point["step"], parameters=params, dense_flops=point["dense_flops"],
                         seconds=point.get("seconds"), train_nll=point.get("train_nll"),
                         train_nll_since_resume=point.get("train_nll_since_resume"),
                         val_ppl=val["ppl"][-1], test_ppl=test["ppl"][-1] if test else None,
                         val_windows=val["windows"], test_windows=test["windows"] if test else None))
    for seed in (890205, 890206):
        for model in ("6L", "Base", "Pro"):
            base = f"runs/orchestra-258/{model}_{seed}"
            source = base + "/result.json"
            run = load(source)
            curve = run["rows"]
            assert run["reservation_released"] == "available" and curve == load(base + "/curve.json")
            assert curve[-1]["tokens"] == 300000000
            lr = load(base + "/job.json")[2]
            for point in curve:
                add(source, model, seed, lr, point, point["parameters"])
    source = "runs/orchestra-278/result.json"
    wide = load(source)
    fair = load(ARCHIVE / "p278_fair_lr.json")
    assert fair["lr"] == wide["winner"] == .0006 and fair["seed"] == 890205
    for point in wide["wide"]:
        if point["tokens"] == fair["tokens"]:
            assert point["step"] == fair["step"] and point["dense_flops"] == fair["dense_flops"]
            point = {**point, "test": fair["test"]}
            add("runs/paper1_release/p278_fair_lr.json", "6L23", 890205, .0006, point, fair["parameters"])
        else:
            add(source, "6L23", 890205, .0006, point, fair["parameters"])
    for point in wide["reset"]:
        add(source, "Pro_reset", 890205, .0006, point, 23136685)
    table("table3_isoflops_300m", rows, dict(model="Model", seed="Seed", lr="LR", tokens="Targets",
          dense_flops="FLOPs", seconds="Seconds", val_ppl="Val PPL", test_ppl="Test PPL"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, seed in zip(axes, (890205, 890206)):
        for i, model in enumerate(("6L", "Base", "Pro", "6L23", "Pro_reset")):
            part = [r for r in rows if r["model"] == model and r["seed"] == seed and r["test_ppl"] is not None]
            if part:
                ax.plot([r["dense_flops"]/1e15 for r in part], [r["test_ppl"] for r in part],
                        marker="o", ms=4, color=COLORS[i], label=model)
        ax.set(xscale="log", xlabel="Matrix FLOPs (10^15)", title=f"Seed {seed}")
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Test PPL")
    report.export(fig, "paper1_isoflops", "Measured checkpoints only. 624 test windows. "
                  "6L23 ends at 100M targets, Pro reset at 15M. Lines connect observations.")


def ablations(info):
    rows = []
    def add(source, model, metric, value, total=None):
        rows.append(dict(source=source, model=model, metric=metric, value=value, total=total))
    for model in ("Base", "Pro"):
        for arm in ("control", "direct", "residual"):
            source = f"runs/orchestra-280/retry/{model}_{arm}/curve.json"
            point = load(source)[-1]
            assert point["tokens"] == 15000000
            add(source, model+"_"+arm, "test_ppl_15M", point["enabled"]["test"]["ppl"][-1])
    source = "runs/orchestra-281/scores.json"
    for arm, scores in sorted(load(source).items()):
        groups = scores["groups"]
        for group in ("homonym", "natural"):
            add(source, arm, group, groups[group]["correct"], groups[group]["total"])
        add(source, arm, "false", sum(groups[g]["false"] for g in ("absent", "unknown", "ambiguous")), 300)
    for key in ("qwen_x", "native_threshold_refusals", "refused_with_key"):
        add("runs/paper1_release/p281_error_breakdown.json", "scoped4", key, info[key], 200)
    table("table4_negative_ablations", rows, dict(model="Run", metric="Metric", value="Value", total="N"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for i, model in enumerate(("Base", "Pro")):
        part = [r for r in rows if r["model"].startswith(model)]
        bars = axes[0].bar(np.arange(3)+i*.35, [r["value"] for r in part],
                           width=.34, color=COLORS[i], label=model)
        axes[0].bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    axes[0].set(xticks=[.175, 1.175, 2.175], xticklabels=["Control", "Direct", "Residual"],
                title="P280: test PPL at 15M targets", ylim=(0, 115))
    axes[0].legend(frameon=False)
    for i, arm in enumerate(("p256", "global4", "scoped4")):
        part = [r for r in rows if r["model"] == arm and r["metric"] in ("homonym", "natural", "false")]
        bars = axes[1].bar(np.arange(3)+i*.25, [100*r["value"]/r["total"] for r in part],
                           width=.24, color=COLORS[i], label=arm)
        axes[1].bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    axes[1].set(xticks=[.25, 1.25, 2.25], xticklabels=["Homonyms", "Natural", "False outputs"],
                title="P281: correct or false output rate (%)", ylim=(0, 75))
    axes[1].legend(frameon=False)
    report.export(fig, "paper1_ablations", "P281: 300 homonyms, 100 natural questions, 300 negatives. "
                  "All 200 scoped4 positive refusals occurred before a key was passed to Native KV.")


def main():
    os.environ["SOURCE_DATE_EPOCH"] = "0"  # Stable PDF metadata on repeated builds.
    OUT.mkdir(parents=True, exist_ok=True)
    report.outputs.clear()
    manifest = json.loads((ARCHIVE / "MANIFEST_SHA256.json").read_bytes())
    for name, expected in manifest["outputs"].items():
        if hashlib.sha256((ARCHIVE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive hash mismatch: {name}")
    info = load(ARCHIVE / "p281_error_breakdown.json")
    memory()
    phase()
    curves()
    ablations(info)
    for path in report.outputs:
        if path.suffix in (".json", ".csv", ".tex"):
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["outputs"][path.name]:
                raise ValueError(f"Table mismatch: {path.name}")
        elif path.suffix == ".png":
            with Image.open(path) as actual, Image.open(ARCHIVE / path.name) as expected:
                diff = ImageChops.difference(actual.convert("RGBA"), expected.convert("RGBA"))
                if actual.size != expected.size or diff.getbbox(alpha_only=False):
                    raise ValueError(f"Pixel mismatch: {path.name}")
    print("Verified 21 archived files, 12 regenerated tables and 4 PNG pixel arrays.")
    print("Regenerated 4 PDF figures in build/.")


if __name__ == "__main__":
    main()
