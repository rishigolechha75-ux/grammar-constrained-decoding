"""Turn the raw benchmark JSON into reports/summary.json and two charts.

Usage: python -m bench.summarise
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ENGINES = ["gramask", "xgrammar", "llguidance"]
ABLATIONS = ["gramask-no-summaries", "gramask-shared-cache"]
COLORS = {"gramask": "#257de0", "xgrammar": "#f47230", "llguidance": "#00b894"}


def compiled(row: dict, engine: str) -> bool:
    if engine == "gramask":
        return row["gramask_status"] in ("ok", "walk-unfinished")
    e = row["engines"].get(engine, {})
    return "error" not in e


def pct(values, q) -> float:
    return float(np.percentile(values, q)) if len(values) else float("nan")


def summarise_bench(data: dict) -> dict:
    rows = data["rows"]
    out: dict = {"schemas": len(rows), "per_subset": data["per_subset"],
                 "tokenizer": data["tokenizer"]}
    coverage = {}
    for engine in ENGINES:
        by_subset = {}
        for subset in data["subsets"]:
            sub = [r for r in rows if r["subset"] == subset]
            by_subset[subset] = sum(compiled(r, engine) for r in sub) / len(sub)
        coverage[engine] = {"overall": sum(compiled(r, engine) for r in rows) / len(rows),
                            "by_subset": by_subset}
    out["coverage"] = coverage

    walked = [r for r in rows if r["gramask_status"] == "ok"]
    out["soundness"] = {"walks": len(walked), "valid": sum(r["valid"] for r in walked),
                        "unfinished_walks": sum(r["gramask_status"] == "walk-unfinished"
                                                for r in rows)}
    reasons = Counter(r["gramask_status"].split(":")[1].strip() if ":" in r["gramask_status"]
                      else r["gramask_status"] for r in rows
                      if r["gramask_status"] not in ("ok", "walk-unfinished"))
    out["gramask_failures"] = dict(reasons.most_common())

    # Timing on schemas where every engine compiled and replayed the walk.
    common = [r for r in walked if all("mask_s" in r["engines"].get(e, {})
                                       for e in ENGINES + ABLATIONS)]
    out["common_schemas"] = len(common)
    out["common_tokens"] = sum(len(r["engines"]["gramask"]["mask_s"]) for r in common)
    timing = {}
    for engine in ENGINES + ABLATIONS:
        comp = [r["engines"][engine]["compile_s"] * 1e3 for r in common]
        masks = np.concatenate([r["engines"][engine]["mask_s"] for r in common]) * 1e3
        first = [r["engines"][engine]["mask_s"][0] * 1e3 for r in common]
        ttfm = [c + f for c, f in zip(comp, first, strict=True)]
        timing[engine] = {
            "compile_ms_p50": pct(comp, 50), "compile_ms_p90": pct(comp, 90),
            "compile_ms_max": float(max(comp)),
            "mask_ms_p50": pct(masks, 50), "mask_ms_p99": pct(masks, 99),
            "mask_ms_mean": float(masks.mean()), "mask_ms_max": float(masks.max()),
            "time_to_first_mask_ms_p50": pct(ttfm, 50),
            "time_to_first_mask_ms_p90": pct(ttfm, 90),
        }
    out["timing"] = timing

    agreement = {}
    for engine in ["xgrammar", "llguidance", *ABLATIONS]:
        reps = [r["engines"][engine] for r in walked if "mask_s" in r["engines"].get(engine, {})]
        steps = sum(len(e["mask_s"]) for e in reps)
        mism = sum(e["mismatched_steps"] for e in reps)
        agreement[engine] = {
            "schemas": len(reps),
            "steps": steps,
            "identical_mask_steps": steps - mism,
            "identical_fraction": (steps - mism) / steps if steps else float("nan"),
            "schemas_fully_identical": sum(e["mismatched_steps"] == 0 for e in reps),
            "rejected_gramask_sequence": sum(not e["accepted"] for e in reps),
            "tokens_only_in_engine": sum(e["extra_tokens"] for e in reps),
            "tokens_only_in_gramask": sum(e["missing_tokens"] for e in reps),
        }
    out["agreement_with_gramask"] = agreement
    return out


def summarise_generation(data: dict) -> dict:
    rows = data["rows"]
    out = {"model": data["model"], "schemas": len(rows), "max_new_tokens": data["max_new_tokens"]}
    for mode in ("unconstrained", "constrained"):
        g = [r[mode] for r in rows]
        tokens = sum(x["tokens"] for x in g)
        seconds = sum(x["seconds"] for x in g)
        out[mode] = {
            "parses": sum(x["parses"] for x in g),
            "valid": sum(x["valid"] for x in g),
            "hit_limit": sum(x["hit_limit"] for x in g),
            "tokens": tokens,
            "tokens_per_s": tokens / seconds,
            "mask_share_of_time": sum(x["mask_seconds"] for x in g) / seconds,
        }
    return out


def charts(bench: dict, raw: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    subsets = raw["subsets"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.26
    x = np.arange(len(subsets))
    for i, engine in enumerate(ENGINES):
        vals = [bench["coverage"][engine]["by_subset"][s] * 100 for s in subsets]
        ax.bar(x + (i - 1) * width, vals, width - 0.03, color=COLORS[engine], label=engine)
    ax.set_xticks(x, [s.replace("_", " ") for s in subsets])
    ax.set_ylabel("schemas compiled (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path / "coverage.png", dpi=150)
    plt.close(fig)

    walked = [r for r in raw["rows"] if r["gramask_status"] == "ok"]
    common = [r for r in walked if all("mask_s" in r["engines"].get(e, {}) for e in ENGINES)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for engine in ENGINES:
        ms = np.sort(np.concatenate([r["engines"][engine]["mask_s"] for r in common]) * 1e3)
        ax.plot(ms, np.arange(1, len(ms) + 1) / len(ms), color=COLORS[engine], linewidth=2,
                label=engine)
    ax.set_xscale("log")
    ax.set_xlabel("per-token mask time (ms, log scale)")
    ax.set_ylabel("fraction of tokens")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path / "mask_latency_cdf.png", dpi=150)
    plt.close(fig)


def main() -> None:
    reports = Path("reports")
    raw = json.loads((reports / "schemabench.json").read_text())
    summary = {"schemabench": summarise_bench(raw)}
    gen_path = reports / "generation.json"
    if gen_path.exists():
        summary["generation"] = summarise_generation(json.loads(gen_path.read_text()))
    (reports / "summary.json").write_text(json.dumps(summary, indent=2))
    charts(summary["schemabench"], raw, reports)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
