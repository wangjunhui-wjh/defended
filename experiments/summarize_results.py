import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _safe_mean(values):
    return mean(values) if values else None


def summarize_exp1(data):
    psnr_vals = [x["psnr"] for x in data]
    ism_vals = [x["ism"] for x in data]
    grouped = {}
    for row in data:
        key = (row["jpeg_q"], row["blur_k"])
        grouped.setdefault(key, {"ism": [], "psnr": []})
        grouped[key]["ism"].append(row["ism"])
        grouped[key]["psnr"].append(row["psnr"])
    grouped_summary = []
    for (jpeg_q, blur_k), vals in sorted(grouped.items(), key=lambda x: (-x[0][0], x[0][1])):
        grouped_summary.append(
            {
                "jpeg_q": jpeg_q,
                "blur_k": blur_k,
                "ism_mean": _safe_mean(vals["ism"]),
                "psnr_mean": _safe_mean(vals["psnr"]),
            }
        )
    return {
        "count": len(data),
        "psnr_mean": _safe_mean(psnr_vals),
        "psnr_min": min(psnr_vals),
        "psnr_max": max(psnr_vals),
        "ism_mean": _safe_mean(ism_vals),
        "ism_min": min(ism_vals),
        "ism_max": max(ism_vals),
        "by_condition": grouped_summary,
    }


def summarize_exp2(data):
    sd_only = [x["ism_sd_only"] for x in data]
    ensemble = [x["ism_ensemble"] for x in data]
    delta = [e - s for s, e in zip(sd_only, ensemble)]
    return {
        "count": len(data),
        "ism_sd_only_mean": _safe_mean(sd_only),
        "ism_sd_only_min": min(sd_only),
        "ism_sd_only_max": max(sd_only),
        "ism_ensemble_mean": _safe_mean(ensemble),
        "ism_ensemble_min": min(ensemble),
        "ism_ensemble_max": max(ensemble),
        "ensemble_minus_sd_only_mean": _safe_mean(delta),
    }


def summarize_exp3(data):
    style_sim = [x["style_similarity"] for x in data]
    style_dist = [1.0 - x["style_similarity"] for x in data]
    psnr_vals = [x["psnr"] for x in data]
    return {
        "count": len(data),
        "style_similarity_mean": _safe_mean(style_sim),
        "style_similarity_min": min(style_sim),
        "style_similarity_max": max(style_sim),
        "style_distance_mean": _safe_mean(style_dist),
        "style_distance_min": min(style_dist),
        "style_distance_max": max(style_dist),
        "psnr_mean": _safe_mean(psnr_vals),
        "psnr_min": min(psnr_vals),
        "psnr_max": max(psnr_vals),
    }


def summarize_exp4(data):
    return data


def _plot_exp1(summary, out_dir):
    rows = summary["by_condition"]
    labels = [f"Q{r['jpeg_q']}-B{r['blur_k']}" for r in rows]
    isms = [r["ism_mean"] for r in rows]
    psnrs = [r["psnr_mean"] for r in rows]

    plt.figure(figsize=(10, 4))
    plt.bar(labels, isms)
    plt.axhline(0.2, color="red", linestyle="--", linewidth=1, label="ISM target < 0.2")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("ISM mean")
    plt.title("Exp1 ISM by JPEG/Blur")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_ism_by_condition.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.bar(labels, psnrs)
    plt.axhline(30.0, color="green", linestyle="--", linewidth=1, label="PSNR target > 30dB")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("PSNR mean (dB)")
    plt.title("Exp1 PSNR by JPEG/Blur")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp1_psnr_by_condition.png", dpi=150)
    plt.close()


def _plot_exp2(data, summary, out_dir):
    xs = list(range(len(data)))
    sd = [x["ism_sd_only"] for x in data]
    ens = [x["ism_ensemble"] for x in data]
    plt.figure(figsize=(10, 4))
    plt.plot(xs, sd, label="SD-only proxy")
    plt.plot(xs, ens, label="Heterogeneous ensemble")
    plt.ylabel("ISM on holdout")
    plt.xlabel("Sample index")
    plt.title("Exp2 Transfer Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "exp2_transfer_comparison.png", dpi=150)
    plt.close()


def _plot_exp3(data, out_dir):
    style_sim = [x["style_similarity"] for x in data]
    psnr_vals = [x["psnr"] for x in data]
    plt.figure(figsize=(6, 4))
    plt.scatter(style_sim, psnr_vals, s=18)
    plt.xlabel("Style similarity (lower better)")
    plt.ylabel("PSNR (dB)")
    plt.title("Exp3 Style Similarity vs PSNR")
    plt.tight_layout()
    plt.savefig(out_dir / "exp3_style_psnr_scatter.png", dpi=150)
    plt.close()


def _plot_exp4(summary, out_dir):
    labels = ["avg_time_sec", "peak_memory_gb"]
    vals = [summary.get("avg_time_sec"), summary.get("peak_memory_gb")]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, vals)
    plt.title("Exp4 System Performance")
    plt.tight_layout()
    plt.savefig(out_dir / "exp4_perf.png", dpi=150)
    plt.close()


def _write_markdown(summary_all, out_path):
    exp1 = summary_all.get("exp1", {})
    exp2 = summary_all.get("exp2", {})
    exp3 = summary_all.get("exp3", {})
    exp4 = summary_all.get("exp4", {})

    lines = [
        "# Experiment Summary",
        "",
        "## Overall Metrics",
        "",
        "| Experiment | Key Metrics |",
        "|---|---|",
    ]
    if exp1:
        lines.append(
            f"| Exp1 Robustness | PSNR mean={exp1['psnr_mean']:.3f} dB; ISM mean={exp1['ism_mean']:.3f} |"
        )
    if exp2:
        lines.append(
            f"| Exp2 Transfer | sd_only={exp2['ism_sd_only_mean']:.3f}; ensemble={exp2['ism_ensemble_mean']:.3f}; delta={exp2['ensemble_minus_sd_only_mean']:.3f} |"
        )
    if exp3:
        lines.append(
            f"| Exp3 Style | style_similarity={exp3['style_similarity_mean']:.3f}; style_distance={exp3['style_distance_mean']:.3f}; PSNR={exp3['psnr_mean']:.3f} dB |"
        )
    if exp4:
        lines.append(
            f"| Exp4 System | avg_time_sec={exp4.get('avg_time_sec'):.3f}; peak_memory_gb={exp4.get('peak_memory_gb'):.3f} |"
        )

    if exp1 and exp1.get("by_condition"):
        lines.extend(
            [
                "",
                "## Exp1 by Condition",
                "",
                "| JPEG Q | Blur K | ISM mean | PSNR mean |",
                "|---:|---:|---:|---:|",
            ]
        )
        for row in exp1["by_condition"]:
            lines.append(
                f"| {row['jpeg_q']} | {row['blur_k']} | {row['ism_mean']:.4f} | {row['psnr_mean']:.3f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary_all = {}

    exp1_path = results_dir / "exp1_results.json"
    if exp1_path.exists():
        exp1_data = _load_json(exp1_path)
        exp1_summary = summarize_exp1(exp1_data)
        summary_all["exp1"] = exp1_summary
        _plot_exp1(exp1_summary, plots_dir)

    exp2_path = results_dir / "exp2_results.json"
    if exp2_path.exists():
        exp2_data = _load_json(exp2_path)
        exp2_summary = summarize_exp2(exp2_data)
        summary_all["exp2"] = exp2_summary
        _plot_exp2(exp2_data, exp2_summary, plots_dir)

    exp3_path = results_dir / "exp3_results.json"
    if exp3_path.exists():
        exp3_data = _load_json(exp3_path)
        exp3_summary = summarize_exp3(exp3_data)
        summary_all["exp3"] = exp3_summary
        _plot_exp3(exp3_data, plots_dir)

    exp4_path = results_dir / "exp4_results.json"
    if exp4_path.exists():
        exp4_summary = summarize_exp4(_load_json(exp4_path))
        summary_all["exp4"] = exp4_summary
        _plot_exp4(exp4_summary, plots_dir)

    (results_dir / "summary_metrics.json").write_text(
        json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_markdown(summary_all, results_dir / "summary_table.md")
    print(f"Summary saved to {results_dir}")


if __name__ == "__main__":
    main()
