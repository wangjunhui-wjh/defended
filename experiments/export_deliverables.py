import argparse
import csv
import json
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _flatten_summary(summary):
    rows = []
    for exp_name, payload in summary.items():
        if not isinstance(payload, dict):
            continue
        for k, v in payload.items():
            if isinstance(v, (dict, list)):
                continue
            rows.append({"experiment": exp_name, "metric": k, "value": v})
    return rows


def _exp1_condition_rows(summary):
    exp1 = summary.get("exp1", {})
    rows = []
    for row in exp1.get("by_condition", []):
        rows.append(
            {
                "jpeg_q": row["jpeg_q"],
                "blur_k": row["blur_k"],
                "ism_mean": row["ism_mean"],
                "psnr_mean": row["psnr_mean"],
            }
        )
    return rows


def _exp2_rows(exp2_raw):
    rows = []
    for row in exp2_raw:
        rows.append(
            {
                "batch": row["batch"],
                "ism_sd_only": row["ism_sd_only"],
                "ism_ensemble": row["ism_ensemble"],
                "ensemble_minus_sd_only": row["ism_ensemble"] - row["ism_sd_only"],
            }
        )
    return rows


def _exp3_rows(exp3_raw):
    rows = []
    for row in exp3_raw:
        rows.append(
            {
                "batch": row["batch"],
                "style_similarity": row["style_similarity"],
                "style_distance": 1.0 - row["style_similarity"],
                "psnr": row["psnr"],
            }
        )
    return rows


def _write_manifest(results_dir: Path, tables_dir: Path):
    files = [
        "exp1_results.json",
        "exp2_results.json",
        "exp3_results.json",
        "exp4_results.json",
        "summary_metrics.json",
        "summary_table.md",
        "run_metadata.json",
        "plots/exp1_ism_by_condition.png",
        "plots/exp1_psnr_by_condition.png",
        "plots/exp2_transfer_comparison.png",
        "plots/exp3_style_psnr_scatter.png",
        "plots/exp4_perf.png",
        "exp1_defended_sample.png",
        "exp2_sd_only_sample.png",
        "exp2_ensemble_sample.png",
        "exp3_style_defended_sample.png",
        "tables/summary_metrics_flat.csv",
        "tables/exp1_condition_table.csv",
        "tables/exp2_transfer_table.csv",
        "tables/exp3_style_table.csv",
        "tables/exp4_system_perf.csv",
    ]
    existing = [f for f in files if (results_dir / f).exists()]
    lines = [
        "# Code Deliverables",
        "",
        "## Result Files Ready for Thesis Writer",
        "",
    ]
    lines += [f"- `{f}`" for f in existing]
    lines += [
        "",
        "## Suggested Usage in Chapter 4",
        "",
        "- Section 4.3 (robustness): `exp1_results.json` + `plots/exp1_*.png` + `tables/exp1_condition_table.csv`",
        "- Section 4.4 (transferability): `exp2_results.json` + `plots/exp2_transfer_comparison.png` + `tables/exp2_transfer_table.csv`",
        "- Section 4.5 (style mimicry defense): `exp3_results.json` + `plots/exp3_style_psnr_scatter.png` + `tables/exp3_style_table.csv`",
        "- Section 4.6 (system performance): `exp4_results.json` + `plots/exp4_perf.png` + `tables/exp4_system_perf.csv`",
        "",
        "## Reproduction Commands (example)",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python experiments\\run_experiments.py --proxy-vae-model models_sd15 --holdout-model models_sd2 --seed 42",
        ".\\.venv\\Scripts\\python experiments\\summarize_results.py --results-dir results",
        ".\\.venv\\Scripts\\python experiments\\export_deliverables.py --results-dir results",
        "```",
        "",
        "## Notes",
        "",
        "- Current code uses proxy-feature similarity as a practical metric approximation (ISM/style similarity surrogate).",
        "- For strict DreamBooth/LoRA black-box attack validation, add real attack-training scripts and ArcFace/LPIPS/FDFR evaluators.",
        "",
    ]
    (results_dir / "DELIVERABLES.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "summary_metrics.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run summarize_results.py first.")
    summary = _load_json(summary_path)

    _write_csv(tables_dir / "summary_metrics_flat.csv", _flatten_summary(summary))
    _write_csv(tables_dir / "exp1_condition_table.csv", _exp1_condition_rows(summary))

    exp2_path = results_dir / "exp2_results.json"
    if exp2_path.exists():
        _write_csv(tables_dir / "exp2_transfer_table.csv", _exp2_rows(_load_json(exp2_path)))

    exp3_path = results_dir / "exp3_results.json"
    if exp3_path.exists():
        _write_csv(tables_dir / "exp3_style_table.csv", _exp3_rows(_load_json(exp3_path)))

    exp4_path = results_dir / "exp4_results.json"
    if exp4_path.exists():
        _write_csv(tables_dir / "exp4_system_perf.csv", [ _load_json(exp4_path) ])

    _write_manifest(results_dir, tables_dir)
    print(f"Deliverables exported to {results_dir}")


if __name__ == "__main__":
    main()
