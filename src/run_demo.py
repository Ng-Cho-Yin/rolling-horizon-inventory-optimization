"""Run and visualise the bundled synthetic comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from .model import load_case, run_simulation


ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, rows: list, fieldnames: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot_comparison(results: dict, output_path: Path) -> None:
    components = [
        "collection",
        "terminal_storage",
        "local_holding",
        "external_operations",
        "internal_transfer",
        "backlog",
    ]
    labels = [
        "Container\ncollection",
        "Terminal\nstorage",
        "Local\nholding",
        "External\noperations",
        "Internal\ntransfer",
        "Backlog",
    ]
    policies = list(results)
    colors = ["#4C78A8", "#F58518"]
    x_positions = list(range(len(components)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for policy_index, policy in enumerate(policies):
        summary = results[policy]
        values = [
            summary["collection"],
            summary["terminal_storage"],
            summary["local_holding"],
            summary["external_holding"]
            + summary["external_offloading"]
            + summary["external_retrieval"],
            summary["internal_transfer"],
            summary["backlog"],
        ]
        offset = (policy_index - 0.5) * width
        bars = ax.bar(
            [position + offset for position in x_positions],
            values,
            width=width,
            label=policy,
            color=colors[policy_index],
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.1f}" if value > 0.05 else "" for value in values],
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x_positions, labels)
    ax.set_ylabel("Synthetic cost units")
    ax.set_title("Synthetic policy comparison by cost component")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        "Illustrative results generated only from the public synthetic dataset.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.24)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "synthetic",
        help="Directory containing the synthetic CSV and JSON inputs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory for generated CSV and PNG outputs",
    )
    parser.add_argument(
        "--rolling-horizon",
        type=int,
        default=5,
        help="Number of days visible to the rolling-horizon policy",
    )
    parser.add_argument("--solver-message", action="store_true")
    args = parser.parse_args()

    case = load_case(args.data_dir)
    policies = {
        "One-day planning": 1,
        f"{args.rolling_horizon}-day rolling horizon": args.rolling_horizon,
    }
    summaries = {}
    all_daily_rows = []
    for policy, horizon in policies.items():
        summary, daily_rows = run_simulation(
            case, horizon_days=horizon, solver_message=args.solver_message
        )
        summaries[policy] = summary
        all_daily_rows.extend({"policy": policy, **row} for row in daily_rows)

    summary_rows = [{"policy": policy, **summary} for policy, summary in summaries.items()]
    _write_csv(
        args.output_dir / "example_summary.csv",
        summary_rows,
        list(summary_rows[0]),
    )
    _write_csv(
        args.output_dir / "example_daily_results.csv",
        all_daily_rows,
        list(all_daily_rows[0]),
    )
    _plot_comparison(summaries, args.output_dir / "example_cost_comparison.png")

    baseline = summaries["One-day planning"]["total"]
    rolling_name = f"{args.rolling_horizon}-day rolling horizon"
    rolling = summaries[rolling_name]["total"]
    improvement = 100.0 * (baseline - rolling) / baseline if baseline else 0.0

    print("Synthetic demonstration complete")
    for policy, summary in summaries.items():
        print(
            f"  {policy}: total={summary['total']:.2f}, "
            f"ending backlog={summary['ending_backlog_units']:.2f}, "
            f"solver time={summary['solve_seconds']:.2f}s"
        )
    print(f"  Illustrative cost reduction: {improvement:.1f}%")
    print(f"  Results written to: {args.output_dir}")


if __name__ == "__main__":
    main()
