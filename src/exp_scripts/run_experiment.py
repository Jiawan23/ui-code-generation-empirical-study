"""CLI facade for the Figma2Code metadata-centric experiment runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_experiment
from .common import DEFAULT_MODEL_NAME
from ..configs.models import MODELS
from ..configs.paths import LOGS_DIR, SAMPLES_SMALL_DIR
from ..generation.metadata import DEFAULT_TRANSFORM_MODES
from ..utils.console_logger import logger, setup_logging


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for metadata-centric experiments."""
    parser = argparse.ArgumentParser(description="Run metadata-centric Figma2Code experiments")
    parser.add_argument("--data-dir", default=str(SAMPLES_SMALL_DIR), help="Sample directory")
    parser.add_argument("--model", default=None, choices=list(MODELS.keys()), help=f"Model config name; defaults to parsed exp dir model or {DEFAULT_MODEL_NAME}")
    parser.add_argument("--exp-id", default=None, help="Experiment id or full [prefix]<exp-id>__<model> directory name")
    parser.add_argument("--settings", nargs="*", default=None, help="Setting IDs, e.g. B0 C1 R4 or B0,C1,R4")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--prefix", default="", help="Optional output filename prefix")
    parser.add_argument("--threads", type=int, default=4, help="Number of worker threads for sample/setting runs")
    parser.add_argument(
        "--transform-modes",
        nargs="*",
        default=None,
        choices=list(DEFAULT_TRANSFORM_MODES),
        help="Input modes for LLM intermediate-representation transforms",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip when the target experiment HTML already exists")
    parser.add_argument("--dry-run", action="store_true", help="Use a deterministic local fake LLM")
    parser.add_argument("--no-eval", action="store_true", help="Do not render/evaluate generated HTML")
    parser.add_argument("--eval-only", action="store_true", help="Re-evaluate existing generated HTML and refresh metrics/results only")
    parser.add_argument(
        "--fresh-result-file",
        action="store_true",
        help="Rewrite compact per-result JSON files without generation or evaluation",
    )
    parser.add_argument(
        "--no-reuse-rendered",
        action="store_false",
        dest="reuse_rendered",
        help="In --eval-only mode, re-render HTML instead of reusing an existing result PNG",
    )
    parser.set_defaults(reuse_rendered=True)
    return parser


def main() -> None:
    """Run the experiment CLI."""
    setup_logging(logger, output_dir=LOGS_DIR, log_name="run_experiment")
    args = build_arg_parser().parse_args()
    df = run_experiment(
        data_dir=Path(args.data_dir),
        model_name=args.model,
        exp_id=args.exp_id,
        settings=args.settings,
        limit=args.limit,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
        no_eval=args.no_eval,
        eval_only=args.eval_only,
        fresh_result_file=args.fresh_result_file,
        reuse_rendered=args.reuse_rendered,
        prefix=args.prefix,
        transform_modes=args.transform_modes,
        threads=args.threads,
    )
    logger.info(f"Finished experiment with {len(df)} result rows")


if __name__ == "__main__":
    main()
