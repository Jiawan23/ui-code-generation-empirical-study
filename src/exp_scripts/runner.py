"""Core execution loop for metadata-centric Figma2Code experiments."""

from __future__ import annotations

import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import pandas as pd

from .common import (
    ChatRecordingLLM,
    DryRunLLM,
    ExperimentRunConfig,
    flatten_result,
    iter_sample_dirs,
    parse_setting_args,
    prepare_sample_cache,
    resolve_experiment_identity,
    write_json,
    write_text,
)
from .evaluation import evaluate_html_basic
from .rq_plan import build_run_configs
from ..configs.models import MODELS
from ..configs.paths import EXPERIMENT_CACHE_DIR, EXPERIMENTS_DIR, SAMPLES_SMALL_DIR, ensure_output_dirs
from ..generation.metadata import (
    MetadataCentricGeneration,
    build_generation_payload,
    get_generation_setting,
)
from ..llm.base import BaseLLM
from ..llm.openrouter import count_message_tokens, create_llm
from ..utils.console_logger import create_progress, logger
from ..utils.parsing import parse_output


COMPACT_RESULT_FILE_FIELDS = (
    "sample_id",
    "setting_id",
    "model_name",
    "generation_failed",
    "failure_reason",
    "metadata_chars",
    "approx_metadata_tokens",
    "metrics",
    "generation_time_sec",
    "created_at",
)


def estimate_text_tokens(text: str, model_id: str) -> int:
    """Estimate text tokens using the same message counter as OpenRouter calls."""
    if not text:
        return 0
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": text}],
        }
    ]
    text_tokens, _ = count_message_tokens(messages, model=model_id)
    return int(text_tokens)


def _generation_failed_value(result: Dict[str, Any]) -> bool:
    """Read the result failure flag."""
    return bool(result.get("generation_failed", False))


def compact_result_file_record(
    result: Dict[str, Any],
    sample_id: str,
    setting_id: str,
    model_name: str,
) -> Dict[str, Any]:
    """Return the compact JSON payload stored at exp_json_path."""
    return {
        "sample_id": sample_id,
        "setting_id": setting_id,
        "model_name": model_name,
        "generation_failed": _generation_failed_value(result),
        "failure_reason": result.get("failure_reason", ""),
        "metadata_chars": result.get("metadata_chars"),
        "approx_metadata_tokens": result.get("approx_metadata_tokens"),
        "metrics": result.get("metrics", {}),
        "generation_time_sec": result.get("generation_time_sec"),
        "created_at": result.get("created_at"),
    }


def write_result_file(path: Path, result: Dict[str, Any], config: ExperimentRunConfig) -> None:
    """Write only the compact result fields to the per-run JSON artifact."""
    write_json(
        path,
        compact_result_file_record(
            result,
            sample_id=config.sample_id,
            setting_id=config.setting_id,
            model_name=config.model_name,
        ),
    )


def _runtime_row_from_result_file(
    record: Dict[str, Any],
    config: ExperimentRunConfig,
    exp_json: Path,
    source_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Add runner-only columns to a compact result-file record."""
    row = dict(record)
    row["generation_failed"] = _generation_failed_value(record)
    row["_result_name"] = config.result_name
    row["_exp_json_path"] = str(exp_json)
    if source_json is not None:
        row["_source_json_path"] = str(source_json)
        row["_fresh_result_file"] = True
    return row


def compact_result_csv_row(result: Dict[str, Any], config: ExperimentRunConfig) -> Dict[str, Any]:
    """Return the compact flattened row stored in results.csv."""
    return flatten_result(
        compact_result_file_record(
            result,
            sample_id=config.sample_id,
            setting_id=config.setting_id,
            model_name=config.model_name,
        )
    )


def _candidate_result_json_paths(exp_sample_dir: Path, config: ExperimentRunConfig) -> list[Path]:
    """Return source candidates for fresh-result-file updates."""
    target = exp_sample_dir / f"{config.result_name}.json"
    candidates = [target]
    if config.setting_id == "B0":
        legacy_r0 = exp_sample_dir / f"{config.model_name}__R0.json"
        if legacy_r0 not in candidates:
            candidates.append(legacy_r0)
    return candidates


def prepare_sample_cache_once(
    sample_dir: Path,
    cache_sample_dir: Path,
    cache_lock: Optional[threading.Lock] = None,
    cache_prepared_samples: Optional[set[str]] = None,
) -> None:
    """Prepare a sample cache at most once per run when a shared set is provided."""
    if cache_prepared_samples is None:
        prepare_sample_cache(sample_dir, cache_sample_dir)
    elif cache_lock is None:
        if sample_dir.name not in cache_prepared_samples:
            prepare_sample_cache(sample_dir, cache_sample_dir)
            cache_prepared_samples.add(sample_dir.name)
    else:
        with cache_lock:
            if sample_dir.name not in cache_prepared_samples:
                prepare_sample_cache(sample_dir, cache_sample_dir)
                cache_prepared_samples.add(sample_dir.name)


def run_single_config(
    sample_dir: Path,
    config: ExperimentRunConfig,
    backbone: BaseLLM,
    exp_root: Path,
    cache_root: Path,
    skip_existing: bool = True,
    no_eval: bool = False,
    allow_rule_based_transform: bool = False,
    cache_lock: Optional[threading.Lock] = None,
    cache_prepared_samples: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Run one sample/setting generation and write artifacts."""
    cache_sample_dir = cache_root / config.sample_id
    exp_sample_dir = exp_root / config.sample_id
    cache_html = cache_sample_dir / f"{config.result_name}.html"
    exp_html = exp_sample_dir / f"{config.result_name}.html"
    exp_repr = exp_sample_dir / f"{config.result_name}.txt"
    exp_chat = exp_sample_dir / f"{config.result_name}__chat.json"
    exp_json = exp_sample_dir / f"{config.result_name}.json"
    render_path = exp_sample_dir / f"{config.result_name}.png"

    if skip_existing and exp_html.exists():
        try:
            existing_result = json.loads(exp_json.read_text(encoding="utf-8"))
            if isinstance(existing_result, dict):
                result = compact_result_file_record(
                    existing_result,
                    sample_id=config.sample_id,
                    setting_id=config.setting_id,
                    model_name=config.model_name,
                )
                result["_skipped_existing"] = True
                return result
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return {
            "sample_id": config.sample_id,
            "setting_id": config.setting_id,
            "model_name": config.model_name,
            "generation_failed": False,
            "failure_reason": "",
            "metadata_chars": None,
            "approx_metadata_tokens": None,
            "metrics": {},
            "generation_time_sec": None,
            "created_at": None,
            "_skipped_existing": True,
        }

    prepare_sample_cache_once(
        sample_dir=sample_dir,
        cache_sample_dir=cache_sample_dir,
        cache_lock=cache_lock,
        cache_prepared_samples=cache_prepared_samples,
    )
    exp_sample_dir.mkdir(parents=True, exist_ok=True)

    model_id = MODELS[config.model_name]["model"]
    recording_backbone = ChatRecordingLLM(backbone)
    generation_started: Optional[float] = None
    result: Dict[str, Any] = {
        "sample_id": config.sample_id,
        "setting_id": config.setting_id,
        "model_name": config.model_name,
        "generation_failed": False,
        "failure_reason": "",
        "metadata_chars": None,
        "approx_metadata_tokens": None,
        "metrics": {},
        "generation_time_sec": None,
        "created_at": None,
    }

    try:
        generation_started = time.perf_counter()
        payload = build_generation_payload(
            cache_sample_dir,
            config.setting_id,
            transform_backbone=recording_backbone,
            transform_mode=config.transform_mode,
            allow_rule_based_transform=allow_rule_based_transform,
        )
        result["metadata_chars"] = payload["metadata_chars"]
        result["approx_metadata_tokens"] = estimate_text_tokens(payload["metadata_text"], model_id)
        write_text(exp_repr, payload["metadata_text"])

        generator = MetadataCentricGeneration(
            config.setting_id,
            transform_mode=config.transform_mode,
            allow_rule_based_transform=allow_rule_based_transform,
        )
        html_text = generator.generate_from_payload(payload, recording_backbone)
        parse_output(html_text)
        write_text(exp_html, html_text)
        result["generation_time_sec"] = round(time.perf_counter() - generation_started, 4)
        if no_eval:
            result["metrics"] = evaluate_html_basic(exp_html, cache_sample_dir, render_path, no_eval=no_eval)
        else:
            try:
                shutil.copy2(exp_html, cache_html)
                result["metrics"] = evaluate_html_basic(cache_html, cache_sample_dir, render_path, no_eval=no_eval)
            finally:
                cache_html.unlink(missing_ok=True)
    except Exception as e:
        if generation_started is not None and result["generation_time_sec"] is None:
            result["generation_time_sec"] = round(time.perf_counter() - generation_started, 4)
        result["generation_failed"] = True
        result["failure_reason"] = str(e)
        result["metrics"] = {"render_success": False, "error_tags": ["generation_failure"]}
    finally:
        result["created_at"] = datetime.now().isoformat(timespec="seconds")
        write_json(exp_chat, recording_backbone.chat_artifact())
        write_result_file(exp_json, result, config)

    return result


def evaluate_existing_config(
    sample_dir: Path,
    config: ExperimentRunConfig,
    exp_root: Path,
    cache_root: Path,
    reuse_rendered: bool = True,
    cache_lock: Optional[threading.Lock] = None,
    cache_prepared_samples: Optional[set[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate an existing generated HTML artifact without regenerating it."""
    cache_sample_dir = cache_root / config.sample_id
    exp_sample_dir = exp_root / config.sample_id
    cache_html = cache_sample_dir / f"{config.result_name}.html"
    exp_html = exp_sample_dir / f"{config.result_name}.html"
    exp_json = exp_sample_dir / f"{config.result_name}.json"
    render_path = exp_sample_dir / f"{config.result_name}.png"

    if not exp_html.exists():
        return None

    prepare_sample_cache_once(
        sample_dir=sample_dir,
        cache_sample_dir=cache_sample_dir,
        cache_lock=cache_lock,
        cache_prepared_samples=cache_prepared_samples,
    )

    result: Dict[str, Any]
    try:
        loaded = json.loads(exp_json.read_text(encoding="utf-8"))
        loaded_result = loaded if isinstance(loaded, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        loaded_result = {}

    result = compact_result_file_record(
        loaded_result,
        sample_id=config.sample_id,
        setting_id=config.setting_id,
        model_name=config.model_name,
    )

    try:
        shutil.copy2(exp_html, cache_html)
        result["metrics"] = evaluate_html_basic(
            cache_html,
            cache_sample_dir,
            render_path,
            no_eval=False,
            reuse_rendered=reuse_rendered,
        )
    except Exception as e:
        result["metrics"] = {
            "render_success": False,
            "render_error": str(e),
            "error_tags": ["generation_failure"],
        }
    finally:
        cache_html.unlink(missing_ok=True)

    write_result_file(exp_json, result, config)
    return result


def fresh_result_file_config(
    sample_dir: Path,
    config: ExperimentRunConfig,
    exp_root: Path,
) -> Optional[Dict[str, Any]]:
    """Rewrite one compact result JSON without regenerating or evaluating artifacts."""
    del sample_dir
    exp_sample_dir = exp_root / config.sample_id
    exp_json = exp_sample_dir / f"{config.result_name}.json"
    source_json = next((path for path in _candidate_result_json_paths(exp_sample_dir, config) if path.exists()), None)
    if source_json is None:
        return None
    try:
        loaded = json.loads(source_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse result JSON for refresh: {source_json}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Result JSON must contain an object: {source_json}")
    compact = compact_result_file_record(
        loaded,
        sample_id=config.sample_id,
        setting_id=config.setting_id,
        model_name=config.model_name,
    )
    write_json(exp_json, compact)
    return _runtime_row_from_result_file(compact, config, exp_json=exp_json, source_json=source_json)


def run_experiment(
    data_dir: Union[str, Path] = SAMPLES_SMALL_DIR,
    model_name: Optional[str] = None,
    exp_id: Optional[str] = None,
    settings: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    skip_existing: bool = True,
    dry_run: bool = False,
    no_eval: bool = False,
    eval_only: bool = False,
    fresh_result_file: bool = False,
    reuse_rendered: bool = True,
    prefix: str = "",
    transform_modes: Optional[Sequence[str]] = None,
    threads: int = 4,
    output_root: Path = EXPERIMENTS_DIR,
    cache_root: Path = EXPERIMENT_CACHE_DIR,
    backbone: Optional[BaseLLM] = None,
) -> pd.DataFrame:
    """Run a batch experiment and return flattened results."""
    ensure_output_dirs()
    if eval_only and exp_id is None:
        raise ValueError("--eval-only requires an existing --exp-id")
    if fresh_result_file and exp_id is None:
        raise ValueError("--fresh-result-file requires an existing --exp-id")
    if eval_only and no_eval:
        raise ValueError("--eval-only cannot be combined with --no-eval")
    if fresh_result_file and eval_only:
        raise ValueError("--fresh-result-file cannot be combined with --eval-only")
    requested_exp_id = exp_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    identity = resolve_experiment_identity(
        requested_exp_id,
        model_name=model_name,
        prefix=prefix,
        dry_run=dry_run,
    )
    model_name = identity.model_name
    exp_id = identity.exp_id
    experiment_dir_name = identity.experiment_dir_name
    sample_dirs = iter_sample_dirs(data_dir, limit=limit, exp_id=exp_id)
    setting_ids = parse_setting_args(settings, exp_id=exp_id)
    exp_root = Path(output_root) / experiment_dir_name
    cache_root = Path(cache_root)
    exp_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODELS.keys())}")

    if threads < 1:
        raise ValueError("threads must be at least 1")

    if not eval_only and not fresh_result_file and backbone is None:
        backbone = DryRunLLM() if dry_run else create_llm(model_name)

    configs = build_run_configs(
        sample_dirs,
        setting_ids,
        model_name,
        exp_id,
        experiment_dir_name=experiment_dir_name,
        transform_modes=transform_modes,
    )
    worker_count = min(threads, len(configs)) if configs else 1
    action = "Refreshing result files" if fresh_result_file else "Evaluating" if eval_only else "Running"
    logger.info(f"{action} {len(configs)} sample/setting configs with {worker_count} worker threads")
    rows_by_index: Dict[int, Dict[str, Any]] = {}
    sample_dir_by_id = {p.name: p for p in sample_dirs}
    cache_locks = {sample_id: threading.Lock() for sample_id in sample_dir_by_id}
    cache_prepared_samples: set[str] = set()

    def execute_config(index: int, config: ExperimentRunConfig) -> tuple[int, str, Optional[Dict[str, Any]]]:
        sample_dir = sample_dir_by_id[config.sample_id]
        setting = get_generation_setting(config.setting_id)
        mode_text = f"/{config.transform_mode}" if setting.requires_llm_transform else ""
        run_label = f"{config.sample_id}/{config.setting_id}{mode_text}"
        logger.info(f"{'Refreshing' if fresh_result_file else 'Evaluating' if eval_only else 'Generating'} {run_label} -> {config.result_name}")
        if fresh_result_file:
            row = fresh_result_file_config(
                sample_dir=sample_dir,
                config=config,
                exp_root=exp_root,
            )
        elif eval_only:
            row = evaluate_existing_config(
                sample_dir=sample_dir,
                config=config,
                exp_root=exp_root,
                cache_root=cache_root,
                reuse_rendered=reuse_rendered,
                cache_lock=cache_locks.get(config.sample_id) if worker_count > 1 else None,
                cache_prepared_samples=cache_prepared_samples,
            )
        else:
            if backbone is None:
                raise RuntimeError("backbone must be initialized outside eval-only mode")
            row = run_single_config(
                sample_dir=sample_dir,
                config=config,
                backbone=backbone,
                exp_root=exp_root,
                cache_root=cache_root,
                skip_existing=skip_existing,
                no_eval=no_eval,
                allow_rule_based_transform=dry_run,
                cache_lock=cache_locks.get(config.sample_id) if worker_count > 1 else None,
                cache_prepared_samples=cache_prepared_samples,
            )
        return index, run_label, row

    progress = create_progress()
    progress_task = progress.add_task(f"{action} experiment", total=len(configs), status="Preparing...")
    with progress:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(execute_config, index, config): (index, config)
                for index, config in enumerate(configs)
            }
            for future in as_completed(futures):
                index, config = futures[future]
                setting = get_generation_setting(config.setting_id)
                mode_text = f"/{config.transform_mode}" if setting.requires_llm_transform else ""
                run_label = f"{config.sample_id}/{config.setting_id}{mode_text}"
                try:
                    completed_index, completed_label, row = future.result()
                except Exception:
                    progress.update(progress_task, advance=1, status=f"Errored {run_label}")
                    raise
                if row is not None:
                    rows_by_index[completed_index] = row
                if row is None:
                    status = f"Missing {completed_label}"
                elif row.get("_skipped_existing"):
                    status = f"Skipped {completed_label}"
                elif row.get("generation_failed"):
                    status = f"Failed {completed_label}"
                elif fresh_result_file:
                    status = f"Refreshed {completed_label}"
                elif eval_only:
                    status = f"Evaluated {completed_label}"
                else:
                    status = f"Done {completed_label}"
                progress.update(progress_task, advance=1, status=status)

    indexed_rows = [(index, rows_by_index[index]) for index in range(len(configs)) if index in rows_by_index]
    df = pd.DataFrame([compact_result_csv_row(row, configs[index]) for index, row in indexed_rows])
    if not df.empty:
        df.to_csv(exp_root / "results.csv", index=False, encoding="utf-8-sig")
        write_json(
            exp_root / "run_config.json",
            {
                "data_dir": str(data_dir),
                "model_name": model_name,
                "exp_id": exp_id,
                "experiment_dir_name": experiment_dir_name,
                "prefix": identity.prefix,
                "settings": setting_ids,
                "limit": limit,
                "dry_run": dry_run,
                "no_eval": no_eval,
                "eval_only": eval_only,
                "fresh_result_file": fresh_result_file,
                "reuse_rendered": reuse_rendered if eval_only else False,
                "transform_modes": list(transform_modes) if transform_modes else None,
                "threads": threads,
                "worker_count": worker_count,
                "result_count": len(df),
                "missing_result_count": len(configs) - len(indexed_rows),
            },
        )
    return df
