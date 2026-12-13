"""Shared helpers for metadata-centric experiment runners."""

from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from PIL import Image

from ..generation.metadata import (
    SETTING_BASELINE,
    SETTING_RQ1,
    SETTING_RQ2,
    SETTING_RQ3,
    list_generation_settings,
    resolve_effective_setting_id,
)
from ..llm.base import BaseLLM
from ..configs.paths import DATA_DIR, DATA_TEST_FULL_DIR, SAMPLES_DIR, SAMPLES_SMALL_DIR


@dataclass
class ExperimentRunConfig:
    """A single sample/setting/model run configuration."""

    sample_id: str
    setting_id: str
    model_name: str
    result_name: str
    exp_id: str
    experiment_dir_name: str = ""
    transform_mode: Optional[str] = None


@dataclass(frozen=True)
class ExperimentIdentity:
    """Resolved experiment identity used for output directories and setting inference."""

    exp_id: str
    model_name: str
    prefix: str
    experiment_dir_name: str


UNIMODAL_SETTINGS = {"image_only": "B1", "metadata_only": "B2"}
KNOWN_EXPERIMENT_IDS = (*UNIMODAL_SETTINGS, "baseline", "component", "representation", "granularity", "generalization")
DEFAULT_MODEL_NAME = "kimi_k2_6"
GENERALIZATION_SAMPLE_COUNT = 80
GENERALIZATION_SAMPLE_SEED = 2026
GENERALIZATION_SAMPLE_FILE = DATA_DIR / "sample_id_80.txt"


class DryRunLLM(BaseLLM):
    """A deterministic local LLM replacement used for dry-run and tests."""

    def __call__(self, prompt: str, texts_imgs: Optional[List[Any]] = None) -> str:
        if "FIGMA2CODE_RQ2_LLM_REPRESENTATION" in prompt:
            return self._transform_rq2(prompt, texts_imgs or [])
        if "FIGMA2CODE_RQ3_LLM_SEMANTIC_TREE" in prompt:
            return self._transform_rq3(prompt, texts_imgs or [])
        return self._html_response(texts_imgs or [])

    def chat(self, messages: List[dict], **kwargs) -> str:
        return self("", [])

    def _overview(self, texts_imgs: List[Any], key: str) -> Dict[str, Any]:
        for item in texts_imgs:
            if not isinstance(item, str) or not item.strip().startswith("{"):
                continue
            try:
                data = json.loads(item)
            except json.JSONDecodeError:
                continue
            if isinstance(data.get(key), dict):
                return data[key]
            if isinstance(data.get("input_overview"), dict):
                return data["input_overview"]
        return {}

    def _html_response(self, texts_imgs: List[Any]) -> str:
        overview = self._overview(texts_imgs, "input_overview")
        sample_id = overview.get("sample_id", "unknown")
        setting_id = overview.get("setting_id", "dry")
        transform_mode = overview.get("transform_mode") or "direct"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <script src="https://cdn.tailwindcss.com"></script>
  <title>Dry Run {sample_id} {setting_id}</title>
</head>
<body class="min-h-screen bg-slate-50 text-slate-900">
  <main class="mx-auto flex min-h-screen max-w-5xl flex-col gap-6 p-6 sm:p-10">
    <section class="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
      <p class="text-xs font-semibold uppercase tracking-wide text-slate-500">Figma2Code dry run</p>
      <h1 class="mt-3 text-2xl font-bold">{sample_id}</h1>
      <p class="mt-2 text-sm text-slate-600">Generated for setting {setting_id} with intermediate representation input mode {transform_mode}.</p>
    </section>
  </main>
</body>
</html>"""

    def _transform_rq2(self, prompt: str, texts_imgs: List[Any]) -> str:
        overview = self._overview(texts_imgs, "metadata_transform")
        setting_id = overview.get("setting_id", "R4")
        mode = overview.get("representation_input_mode", overview.get("transform_mode", "metadata_only"))
        if setting_id == "R5":
            representation = (
                f"# Dry-run Markdown representation\n\n"
                f"- Setting: `{setting_id}`\n"
                f"- Transform mode: `{mode}`\n"
                "- Source: metadata fixture\n"
            )
        else:
            representation = (
                "Dry-run natural-language representation. "
                f"Setting {setting_id} was transformed with {mode}. "
                "The downstream generator should preserve layout, text, style, and assets."
            )
        return json.dumps({"representation": representation}, ensure_ascii=False)

    def _transform_rq3(self, prompt: str, texts_imgs: List[Any]) -> str:
        overview = self._overview(texts_imgs, "metadata_transform")
        setting_id = overview.get("setting_id", "G1")
        mode = overview.get("representation_input_mode", overview.get("transform_mode", "metadata_only"))
        depth = {"G1": 1, "G2": 2, "G3": 3}.get(setting_id, 1)
        source_metadata: Dict[str, Any] = {}
        for item in texts_imgs:
            if not isinstance(item, str) or not item.strip().startswith("{"):
                continue
            try:
                parsed = json.loads(item)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and isinstance(parsed.get("document"), dict):
                source_metadata = parsed
                break

        source_root = source_metadata.get("document", {}) if isinstance(source_metadata, dict) else {}
        root_id = source_root.get("id") if isinstance(source_root, dict) else None
        root_bbox = source_root.get("absoluteBoundingBox") if isinstance(source_root, dict) else None
        asset_refs = source_metadata.get("asset_manifest", []) if isinstance(source_metadata, dict) else []
        if not isinstance(asset_refs, list):
            asset_refs = []
        asset_evidence = [
            {
                "imageRef": ref,
                "source_node_id": root_id,
                "source_bbox": root_bbox if isinstance(root_bbox, dict) else None,
            }
            for ref in asset_refs[:5]
        ]
        semantic_tree = {
            "semantic_tree_depth": depth,
            "document": {
                "semantic_type": "container",
                "name": "dry-run root",
                "source_node_ids": [root_id] if root_id else [],
                "bbox": root_bbox if isinstance(root_bbox, dict) else None,
                "asset_evidence": asset_evidence,
                "children": [
                    {
                        "semantic_type": "content",
                        "name": f"{setting_id} {mode}",
                        "source_node_ids": [root_id] if root_id else [],
                        "bbox": root_bbox if isinstance(root_bbox, dict) else None,
                        "asset_evidence": asset_evidence,
                        "summary": "Synthetic semantic group for test mode.",
                    }
                ],
            },
            "summary": {"node_count": 1, "transform_mode": mode},
        }
        return json.dumps(semantic_tree, ensure_ascii=False)


def _serialize_prompt_content(texts_imgs: Optional[List[Any]]) -> str:
    """Serialize multimodal user content for reproducible chat logging."""
    lines: List[str] = []
    for index, item in enumerate(texts_imgs or [], start=1):
        if isinstance(item, str):
            lines.append(f"## User Content {index}\n{item}")
        elif isinstance(item, Image.Image):
            lines.append(
                "## User Content "
                f"{index}\n[Image: mode={item.mode}, size={item.size[0]}x{item.size[1]}]"
            )
        else:
            lines.append(f"## User Content {index}\n[{type(item).__name__}]")
    return "\n\n".join(lines)


def serialize_llm_prompt(prompt: str, texts_imgs: Optional[List[Any]] = None) -> str:
    """Return a text transcript of the prompt and user content sent to an LLM."""
    user_content = _serialize_prompt_content(texts_imgs)
    if user_content:
        return f"# System Prompt\n{prompt}\n\n# User Content\n{user_content}"
    return f"# System Prompt\n{prompt}"


class ChatRecordingLLM(BaseLLM):
    """Wrap an LLM and retain Transform/Generation prompt-response transcripts."""

    def __init__(self, backbone: BaseLLM):
        self.backbone = backbone
        self.records: Dict[str, Dict[str, str]] = {
            "Transform": {"Prompt": "", "Response": ""},
            "Generation": {"Prompt": "", "Response": ""},
        }

    @staticmethod
    def _stage_for_prompt(prompt: str) -> str:
        if "FIGMA2CODE_RQ2_LLM_REPRESENTATION" in prompt:
            return "Transform"
        if "FIGMA2CODE_RQ3_LLM_SEMANTIC_TREE" in prompt:
            return "Transform"
        return "Generation"

    def __call__(self, prompt: str, texts_imgs: Optional[List[Any]] = None) -> str:
        stage = self._stage_for_prompt(prompt)
        self.records[stage]["Prompt"] = serialize_llm_prompt(prompt, texts_imgs)
        try:
            response = self.backbone(prompt=prompt, texts_imgs=texts_imgs)
        except Exception as exc:
            self.records[stage]["Response"] = f"__ERROR__: {type(exc).__name__}: {exc}"
            raise
        self.records[stage]["Response"] = response
        return response

    def chat(self, messages: List[dict], **kwargs) -> str:
        self.records["Generation"]["Prompt"] = json.dumps(messages, ensure_ascii=False, indent=2)
        try:
            response = self.backbone.chat(messages, **kwargs)
        except Exception as exc:
            self.records["Generation"]["Response"] = f"__ERROR__: {type(exc).__name__}: {exc}"
            raise
        self.records["Generation"]["Response"] = response
        return response

    def chat_artifact(self) -> Dict[str, Dict[str, str]]:
        """Return the JSON-serializable chat artifact shape."""
        return {
            "Transform": dict(self.records["Transform"]),
            "Generation": dict(self.records["Generation"]),
        }


def parse_setting_args(settings: Optional[Sequence[str]], exp_id: Optional[str] = None) -> List[str]:
    """Parse CLI setting arguments, accepting spaces or comma-separated lists."""
    if not settings:
        exp_key = (exp_id or "").lower()
        if exp_key in UNIMODAL_SETTINGS:
            return [UNIMODAL_SETTINGS[exp_key]]
        if "baseline" in exp_key:
            return list_generation_settings([SETTING_BASELINE])
        if "component" in exp_key:
            return list_generation_settings([SETTING_RQ1])
        if "representation" in exp_key:
            return list_generation_settings([SETTING_RQ2])
        if "granularity" in exp_key:
            return list_generation_settings([SETTING_RQ3])
        if "generalization" in exp_key:
            return ["B0", "C1", "C2", "C3", "C4", "C5", "C6", "R1", "R5", "R5M", "G1", "G2","G3", "G3M"]
        return list_generation_settings([SETTING_BASELINE, SETTING_RQ1, SETTING_RQ2, SETTING_RQ3])
    result: List[str] = []
    for item in settings:
        for part in str(item).split(","):
            part = part.strip().upper()
            if part:
                result.append(resolve_effective_setting_id(part))
    return result


def _same_path(left: Union[str, Path], right: Union[str, Path]) -> bool:
    try:
        return Path(left).resolve() == Path(right).resolve()
    except Exception:
        return Path(left) == Path(right)


def infer_experiment_id(name: str) -> str:
    """Infer the base experiment ID from a plain or full output directory name."""
    text = str(name or "").strip()
    has_model_suffix = "__" in text
    left = text.rsplit("__", 1)[0] if has_model_suffix else text
    lowered = left.lower()
    if lowered in KNOWN_EXPERIMENT_IDS:
        return lowered
    for exp_id in KNOWN_EXPERIMENT_IDS:
        idx = lowered.find(exp_id)
        if idx >= 0 and (idx > 0 or has_model_suffix):
            return exp_id
    return left or "experiment"


def infer_prefix(name: str, exp_id: str) -> str:
    """Return the prefix before an inferred experiment ID."""
    left = str(name or "").strip()
    if "__" in left:
        left = left.rsplit("__", 1)[0]
    lowered = left.lower()
    idx = lowered.find(exp_id.lower())
    return left[:idx] if idx > 0 else ""


def infer_model_from_experiment_name(name: str) -> Optional[str]:
    """Infer the model suffix from a full experiment directory name."""
    text = str(name or "").strip()
    if "__" not in text:
        return None
    suffix = text.rsplit("__", 1)[1].strip()
    return suffix or None


def ensure_test_prefix(prefix: str, dry_run: bool = False) -> str:
    """Auto-add test_ when a test run has no test marker in its prefix."""
    prefix = prefix or ""
    if dry_run and "test" not in prefix.lower():
        return f"test_{prefix}"
    return prefix


def safe_experiment_dir_name(exp_id: str, model_name: str, prefix: str = "") -> str:
    """Build the canonical experiment output directory name."""
    raw = f"{prefix or ''}{exp_id}__{model_name}"
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw.strip())
    if not safe or Path(safe).name != safe:
        raise ValueError(f"Invalid experiment directory name: {raw}")
    return safe


def resolve_experiment_identity(
    exp_id: Optional[str],
    model_name: Optional[str],
    prefix: str = "",
    dry_run: bool = False,
) -> ExperimentIdentity:
    """Resolve base exp-id, model, prefix, and canonical output directory."""
    requested = exp_id or "experiment"
    inferred_exp_id = infer_experiment_id(requested)
    inferred_prefix = infer_prefix(requested, inferred_exp_id)
    resolved_model = model_name or infer_model_from_experiment_name(requested) or DEFAULT_MODEL_NAME
    resolved_prefix = prefix if prefix else inferred_prefix
    resolved_prefix = ensure_test_prefix(resolved_prefix, dry_run=dry_run)
    return ExperimentIdentity(
        exp_id=inferred_exp_id,
        model_name=resolved_model,
        prefix=resolved_prefix,
        experiment_dir_name=safe_experiment_dir_name(inferred_exp_id, resolved_model, resolved_prefix),
    )


def _read_sample_id_file(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_sample_id_file(path: Path, sample_ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sample_ids) + "\n", encoding="utf-8")


def select_generalization_sample_dirs(
    samples: Sequence[Path],
    sample_id_file: Path = GENERALIZATION_SAMPLE_FILE,
    sample_count: int = GENERALIZATION_SAMPLE_COUNT,
    seed: int = GENERALIZATION_SAMPLE_SEED,
) -> List[Path]:
    """Select or load the deterministic 80-sample generalization subset."""
    by_id = {path.name: path for path in samples}
    if sample_id_file.exists():
        selected_ids = _read_sample_id_file(sample_id_file)
    else:
        if len(samples) < sample_count:
            raise ValueError(f"Need at least {sample_count} samples for generalization, found {len(samples)}")
        rng = random.Random(seed)
        selected_ids = rng.sample(sorted(by_id), sample_count)
        _write_sample_id_file(sample_id_file, selected_ids)
    missing = [sample_id for sample_id in selected_ids if sample_id not in by_id]
    if missing:
        raise ValueError(f"Generalization sample id file references missing samples: {missing[:5]}")
    return [by_id[sample_id] for sample_id in selected_ids]


def iter_sample_dirs(
    data_dir: Union[str, Path],
    limit: Optional[int] = None,
    exp_id: Optional[str] = None,
    generalization_sample_file: Path = GENERALIZATION_SAMPLE_FILE,
) -> List[Path]:
    """Return sorted sample directories that contain processed_metadata.json."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    samples = sorted([p for p in data_dir.iterdir() if p.is_dir() and (p / "processed_metadata.json").exists()])
    if "generalization" in (exp_id or "").lower() and _same_path(data_dir, DATA_TEST_FULL_DIR):
        samples = select_generalization_sample_dirs(samples, sample_id_file=generalization_sample_file)
    if limit is not None:
        samples = samples[:limit]
    return samples


def safe_result_name(model_name: str, setting_id: str, prefix: str = "", transform_mode: Optional[str] = None) -> str:
    """Build a filesystem-safe result name."""
    model_part = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name.strip())
    setting_part = re.sub(r"[^A-Za-z0-9_.-]+", "_", setting_id.strip())
    parts = [f"{prefix}{model_part}", setting_part]
    return "__".join(parts)


def copy_file_if_exists(src: Path, dst: Path) -> None:
    """Copy a file if present."""
    if src.exists() and src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def prepare_sample_cache(sample_dir: Path, cache_sample_dir: Path) -> None:
    """Copy reusable sample assets and metadata into cache."""
    cache_sample_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("processed_metadata.json", "raw.json", "report.json", "root.png", "resized_root.png"):
        copy_file_if_exists(sample_dir / filename, cache_sample_dir / filename)
    assets_src = sample_dir / "assets"
    assets_dst = cache_sample_dir / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, assets_dst, dirs_exist_ok=True)


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 text to a path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: Dict[str, Any]) -> None:
    """Write a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def flatten_result(row: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a run result for CSV/dataframe outputs."""
    flat = {k: v for k, v in row.items() if k != "metrics"}
    metrics = row.get("metrics", {})
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(value, (dict, list)):
                flat[key] = json.dumps(value, ensure_ascii=False)
            else:
                flat[key] = value
    return flat
