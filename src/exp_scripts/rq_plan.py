"""RQ-aware expansion of metadata-centric experiment settings."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

from .common import ExperimentRunConfig, safe_result_name
from ..generation.metadata import (
    get_generation_setting,
    representation_input_mode_for_setting_id,
    resolve_effective_setting_id,
    setting_id_for_transform_mode,
)


def expand_setting_ids(setting_id: str, transform_modes: Optional[Sequence[str]]) -> List[str]:
    """Expand one setting into compact setting IDs, preserving M suffix semantics."""
    setting = get_generation_setting(setting_id)
    if not setting.requires_llm_transform:
        return [resolve_effective_setting_id(setting_id)]
    if not transform_modes:
        return [resolve_effective_setting_id(setting_id)]

    expanded: List[str] = []
    for mode in transform_modes:
        expanded_id = setting_id_for_transform_mode(setting_id, str(mode))
        if expanded_id not in expanded:
            expanded.append(expanded_id)
    return expanded


def build_run_configs(
    sample_dirs: Sequence[Path],
    setting_ids: Sequence[str],
    model_name: str,
    exp_id: str,
    experiment_dir_name: Optional[str] = None,
    transform_modes: Optional[Sequence[str]] = None,
) -> List[ExperimentRunConfig]:
    """Build all sample/setting/intermediate-input configs for a batch."""
    configs: List[ExperimentRunConfig] = []
    seen = set()
    for sample_dir in sample_dirs:
        for setting_id in setting_ids:
            for effective_setting_id in expand_setting_ids(setting_id, transform_modes):
                key = (sample_dir.name, effective_setting_id)
                if key in seen:
                    continue
                seen.add(key)
                transform_mode = representation_input_mode_for_setting_id(effective_setting_id)
                configs.append(
                    ExperimentRunConfig(
                        sample_id=sample_dir.name,
                        setting_id=effective_setting_id,
                        model_name=model_name,
                        result_name=safe_result_name(model_name, effective_setting_id, transform_mode=transform_mode),
                        exp_id=exp_id,
                        experiment_dir_name=experiment_dir_name or exp_id,
                        transform_mode=transform_mode,
                    )
                )
    return configs
