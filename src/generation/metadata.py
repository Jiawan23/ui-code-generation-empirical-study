"""Facade for metadata-centric generation settings.

The implementation is split by research question:

- ``metadata_rq1.py``: component ablation settings.
- ``metadata_rq2.py``: equivalent representation formats and LLM transforms.
- ``metadata_rq3.py``: semantic-tree granularity and LLM transforms.
- ``metadata_common.py``: shared loading, traversal, and prompt helpers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image

from .base import BaseGeneration, OutputParsingError
from .metadata_common import (
    DEFAULT_TRANSFORM_MODE,
    DEFAULT_TRANSFORM_MODES,
    SETTING_BASELINE,
    SETTING_RQ1,
    SETTING_RQ2,
    SETTING_RQ3,
    TRANSFORM_METADATA_ONLY,
    TRANSFORM_METADATA_PLUS_IMAGE,
    COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION,
    GenerationSetting,
    build_core_metadata,
    compact_json,
    load_processed_metadata,
    load_reference_image,
    validate_transform_mode,
)
from .metadata_rq1 import RQ1_SETTINGS, process_rq1_metadata
from .metadata_rq2 import RQ2_SETTINGS, process_rq2_metadata, serialize_rq2_metadata
from .metadata_rq3 import RQ3_SETTINGS, process_rq3_metadata, serialize_rq3_metadata
from ..llm.base import BaseLLM
from ..utils.parsing import parse_output


BASELINE_SETTINGS: Dict[str, GenerationSetting] = {
    "B0": GenerationSetting(
        "B0",
        SETTING_BASELINE,
        "compact core JSON baseline",
        description="Compact core metadata serialized as JSON.",
    )
}

GENERATION_SETTINGS: Dict[str, GenerationSetting] = {
    **BASELINE_SETTINGS,
    "B1": GenerationSetting("B1", "unimodal", "image only"),
    "B2": GenerationSetting("B2", "unimodal", "compact core JSON only"),
    **RQ1_SETTINGS,
    **RQ2_SETTINGS,
    **RQ3_SETTINGS,
}


def resolve_base_setting_id(setting_id: str) -> str:
    """Return the base setting ID, stripping multimodal alias suffixes when valid."""
    sid = setting_id.upper()
    if sid in GENERATION_SETTINGS:
        return sid
    if sid.endswith("M"):
        base_id = sid[:-1]
        base = GENERATION_SETTINGS.get(base_id)
        if base and base.requires_llm_transform:
            return base_id
    available = ", ".join(list_generation_settings())
    raise ValueError(f"Unknown generation setting: {setting_id}. Available: {available}")


def is_multimodal_setting_id(setting_id: str) -> bool:
    """Whether the setting ID denotes metadata+image intermediate representation input."""
    sid = setting_id.upper()
    if not sid.endswith("M"):
        return False
    base_id = sid[:-1]
    base = GENERATION_SETTINGS.get(base_id)
    return bool(base and base.requires_llm_transform)


def setting_id_for_transform_mode(setting_id: str, transform_mode: Optional[str]) -> str:
    """Return the compact setting ID that encodes an intermediate transform mode."""
    base_id = resolve_base_setting_id(setting_id)
    setting = GENERATION_SETTINGS[base_id]
    if not setting.requires_llm_transform:
        return base_id
    mode = validate_transform_mode(transform_mode)
    if mode == TRANSFORM_METADATA_PLUS_IMAGE:
        return f"{base_id}M"
    return base_id


def resolve_effective_setting_id(setting_id: str, transform_mode: Optional[str] = None) -> str:
    """Resolve a requested setting plus optional mode into a compact effective setting ID."""
    base_id = resolve_base_setting_id(setting_id)
    setting = GENERATION_SETTINGS[base_id]
    if not setting.requires_llm_transform:
        return base_id
    if transform_mode is not None:
        return setting_id_for_transform_mode(base_id, transform_mode)
    return f"{base_id}M" if is_multimodal_setting_id(setting_id) else base_id


def representation_input_mode_for_setting_id(
    setting_id: str,
    transform_mode: Optional[str] = None,
) -> Optional[str]:
    """Return the transform input mode encoded by a setting ID, if any."""
    base_id = resolve_base_setting_id(setting_id)
    setting = GENERATION_SETTINGS[base_id]
    if not setting.requires_llm_transform:
        return None
    if transform_mode is not None:
        return validate_transform_mode(transform_mode)
    return TRANSFORM_METADATA_PLUS_IMAGE if is_multimodal_setting_id(setting_id) else TRANSFORM_METADATA_ONLY


def list_generation_settings(families: Optional[Sequence[str]] = None) -> List[str]:
    """Return supported generation setting IDs in deterministic order."""
    family_set = {family.lower() for family in families} if families else None
    ids: List[str] = []
    for setting_id, setting in GENERATION_SETTINGS.items():
        if family_set:
            if setting.family.lower() not in family_set:
                continue
        ids.append(setting_id)
        if setting.requires_llm_transform:
            ids.append(f"{setting_id}M")
    return ids


def get_generation_setting(setting_id: str) -> GenerationSetting:
    """Return a generation setting by ID."""
    return GENERATION_SETTINGS[resolve_base_setting_id(setting_id)]


def setting_requires_transform(setting_id: str) -> bool:
    """Whether a setting needs an LLM representation transform."""
    return get_generation_setting(setting_id).requires_llm_transform


def process_metadata_for_setting(
    data: dict,
    setting: GenerationSetting,
    data_dir: Union[str, Path],
    transform_backbone: Optional[BaseLLM] = None,
    transform_mode: Optional[str] = None,
    allow_rule_based_transform: bool = False,
) -> Any:
    """Apply the setting processor to processed metadata."""
    core = build_core_metadata(data)
    if setting.family == SETTING_BASELINE or setting.setting_id == "B2":
        return core
    if setting.family == SETTING_RQ1:
        return process_rq1_metadata(core, setting)
    if setting.family == SETTING_RQ2:
        return process_rq2_metadata(
            core,
            setting,
            data_dir=data_dir,
            transform_backbone=transform_backbone,
            transform_mode=transform_mode,
            allow_rule_based_transform=allow_rule_based_transform,
        )
    if setting.family == SETTING_RQ3:
        return process_rq3_metadata(
            core,
            setting,
            data_dir=data_dir,
            transform_backbone=transform_backbone,
            transform_mode=transform_mode,
            allow_rule_based_transform=allow_rule_based_transform,
        )
    return data


def serialize_metadata(metadata: Any, setting: GenerationSetting) -> Tuple[str, str]:
    """Serialize processed metadata according to the setting."""
    if setting.family == SETTING_BASELINE or setting.setting_id == "B2":
        return "json", compact_json(metadata)
    if setting.family == SETTING_RQ2:
        return serialize_rq2_metadata(metadata, setting)
    if setting.family == SETTING_RQ3:
        return serialize_rq3_metadata(metadata, setting)
    return "json", compact_json(metadata)


def build_system_prompt(
    setting: GenerationSetting,
    transform_mode: Optional[str] = None,
    effective_setting_id: Optional[str] = None,
) -> str:
    """Build the system prompt shared by metadata-centric generation settings."""
    display_id = effective_setting_id or setting.setting_id
    comparison_scope = (
        COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION
        if setting.requires_llm_transform
        else "direct_generation"
    )
    prompt = {
        "task": (
            "Generate a complete responsive HTML document using Tailwind CSS from the provided "
            "Figma design screenshot and metadata variant."
        ),
        "study_setting": {
            "id": display_id,
            "base_id": setting.setting_id,
            "family": setting.family,
            "label": setting.label,
            "description": setting.description,
            "transform_mode": transform_mode,
            "representation_input_mode": transform_mode,
            "comparison_scope": comparison_scope,
            "llm_transform": setting.llm_transform,
        },
        "experiment_control": {
            "comparison_scope": comparison_scope,
            "transform_mode_meaning": (
                "For LLM-transformed settings, metadata_only and metadata_plus_image control only "
                "the intermediate representation construction call. They do not remove the "
                "reference screenshot from the final HTML generation call."
            ),
            "final_generation_input_policy": (
                "Final HTML generation always receives the selected metadata/representation block "
                "and the same reference screenshot."
            ),
        },
        "output": {
            "format": "html_only",
            "requirements": [
                "Return only one complete HTML document.",
                "Use Tailwind CSS from the CDN.",
                "Preserve all local asset paths exactly when metadata includes asset references.",
                "Prefer semantic HTML, flex/grid layout, responsive units, and maintainable structure.",
                "Do not hallucinate external image URLs or placeholder assets.",
            ],
        },
        "controlled_protocol": [
            "Use the screenshot as visual reference for final code generation.",
            "Use the metadata block as the authoritative source for text, assets, hierarchy, geometry, style, and semantic structure when present.",
            "When metadata is intentionally missing a component, infer from the screenshot but avoid inventing content not visible in either input.",
            "If the metadata block was produced by an LLM transform, respect its abstraction but verify visible details against the screenshot.",
        ],
    }
    if setting.setting_id in {"B1", "B2"}:
        image_only = setting.setting_id == "B1"
        source = "design screenshot" if image_only else "Figma metadata JSON"
        prompt["task"] = f"Generate a complete responsive HTML document using Tailwind CSS from the provided {source}."
        prompt["experiment_control"] = {"final_generation_input_policy": f"Only the {source} is provided."}
        prompt["controlled_protocol"] = [f"Use the {source} as the sole source for layout, content and styling."]
        if image_only:
            prompt["output"]["requirements"][2] = "No asset paths are provided. Do not invent local file paths."
    return json.dumps(prompt, ensure_ascii=False)


def build_generation_payload(
    data_dir: Union[str, Path],
    setting_id: str,
    transform_backbone: Optional[BaseLLM] = None,
    transform_mode: Optional[str] = None,
    allow_rule_based_transform: bool = False,
) -> Dict[str, Any]:
    """Build a prompt payload for a sample and setting."""
    data_dir = Path(data_dir)
    effective_setting_id = resolve_effective_setting_id(setting_id, transform_mode=transform_mode)
    base_setting_id = resolve_base_setting_id(effective_setting_id)
    setting = get_generation_setting(effective_setting_id)
    mode = representation_input_mode_for_setting_id(effective_setting_id)
    use_metadata = base_setting_id != "B1"
    use_image = base_setting_id != "B2"
    serializer_name, serialized = None, ""
    if use_metadata:
        data = load_processed_metadata(data_dir)
        processed = process_metadata_for_setting(
            data,
            setting,
            data_dir=data_dir,
            transform_backbone=transform_backbone,
            transform_mode=mode,
            allow_rule_based_transform=allow_rule_based_transform,
        )
        serializer_name, serialized = serialize_metadata(processed, setting)
    image_path, image = load_reference_image(data_dir) if use_image else (None, None)

    system_prompt = build_system_prompt(setting, transform_mode=mode, effective_setting_id=effective_setting_id)
    overview = {
        "input_overview": {
            "sample_id": data_dir.name,
            "setting_id": effective_setting_id,
            "base_setting_id": base_setting_id,
            "setting_label": setting.label,
            "metadata_serializer": serializer_name,
            "reference_image": image_path.name if image_path else None,
            "transform_mode": mode,
            "representation_input_mode": mode,
            "comparison_scope": (
                COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION
                if setting.requires_llm_transform
                else "direct_generation"
            ),
            "final_generation_uses_reference_image": use_image,
            "requires_llm_transform": setting.requires_llm_transform,
        }
    }
    texts_imgs: List[Union[str, Image.Image]] = [json.dumps(overview, ensure_ascii=False)]
    if use_metadata:
        texts_imgs.extend([f"## METADATA ({serializer_name})", serialized])
    if use_image:
        texts_imgs.extend(["## REFERENCE SCREENSHOT", image])
    return {
        "setting": setting,
        "setting_id": effective_setting_id,
        "base_setting_id": base_setting_id,
        "system_prompt": system_prompt,
        "texts_imgs": texts_imgs,
        "metadata_text": serialized,
        "metadata_serializer": serializer_name,
        "reference_image": image_path,
        "metadata_chars": len(serialized),
        "transform_mode": mode,
        "representation_input_mode": mode,
        "comparison_scope": (
            COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION
            if setting.requires_llm_transform
            else "direct_generation"
        ),
        "final_generation_uses_reference_image": use_image,
        "llm_transform": setting.llm_transform,
    }


class MetadataCentricGeneration(BaseGeneration):
    """Generate HTML from a metadata-centric RQ setting."""

    def __init__(
        self,
        setting_id: str = "B0",
        transform_mode: Optional[str] = None,
        allow_rule_based_transform: bool = False,
    ):
        self.setting_id = resolve_effective_setting_id(setting_id, transform_mode=transform_mode)
        self.base_setting_id = resolve_base_setting_id(self.setting_id)
        self.setting = get_generation_setting(self.setting_id)
        self.transform_mode = representation_input_mode_for_setting_id(self.setting_id)
        self.allow_rule_based_transform = allow_rule_based_transform

    @property
    def method_name(self) -> str:
        return f"metadata_{self.setting_id.lower()}"

    def generate_from_payload(self, payload: Dict[str, Any], backbone: BaseLLM) -> str:
        """Call the HTML generation model for a prebuilt payload."""
        raw = backbone(prompt=payload["system_prompt"], texts_imgs=payload["texts_imgs"])
        try:
            result = parse_output(raw)
        except Exception as e:
            raise OutputParsingError(f"Failed to parse model output: {e}") from e

        if isinstance(result, dict) and "html" in result:
            return result["html"]

        raise OutputParsingError(f"Unexpected output format: {type(result)}")

    def generate(
        self,
        data_dir: Union[str, Path],
        backbone: BaseLLM,
        **kwargs,
    ) -> str:
        transform_backbone = kwargs.get("transform_backbone", backbone)
        payload = build_generation_payload(
            data_dir,
            self.setting_id,
            transform_backbone=transform_backbone,
            transform_mode=kwargs.get("transform_mode", None),
            allow_rule_based_transform=kwargs.get("allow_rule_based_transform", self.allow_rule_based_transform),
        )
        return self.generate_from_payload(payload, backbone)


def metadata_generation(
    data_dir: Union[str, Path],
    backbone: BaseLLM,
    setting_id: str = "B0",
    transform_mode: Optional[str] = None,
) -> str:
    """Convenience function for metadata-centric generation."""
    return MetadataCentricGeneration(setting_id=setting_id, transform_mode=transform_mode).generate(data_dir, backbone)
