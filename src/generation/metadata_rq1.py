"""RQ1 metadata component ablation settings."""

from __future__ import annotations

from typing import Dict

from .ablation import (
    ablate_geometry,
    ablate_image_refs,
    ablate_name,
    ablate_structure,
    ablate_style,
    ablate_text,
)
from .metadata_common import GenerationSetting, SETTING_RQ1


RQ1_SETTINGS: Dict[str, GenerationSetting] = {
    "C1": GenerationSetting(
        "C1",
        SETTING_RQ1,
        "w/o geometry",
        processor="ablation",
        description="Remove geometry and layout coordinates.",
        ablation_func=ablate_geometry,
    ),
    "C2": GenerationSetting(
        "C2",
        SETTING_RQ1,
        "w/o style",
        processor="ablation",
        description="Remove visual style fields.",
        ablation_func=ablate_style,
    ),
    "C3": GenerationSetting(
        "C3",
        SETTING_RQ1,
        "w/o hierarchy",
        processor="ablation",
        description="Flatten hierarchy.",
        ablation_func=ablate_structure,
    ),
    "C4": GenerationSetting(
        "C4",
        SETTING_RQ1,
        "w/o assets",
        processor="ablation",
        description="Remove image and asset references.",
        ablation_func=ablate_image_refs,
    ),
    "C5": GenerationSetting(
        "C5",
        SETTING_RQ1,
        "w/o text",
        processor="ablation",
        description="Remove visible text content.",
        ablation_func=ablate_text,
    ),
    "C6": GenerationSetting(
        "C6",
        SETTING_RQ1,
        "w/o name",
        processor="ablation",
        description="Remove semantic layer/component names.",
        ablation_func=ablate_name,
    ),
}


def process_rq1_metadata(core_data: dict, setting: GenerationSetting) -> dict:
    """Apply the RQ1 component ablation for one setting."""
    if setting.processor == "ablation" and setting.ablation_func:
        # Also remove the asset_manifest and summary fields additionally
        core_data.pop("asset_manifest", None)
        core_data.pop("summary", None)
        return setting.ablation_func(core_data)
    return core_data
