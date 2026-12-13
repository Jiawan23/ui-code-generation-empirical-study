"""Shared metadata utilities for metadata-centric generation settings."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

from PIL import Image

from .base import InputValidationError
from ..llm.base import BaseLLM
from ..utils.image import load_image
from ..utils.parsing import remove_empty


SETTING_BASELINE = "baseline"
SETTING_RQ1 = "rq1_components"
SETTING_RQ2 = "rq2_representations"
SETTING_RQ3 = "rq3_granularity"

SERIALIZER_JSON = "json"
SERIALIZER_YAML = "yaml"
SERIALIZER_XML = "xml"
SERIALIZER_HTML_OUTLINE = "html_outline"
SERIALIZER_NATURAL_LANGUAGE = "natural_language"
SERIALIZER_MARKDOWN = "markdown"

TRANSFORM_METADATA_ONLY = "metadata_only"
TRANSFORM_METADATA_PLUS_IMAGE = "metadata_plus_image"
DEFAULT_TRANSFORM_MODE = TRANSFORM_METADATA_ONLY
DEFAULT_TRANSFORM_MODES = (TRANSFORM_METADATA_ONLY, TRANSFORM_METADATA_PLUS_IMAGE)
COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION = "intermediate_representation"

CORE_NODE_KEYS = {
    "id",
    "name",
    "type",
    "characters",
    "absoluteBoundingBox",
    "constraints",
    "layoutMode",
    "layoutAlign",
    "layoutGrow",
    "layoutSizingHorizontal",
    "layoutSizingVertical",
    "itemSpacing",
    "paddingLeft",
    "paddingRight",
    "paddingTop",
    "paddingBottom",
    "primaryAxisAlignItems",
    "counterAxisAlignItems",
    "fills",
    "strokes",
    "strokeWeight",
    "cornerRadius",
    "rectangleCornerRadii",
    "effects",
    "fontName",
    "fontSize",
    "fontWeight",
    "lineHeight",
    "textAlignHorizontal",
    "componentId",
    "componentProperties",
    "children",
}


@dataclass(frozen=True)
class GenerationSetting:
    """A single experiment setting for metadata-centric generation."""

    setting_id: str
    family: str
    label: str
    serializer: str = SERIALIZER_JSON
    processor: str = "full"
    description: str = ""
    semantic_depth: Optional[int] = None
    ablation_func: Optional[Callable[[dict], dict]] = None
    llm_transform: Optional[str] = None

    @property
    def requires_llm_transform(self) -> bool:
        """Whether this setting needs a model call before final HTML generation."""
        return self.llm_transform is not None


def validate_transform_mode(transform_mode: Optional[str]) -> str:
    """Return a valid transform mode, using metadata-only by default."""
    mode = transform_mode or DEFAULT_TRANSFORM_MODE
    if mode not in DEFAULT_TRANSFORM_MODES:
        available = ", ".join(DEFAULT_TRANSFORM_MODES)
        raise ValueError(f"Unknown transform mode: {mode}. Available: {available}")
    return mode


def resolve_reference_image(data_dir: Union[str, Path]) -> Path:
    """Use resized_root.png by default and fall back to root.png."""
    data_dir = Path(data_dir)
    resized = data_dir / "resized_root.png"
    if resized.exists():
        return resized
    root = data_dir / "root.png"
    if root.exists():
        return root
    raise InputValidationError(f"Reference image not found in {data_dir}")


def load_reference_image(data_dir: Union[str, Path]) -> Tuple[Path, Image.Image]:
    """Load the reference screenshot selected for a sample."""
    image_path = resolve_reference_image(data_dir)
    image = load_image(image_path)
    if image is None:
        raise InputValidationError(f"Failed to load reference image: {image_path}")
    return image_path, image


def load_processed_metadata(data_dir: Union[str, Path]) -> dict:
    """Load processed_metadata.json from a sample directory."""
    data_dir = Path(data_dir)
    figma_json_path = data_dir / "processed_metadata.json"
    if not figma_json_path.exists():
        raise InputValidationError(f"Figma JSON not found: {figma_json_path}")
    with open(figma_json_path, "r", encoding="utf-8") as f:
        return remove_empty(json.load(f))


def get_root_node(data: dict) -> dict:
    """Return the traversable Figma root node."""
    if isinstance(data, dict):
        for key in ("document", "node"):
            if isinstance(data.get(key), dict):
                return data[key]
    return data


def walk_nodes(root: Any) -> Iterable[dict]:
    """Yield node dictionaries from a Figma tree."""
    if isinstance(root, dict):
        if root.get("type") and root.get("id"):
            yield root
        for child in root.get("children", []) or []:
            yield from walk_nodes(child)
    elif isinstance(root, list):
        for item in root:
            yield from walk_nodes(item)


def asset_refs(node: dict) -> List[str]:
    """Return image references directly attached to a node."""
    refs: List[str] = []
    for key in ("fills", "strokes", "background"):
        values = node.get(key)
        if isinstance(values, list):
            for value in values:
                if isinstance(value, dict) and value.get("type") == "IMAGE" and value.get("imageRef"):
                    refs.append(value["imageRef"])
    return refs


def style_summary(node: dict) -> Dict[str, Any]:
    """Extract compact visual/style hints for semantic abstractions."""
    style: Dict[str, Any] = {}
    bbox = node.get("absoluteBoundingBox")
    if isinstance(bbox, dict):
        style["bbox"] = {k: bbox.get(k) for k in ("x", "y", "width", "height") if k in bbox}
    for key in ("layoutMode", "itemSpacing", "cornerRadius", "fontSize", "fontWeight", "textAlignHorizontal"):
        if key in node:
            style[key] = node[key]
    if isinstance(node.get("fills"), list):
        solid_count = sum(1 for f in node["fills"] if isinstance(f, dict) and f.get("type") == "SOLID")
        image_count = sum(1 for f in node["fills"] if isinstance(f, dict) and f.get("type") == "IMAGE")
        if solid_count:
            style["solid_fills"] = solid_count
        if image_count:
            style["image_fills"] = image_count
    return style


def clean_node(node: dict, include_children: bool = True) -> dict:
    """Keep only generation-relevant Figma fields."""
    cleaned: Dict[str, Any] = {}
    for key, value in node.items():
        if key not in CORE_NODE_KEYS:
            continue
        if key == "children":
            if include_children and isinstance(value, list):
                cleaned[key] = [clean_node(child, include_children=True) for child in value if isinstance(child, dict)]
            continue
        cleaned[key] = value
    return cleaned


def build_core_metadata(data: dict) -> dict:
    """Build a compact processed-core metadata object from processed Figma JSON."""
    data_copy = copy.deepcopy(data)
    root = get_root_node(data_copy)
    core_root = clean_node(root)

    nodes = list(walk_nodes(root))
    all_asset_refs = sorted({ref for node in nodes for ref in asset_refs(node)})
    text_nodes = [n for n in nodes if n.get("type") == "TEXT" and n.get("characters")]

    return {
        "document": core_root,
        "asset_manifest": all_asset_refs,
        "summary": {
            "node_count": len(nodes),
            "text_node_count": len(text_nodes),
            "asset_count": len(all_asset_refs),
            "root_name": root.get("name"),
            "root_type": root.get("type"),
        },
    }


def compact_json(data: Any) -> str:
    """Serialize JSON compactly while preserving non-ASCII text."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def build_transform_texts(
    metadata: Any,
    setting: GenerationSetting,
    data_dir: Union[str, Path],
    transform_mode: str,
) -> List[Union[str, Image.Image]]:
    """Build user content for an LLM metadata transformation call."""
    data_dir = Path(data_dir)
    overview = {
        "metadata_transform": {
            "sample_id": data_dir.name,
            "setting_id": setting.setting_id,
            "setting_label": setting.label,
            "setting_family": setting.family,
            "transform_mode": transform_mode,
            "representation_input_mode": transform_mode,
            "comparison_scope": COMPARISON_SCOPE_INTERMEDIATE_REPRESENTATION,
            "final_generation_input_policy": "The final HTML generation call always receives the transformed representation and the same reference screenshot; this mode only changes the input used to construct the intermediate representation.",
            "llm_transform": setting.llm_transform,
        }
    }
    texts_imgs: List[Union[str, Image.Image]] = [
        compact_json(overview),
        "## SOURCE METADATA JSON",
        # json.dumps(metadata, ensure_ascii=False, indent=2),
        compact_json(metadata),
    ]
    if transform_mode == TRANSFORM_METADATA_PLUS_IMAGE:
        _, image = load_reference_image(data_dir)
        texts_imgs.extend(["## REFERENCE SCREENSHOT", image])
    return texts_imgs


def call_transform_llm(
    backbone: BaseLLM,
    system_prompt: str,
    texts_imgs: List[Union[str, Image.Image]],
) -> str:
    """Call the transform model through the same BaseLLM interface as generation."""
    return backbone(prompt=system_prompt, texts_imgs=texts_imgs)
