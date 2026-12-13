"""RQ2 equivalent-representation settings and LLM transforms."""

from __future__ import annotations

import html
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .metadata_common import (
    GenerationSetting,
    SERIALIZER_HTML_OUTLINE,
    SERIALIZER_JSON,
    SERIALIZER_MARKDOWN,
    SERIALIZER_NATURAL_LANGUAGE,
    SERIALIZER_XML,
    SERIALIZER_YAML,
    SETTING_RQ2,
    build_transform_texts,
    call_transform_llm,
    compact_json,
    get_root_node,
    asset_refs,
    validate_transform_mode,
    walk_nodes,
)
from ..llm.base import BaseLLM
from ..utils.parsing import parse_output


TRANSFORM_RQ2_NATURAL_LANGUAGE = "rq2_natural_language"
TRANSFORM_RQ2_MARKDOWN = "rq2_markdown"

RQ2_SETTINGS: Dict[str, GenerationSetting] = {
    "R1": GenerationSetting(
        "R1",
        SETTING_RQ2,
        "YAML",
        serializer=SERIALIZER_YAML,
        processor="core",
        description="Equivalent core metadata serialized as YAML-like text.",
    ),
    "R2": GenerationSetting(
        "R2",
        SETTING_RQ2,
        "XML",
        serializer=SERIALIZER_XML,
        processor="core",
        description="Equivalent core metadata serialized as XML.",
    ),
    "R3": GenerationSetting(
        "R3",
        SETTING_RQ2,
        "HTML-like outline",
        serializer=SERIALIZER_HTML_OUTLINE,
        processor="core",
        description="Equivalent core metadata serialized as an HTML-like outline.",
    ),
    "R4": GenerationSetting(
        "R4",
        SETTING_RQ2,
        "natural-language summary",
        serializer=SERIALIZER_NATURAL_LANGUAGE,
        processor="core",
        description="Equivalent core metadata rewritten by an LLM as controlled prose.",
        llm_transform=TRANSFORM_RQ2_NATURAL_LANGUAGE,
    ),
    "R5": GenerationSetting(
        "R5",
        SETTING_RQ2,
        "markdown document",
        serializer=SERIALIZER_MARKDOWN,
        processor="core",
        description="Equivalent core metadata rewritten by an LLM as a structured Markdown brief.",
        llm_transform=TRANSFORM_RQ2_MARKDOWN,
    ),
}


def _quote_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def to_yaml_like(obj: Any, indent: int = 0) -> str:
    """Serialize a Python object as simple YAML-like text without PyYAML."""
    pad = "  " * indent
    if isinstance(obj, dict):
        lines: List[str] = []
        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                lines.append(f"{pad}{key}:")
                lines.append(to_yaml_like(value, indent + 1))
            else:
                lines.append(f"{pad}{key}: {_quote_scalar(value)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        lines = []
        for value in obj:
            if isinstance(value, (dict, list)):
                lines.append(f"{pad}-")
                lines.append(to_yaml_like(value, indent + 1))
            else:
                lines.append(f"{pad}- {_quote_scalar(value)}")
        return "\n".join(lines)
    return f"{pad}{_quote_scalar(obj)}"


def _xml_tag(key: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))
    if not tag or tag[0].isdigit():
        tag = f"field_{tag}"
    return tag


def to_xml(obj: Any, tag: str = "metadata", indent: int = 0) -> str:
    """Serialize a Python object as simple XML."""
    pad = "  " * indent
    tag = _xml_tag(tag)
    if isinstance(obj, dict):
        lines = [f"{pad}<{tag}>"]
        for key, value in obj.items():
            lines.append(to_xml(value, str(key), indent + 1))
        lines.append(f"{pad}</{tag}>")
        return "\n".join(lines)
    if isinstance(obj, list):
        lines = [f"{pad}<{tag}>"]
        for value in obj:
            lines.append(to_xml(value, "item", indent + 1))
        lines.append(f"{pad}</{tag}>")
        return "\n".join(lines)
    return f"{pad}<{tag}>{html.escape(str(obj))}</{tag}>"


def _node_outline(node: dict, indent: int = 0, max_nodes: Optional[int] = None, state: Optional[dict] = None) -> List[str]:
    if state is None:
        state = {"count": 0}
    if max_nodes is not None and state["count"] >= max_nodes:
        return []
    state["count"] += 1
    pad = "  " * indent
    attrs = {
        "id": node.get("id"),
        "type": node.get("type"),
        "name": node.get("name"),
    }
    bbox = node.get("absoluteBoundingBox") or {}
    if isinstance(bbox, dict):
        attrs["bbox"] = ",".join(str(bbox.get(k, "")) for k in ("x", "y", "width", "height"))
    if node.get("characters"):
        attrs["text"] = node.get("characters")
    refs = asset_refs(node)
    if refs:
        attrs["asset"] = refs[0]
    attr_text = " ".join(f'{k}="{html.escape(str(v))}"' for k, v in attrs.items() if v not in (None, ""))
    children = [c for c in node.get("children", []) or [] if isinstance(c, dict)]
    if not children:
        return [f"{pad}<figma-node {attr_text} />"]
    lines = [f"{pad}<figma-node {attr_text}>"]
    for child in children:
        lines.extend(_node_outline(child, indent + 1, max_nodes=max_nodes, state=state))
    lines.append(f"{pad}</figma-node>")
    return lines


def to_html_outline(metadata: dict, max_nodes: Optional[int] = None) -> str:
    """Serialize metadata as an HTML-like outline."""
    root = get_root_node(metadata)
    lines = ["<figma-metadata>"]
    lines.extend(_node_outline(root, indent=1, max_nodes=max_nodes))
    lines.append("</figma-metadata>")
    return "\n".join(lines)


def to_natural_language_fallback(metadata: dict, max_nodes: Optional[int] = 120) -> str:
    """Deterministic fallback used only by dry-run tests when no transform model is supplied."""
    root = get_root_node(metadata)
    nodes = list(walk_nodes(root))
    if max_nodes is not None:
        nodes = nodes[:max_nodes]
    lines = [
        "This is a deterministic fallback summary for test mode.",
        f"Root: {root.get('name', 'unnamed')} ({root.get('type', 'unknown')}).",
    ]
    for idx, node in enumerate(nodes, start=1):
        bits = [f"{idx}. {node.get('type', 'NODE')} {node.get('name', '')}"]
        if node.get("characters"):
            bits.append(f"text={node.get('characters')}")
        if isinstance(node.get("absoluteBoundingBox"), dict):
            bbox = node["absoluteBoundingBox"]
            bits.append(f"bbox={bbox.get('x')},{bbox.get('y')},{bbox.get('width')},{bbox.get('height')}")
        refs = asset_refs(node)
        if refs:
            bits.append(f"assets={','.join(refs[:3])}")
        lines.append("; ".join(bits))
    return "\n".join(lines)


def to_markdown_fallback(metadata: dict, max_nodes: Optional[int] = 140) -> str:
    """Deterministic fallback used only by dry-run tests when no transform model is supplied."""
    root = get_root_node(metadata)
    nodes = list(walk_nodes(root))
    if max_nodes is not None:
        nodes = nodes[:max_nodes]
    lines = [
        "# Figma Metadata Brief",
        "",
        "## Root",
        "",
        f"- Name: `{root.get('name', '')}`",
        f"- Type: `{root.get('type', '')}`",
        "",
        "## Nodes",
        "",
    ]
    for node in nodes:
        lines.append(f"### {node.get('type', 'NODE')} - {node.get('name', '')}")
        if node.get("characters"):
            lines.append(f"- Text: {node.get('characters')}")
        if isinstance(node.get("absoluteBoundingBox"), dict):
            bbox = node["absoluteBoundingBox"]
            lines.append(f"- BBox: x={bbox.get('x')}, y={bbox.get('y')}, w={bbox.get('width')}, h={bbox.get('height')}")
        refs = asset_refs(node)
        if refs:
            lines.append(f"- Assets: {', '.join(refs[:5])}")
        lines.append("")
    return "\n".join(lines)


def build_rq2_transform_prompt(setting: GenerationSetting, transform_mode: str) -> str:
    """Build the system prompt for LLM-based RQ2 representation transforms."""
    output_kind = "Markdown document" if setting.setting_id == "R5" else "natural-language design brief"
    prompt = {
        "task": "FIGMA2CODE_RQ2_LLM_REPRESENTATION",
        "setting_id": setting.setting_id,
        "setting_label": setting.label,
        "transform_mode": transform_mode,
        "comparison_scope": "intermediate_representation",
        "goal": (
            "Rewrite the same Figma metadata into an equivalent representation for a downstream "
            "HTML generator. Preserve visible text, assets, hierarchy, geometry, and style cues."
        ),
        "input_interpretation": {
            "metadata_only": "Use only the metadata JSON for this intermediate representation transform.",
            "metadata_plus_image": "Use metadata JSON and the screenshot for this intermediate representation transform to resolve visual grouping and salience.",
        },
        "controlled_variable": (
            "This mode controls only the intermediate representation construction input. "
            "The downstream HTML generation step remains multimodal and receives the same reference screenshot."
        ),
        "output": {
            "format": "json_object",
            "required_key": "representation",
            "representation_type": output_kind,
            "rules": [
                "Do not generate HTML.",
                "Do not omit asset references that appear in the metadata.",
                "Do not invent external image URLs.",
                "Keep the result compact enough for the next generation call.",
            ],
        },
    }
    return compact_json(prompt)


def parse_text_transform(raw: str, setting: GenerationSetting) -> str:
    """Parse an LLM text/Markdown transform with tolerant fallbacks."""
    try:
        parsed = parse_output(raw)
        if isinstance(parsed, dict):
            for key in ("representation", "text", "markdown", "summary"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    except Exception:
        pass

    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|markdown|md|text)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def process_rq2_metadata(
    core_data: dict,
    setting: GenerationSetting,
    data_dir,
    transform_backbone: Optional[BaseLLM] = None,
    transform_mode: Optional[str] = None,
    allow_rule_based_transform: bool = False,
) -> Any:
    """Build or transform RQ2 representations."""
    if not setting.requires_llm_transform:
        return core_data

    mode = validate_transform_mode(transform_mode)
    if transform_backbone is None:
        if not allow_rule_based_transform:
            raise ValueError(f"{setting.setting_id} requires an LLM transform backbone")
        if setting.setting_id == "R5":
            return to_markdown_fallback(core_data)
        return to_natural_language_fallback(core_data)

    prompt = build_rq2_transform_prompt(setting, mode)
    raw = call_transform_llm(transform_backbone, prompt, build_transform_texts(core_data, setting, data_dir, mode))
    return parse_text_transform(raw, setting)


def serialize_rq2_metadata(metadata: Any, setting: GenerationSetting) -> Tuple[str, str]:
    """Serialize RQ2 metadata or transformed representation."""
    if setting.serializer == SERIALIZER_JSON:
        return "json", compact_json(metadata)
    if setting.serializer == SERIALIZER_YAML:
        return "yaml", to_yaml_like(metadata)
    if setting.serializer == SERIALIZER_XML:
        return "xml", to_xml(metadata)
    if setting.serializer == SERIALIZER_HTML_OUTLINE:
        return "html_outline", to_html_outline(metadata)
    if setting.serializer == SERIALIZER_NATURAL_LANGUAGE:
        return "natural_language_llm", str(metadata)
    if setting.serializer == SERIALIZER_MARKDOWN:
        return "markdown_llm", str(metadata)
    raise ValueError(f"Unknown RQ2 serializer: {setting.serializer}")
