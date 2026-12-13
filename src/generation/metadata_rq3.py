"""RQ3 semantic-granularity settings and LLM transforms."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Tuple

from .metadata_common import (
    GenerationSetting,
    SERIALIZER_JSON,
    SETTING_RQ3,
    asset_refs,
    build_transform_texts,
    call_transform_llm,
    compact_json,
    get_root_node,
    style_summary,
    validate_transform_mode,
    walk_nodes,
)
from ..llm.base import BaseLLM
from ..utils.parsing import parse_output


TRANSFORM_RQ3_SEMANTIC_TREE = "rq3_semantic_tree"

SEMANTIC_DEPTH_LEVELS: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "level_1_page_region",
        "definition": "Page-region abstraction",
        "instruction": (
            "The root expands only to major semantic regions. Use this level for broad page "
            "structure and salience, not internal component details."
        ),
        "example_nodes": ["header", "sidebar", "main content", "footer", "modal", "hero", "product grid"],
    },
    2: {
        "name": "level_2_component",
        "definition": "Component abstraction",
        "instruction": (
            "Each Level 1 region expands to core semantic components. Use this level for "
            "component boundaries and reusable UI blocks."
        ),
        "example_nodes": ["nav menu", "filter panel", "card list", "data table", "product card", "chart block"],
    },
    3: {
        "name": "level_3_component_part",
        "definition": "Component-part abstraction",
        "instruction": (
            "Each Level 2 component may expand to repeated items and interactive controls. "
            "Use this level for details that affect visible content or behavior."
        ),
        "example_nodes": ["list item", "button", "price label", "thumbnail", "table row", "tab", "search input"],
    },
}

SEMANTIC_DEPTH_COLLAPSE_POLICIES = {
    1: (
        "Collapse Level 2 component details and Level 3 component-part details into summaries "
        "on the relevant Level 1 region nodes."
    ),
    2: (
        "Collapse Level 3 component-part details into summaries on the relevant Level 2 "
        "component nodes."
    ),
    3: (
        "Keep Level 3 semantic parts when they correspond to visible repeated items or "
        "interactive controls, but still collapse raw Figma wrapper, decoration, and leaf "
        "nodes that do not affect generation."
    ),
}

RQ3_SETTINGS: Dict[str, GenerationSetting] = {
    "G1": GenerationSetting(
        "G1",
        SETTING_RQ3,
        "semantic tree depth 1",
        serializer=SERIALIZER_JSON,
        processor="semantic_tree",
        description="LLM-built page-region abstraction.",
        semantic_depth=1,
        llm_transform=TRANSFORM_RQ3_SEMANTIC_TREE,
    ),
    "G2": GenerationSetting(
        "G2",
        SETTING_RQ3,
        "semantic tree depth 2",
        serializer=SERIALIZER_JSON,
        processor="semantic_tree",
        description="LLM-built component abstraction.",
        semantic_depth=2,
        llm_transform=TRANSFORM_RQ3_SEMANTIC_TREE,
    ),
    "G3": GenerationSetting(
        "G3",
        SETTING_RQ3,
        "semantic tree depth 3",
        serializer=SERIALIZER_JSON,
        processor="semantic_tree",
        description="LLM-built component-part abstraction.",
        semantic_depth=3,
        llm_transform=TRANSFORM_RQ3_SEMANTIC_TREE,
    ),
}


def guess_semantic_type(node: dict) -> str:
    """Best-effort semantic label used only as fallback/context."""
    name = str(node.get("name", "")).lower()
    node_type = str(node.get("type", "")).upper()
    text = str(node.get("characters", "")).lower()
    haystack = f"{name} {text}"

    rules = [
        ("nav", ("nav", "menu", "breadcrumb", "tab bar", "navbar")),
        ("sidebar", ("sidebar", "side bar", "sidenav")),
        ("hero", ("hero", "banner", "cover")),
        ("table", ("table", "row", "column", "cell")),
        ("product card", ("product", "price", "cart", "rating")),
        ("card", ("card", "item", "tile", "panel")),
        ("button", ("button", "cta", "submit", "checkout", "buy", "sign in", "login")),
        ("form", ("form", "input", "search", "filter")),
        ("chart block", ("chart", "graph", "analytics", "metric")),
        ("list item", ("list", "feed", "review", "comment")),
        ("image", ("image", "avatar", "photo", "thumbnail", "logo")),
    ]
    for semantic_type, keywords in rules:
        if any(k in haystack for k in keywords):
            return semantic_type

    if node_type == "TEXT":
        return "text"
    if asset_refs(node):
        return "image"
    if node_type in {"FRAME", "GROUP", "INSTANCE", "COMPONENT"}:
        return "container"
    return node_type.lower() or "node"


def summarize_subtree(node: dict) -> Dict[str, Any]:
    """Summarize a subtree after collapsing it at a target depth."""
    nodes = list(walk_nodes(node))
    all_asset_refs = sorted({ref for n in nodes for ref in asset_refs(n)})
    asset_evidence = []
    for n in nodes:
        bbox = n.get("absoluteBoundingBox")
        for ref in asset_refs(n):
            asset_evidence.append(
                {
                    "imageRef": ref,
                    "source_node_id": n.get("id"),
                    "source_bbox": bbox if isinstance(bbox, dict) else None,
                }
            )
    texts = [n.get("characters") for n in nodes if isinstance(n.get("characters"), str) and n.get("characters").strip()]
    type_counts: Dict[str, int] = {}
    for n in nodes:
        node_type = str(n.get("type", "UNKNOWN"))
        type_counts[node_type] = type_counts.get(node_type, 0) + 1
    return {
        "node_count": len(nodes),
        "type_counts": type_counts,
        "sample_texts": texts[:8],
        "asset_evidence": asset_evidence[:20],
        "asset_count": len(all_asset_refs),
    }


def build_semantic_tree_fallback(data: dict, depth: int) -> dict:
    """Build a deterministic semantic tree used for dry-run fallback only."""
    root = get_root_node(data)

    def convert(node: dict, current_depth: int) -> dict:
        children = [c for c in node.get("children", []) or [] if isinstance(c, dict)]
        bbox = node.get("absoluteBoundingBox")
        refs = asset_refs(node)
        semantic = {
            "id": node.get("id"),
            "name": node.get("name"),
            "node_type": node.get("type"),
            "semantic_type": guess_semantic_type(node),
            "source_node_ids": [node.get("id")] if node.get("id") else [],
            "bbox": bbox if isinstance(bbox, dict) else None,
            "text": node.get("characters"),
            "style": style_summary(node),
            "asset_refs": refs,
            "asset_evidence": [
                {
                    "imageRef": ref,
                    "source_node_id": node.get("id"),
                    "source_bbox": bbox if isinstance(bbox, dict) else None,
                }
                for ref in refs
            ],
            "child_count": len(children),
        }
        if current_depth < depth:
            semantic["children"] = [convert(child, current_depth + 1) for child in children]
        elif children:
            semantic["collapsed_children"] = summarize_subtree({"children": children})
        return semantic

    return {
        "semantic_tree_depth": depth,
        "document": convert(root, 0),
        "summary": summarize_subtree(root),
        "transform_source": "deterministic_fallback",
    }


def build_semantic_depth_definition(depth: int) -> Dict[str, Any]:
    """Return the RQ3 semantic depth contract used by the transform prompt."""
    capped_depth = min(3, max(1, depth))
    included_levels = [
        {"level": level, **SEMANTIC_DEPTH_LEVELS[level]}
        for level in range(1, capped_depth + 1)
    ]
    omitted_levels = [
        {"level": level, **SEMANTIC_DEPTH_LEVELS[level]}
        for level in range(capped_depth + 1, 4)
    ]
    return {
        "requested_depth": capped_depth,
        "included_levels": included_levels,
        "omitted_explicit_levels": omitted_levels,
        "collapse_policy": SEMANTIC_DEPTH_COLLAPSE_POLICIES[capped_depth],
        "root_expansion_rule": "The document root always expands to Level 1 page-region nodes.",
        "anti_noise_rule": (
            "Do not copy raw Figma group/frame names as semantic labels when they are only "
            "wrappers; infer stable UI roles from metadata evidence and, in multimodal mode, "
            "from screenshot appearance."
        ),
    }


def build_rq3_transform_prompt(setting: GenerationSetting, transform_mode: str) -> str:
    """Build the system prompt for LLM-based semantic tree construction."""
    if not setting.requires_llm_transform or setting.semantic_depth is None:
        raise ValueError(f"{setting.setting_id} does not have a semantic-tree transform prompt.")
    depth = setting.semantic_depth or 1
    semantic_depth_definition = build_semantic_depth_definition(depth)
    prompt = {
        "task": "FIGMA2CODE_RQ3_LLM_SEMANTIC_TREE",
        "setting_id": setting.setting_id,
        "setting_label": setting.label,
        "semantic_depth": depth,
        "semantic_depth_definition": semantic_depth_definition,
        "transform_mode": transform_mode,
        "comparison_scope": "intermediate_representation",
        "goal": (
            "Convert Figma node metadata into a semantic tree abstraction for downstream "
            "HTML generation. The tree depth controls abstraction granularity and must follow "
            "the included Level 1-3 contract."
        ),
        "input_interpretation": {
            "metadata_only": "Infer semantic groups only from metadata names, hierarchy, text, assets, and geometry for this intermediate semantic-tree transform.",
            "metadata_plus_image": "Use metadata plus screenshot appearance for this intermediate semantic-tree transform to refine grouping, salience, and role labels.",
        },
        "controlled_variable": (
            "This mode controls only the intermediate semantic-tree construction input. "
            "The downstream HTML generation step remains multimodal and receives the same reference screenshot."
        ),
        "output": {
            "format": "json_object",
            "required_keys": ["semantic_tree_depth", "document", "summary"],
            "semantic_node_required_fields": [
                "source_node_ids",
                "bbox",
                "asset_evidence",
            ],
            "rules": [
                f"Set semantic_tree_depth to {depth}.",
                "Follow semantic_depth_definition exactly; only included_levels may appear as explicit semantic tree depth levels.",
                semantic_depth_definition["collapse_policy"],
                "Represent Level 1 as page regions, Level 2 as components, and Level 3 as component parts when those levels are included.",
                "Use semantic role labels such as nav, hero, card, form, image, table, list, button, text, or container.",
                "Preserve visible text and asset references in the relevant semantic nodes.",
                "Every semantic node must list source_node_ids from the Figma metadata and retain a bbox field when its source nodes include absoluteBoundingBox.",
                "When a semantic node references assets, include asset_evidence entries with imageRef, source_node_id, and source_bbox.",
                "Collapse details beyond the requested depth into summaries instead of listing every raw node.",
                "Do not generate HTML.",
            ],
        },
    }
    return compact_json(prompt)


def parse_semantic_tree_transform(raw: str, depth: int, fallback: dict) -> dict:
    """Parse a semantic tree JSON object with a deterministic fallback."""
    try:
        parsed = parse_output(raw)
        if isinstance(parsed, dict):
            candidate = parsed.get("semantic_tree") if isinstance(parsed.get("semantic_tree"), dict) else parsed
            if isinstance(candidate, dict):
                candidate.setdefault("semantic_tree_depth", depth)
                candidate.setdefault("summary", fallback.get("summary", {}))
                candidate["transform_source"] = "llm"
                return candidate
    except Exception:
        pass
    fallback = dict(fallback)
    fallback["transform_source"] = "fallback_after_parse_error"
    fallback["raw_transform_preview"] = raw[:500]
    return fallback


def process_rq3_metadata(
    core_data: dict,
    setting: GenerationSetting,
    data_dir,
    transform_backbone: Optional[BaseLLM] = None,
    transform_mode: Optional[str] = None,
    allow_rule_based_transform: bool = False,
) -> Any:
    """Build the RQ3 LLM semantic-tree metadata."""
    if not setting.requires_llm_transform:
        return core_data

    depth = setting.semantic_depth or 1
    fallback = build_semantic_tree_fallback(core_data, depth)
    mode = validate_transform_mode(transform_mode)
    if transform_backbone is None:
        if not allow_rule_based_transform:
            raise ValueError(f"{setting.setting_id} requires an LLM transform backbone")
        return fallback

    prompt = build_rq3_transform_prompt(setting, mode)
    raw = call_transform_llm(transform_backbone, prompt, build_transform_texts(core_data, setting, data_dir, mode))
    return parse_semantic_tree_transform(raw, depth, fallback)


def serialize_rq3_metadata(metadata: Any, setting: GenerationSetting) -> Tuple[str, str]:
    """Serialize RQ3 metadata."""
    if setting.serializer != SERIALIZER_JSON:
        raise ValueError(f"Unknown RQ3 serializer: {setting.serializer}")
    return "semantic_tree_json" if setting.requires_llm_transform else "json", json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
