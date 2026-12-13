"""Lightweight local evaluation for metadata-centric experiment outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..evaluation import visual
from ..evaluation.evaluator import compute_html_quality, get_device
from ..generation.metadata import load_processed_metadata
from ..utils.html_screenshot import html2shot


def load_reference_image(sample_dir: Path) -> Optional[Image.Image]:
    """Load the reference screenshot used for rendering metrics."""
    for name in ("resized_root.png", "root.png"):
        path = sample_dir / name
        if path.exists():
            return Image.open(path).convert("RGB")
    return None


def _compute_optional_metric(metrics: Dict[str, Any], key: str, compute) -> None:
    """Store a metric value when available and keep evaluation moving otherwise."""
    try:
        metrics[key] = compute()
    except Exception as e:
        metrics[key] = None
        metrics[f"{key}_error"] = str(e)


def compute_visual_metrics(
    ref_img: Image.Image,
    pred_img: Image.Image,
    device: str = "auto",
    lpips_size: int = 256,
    lpips_net: str = "vgg",
) -> Dict[str, Any]:
    """Compute every visual metric exposed by src.evaluation.evaluator when possible."""
    device = get_device(device)
    ref_for_metrics = visual.crop_nonwhite_border_pil(ref_img.convert("RGB"))
    pred_for_metrics = visual.crop_nonwhite_border_pil(pred_img.convert("RGB"))
    pred_aligned = visual.resize_to_ref(pred_for_metrics, ref_for_metrics.size)

    ref_np = np.asarray(ref_for_metrics, dtype=np.uint8)
    pred_np = np.asarray(pred_for_metrics, dtype=np.uint8)
    pred_np_aligned = np.asarray(pred_aligned, dtype=np.uint8)

    metrics: Dict[str, Any] = {}
    _compute_optional_metric(metrics, "PSNR", lambda: visual.psnr(ref_np, pred_np_aligned))
    _compute_optional_metric(metrics, "SSIM", lambda: visual.ssim(ref_np, pred_np_aligned))
    _compute_optional_metric(
        metrics,
        "LPIPS",
        lambda: visual.compute_lpips(ref_np, pred_np_aligned, size=lpips_size, device=device, net=lpips_net),
    )
    _compute_optional_metric(metrics, "MAE_px", lambda: visual.mae(ref_np, pred_np_aligned))
    _compute_optional_metric(metrics, "MSE_px", lambda: visual.mse(ref_np, pred_np_aligned))
    _compute_optional_metric(metrics, "CLIP", lambda: visual.clip_sim(ref_for_metrics, pred_for_metrics, device=device))
    _compute_optional_metric(metrics, "MAE_embed", lambda: visual.vit_mae(ref_np, pred_np, device=device))
    _compute_optional_metric(metrics, "DINOv2", lambda: visual.dinov2(ref_np, pred_np, device=device))
    return metrics


def asset_manifest(sample_dir: Path) -> List[str]:
    """Return image references from processed metadata."""
    try:
        data = load_processed_metadata(sample_dir)
    except Exception:
        return []
    refs = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key in ("fills", "strokes", "background"):
                values = obj.get(key)
                if isinstance(values, list):
                    for value in values:
                        if isinstance(value, dict) and value.get("type") == "IMAGE" and value.get("imageRef"):
                            refs.add(value["imageRef"])
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    return sorted(refs)


def detect_error_tags(html_text: str, metrics: Dict[str, Any], asset_recall: Optional[float]) -> List[str]:
    """Detect lightweight RQ4 error tags from generated code and metrics."""
    tags: List[str] = []
    if metrics.get("RESP_absolute_or_fixed_positioning_rate", 0) > 0.25:
        tags.append("layout_rigidity")
    if metrics.get("MAINT_semantic_tag_share", 1) < 0.2:
        tags.append("semantic_misuse")
    if metrics.get("MAINT_duplicate_declaration_share", 0) > 0.25:
        tags.append("style_fragmentation")
    if metrics.get("MAINT_arbitrary_value_usage_rate", 0) > 0.35:
        tags.append("over_specification")
    if asset_recall is not None and asset_recall < 0.5:
        tags.append("asset_omission")
    if re.search(r"https?://(?!cdn\.tailwindcss\.com)", html_text):
        tags.append("asset_hallucination")
    return sorted(set(tags))


def evaluate_html_basic(
    html_path: Path,
    sample_dir: Path,
    render_path: Path,
    no_eval: bool = False,
    device: str = "auto",
    lpips_size: int = 256,
    lpips_net: str = "vgg",
    reuse_rendered: bool = False,
) -> Dict[str, Any]:
    """Run local evaluation without downloading representation models."""
    if no_eval:
        return {"render_success": None, "error_tags": []}

    metrics: Dict[str, Any] = {}
    html_text = html_path.read_text(encoding="utf-8", errors="ignore")

    try:
        metrics.update(compute_html_quality(html_path, assets_dir=sample_dir / "assets"))
    except Exception as e:
        metrics["quality_error"] = str(e)

    try:
        ref = load_reference_image(sample_dir)
        width, height = (ref.size if ref else (1440, 900))
        rendered: Optional[Image.Image] = None
        render_reused = False
        if reuse_rendered and render_path.exists():
            try:
                rendered = Image.open(render_path).convert("RGB")
                render_reused = True
            except Exception as e:
                metrics["render_reuse_error"] = str(e)
        if rendered is None:
            rendered = html2shot(
                html_path,
                output_file=render_path,
                use_viewport=True,
                viewport={"width": width, "height": height},
            ).convert("RGB")
        metrics["render_success"] = True
        metrics["render_reused"] = render_reused
        metrics["render_width"] = rendered.width
        metrics["render_height"] = rendered.height
        if ref is not None:
            metrics.update(compute_visual_metrics(ref, rendered, device=device, lpips_size=lpips_size, lpips_net=lpips_net))
    except Exception as e:
        metrics["render_success"] = False
        metrics["render_error"] = str(e)

    asset_refs = asset_manifest(sample_dir)
    if asset_refs:
        used = sum(1 for ref in asset_refs if ref in html_text)
        metrics["asset_recall"] = used / len(asset_refs)
        metrics["asset_ref_total"] = len(asset_refs)
        metrics["asset_ref_used"] = used
    else:
        metrics["asset_recall"] = None
        metrics["asset_ref_total"] = 0
        metrics["asset_ref_used"] = 0
    metrics["error_tags"] = detect_error_tags(html_text, metrics, metrics.get("asset_recall"))
    return metrics
