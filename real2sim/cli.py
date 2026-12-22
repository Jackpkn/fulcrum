"""CLI turning a real table/room photo into a compiled, gravity-settled MuJoCo physics world."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

from real2sim.vision.providers import ClaudeCliProvider, VLMProvider, create_provider, load_env_file
from real2sim.interfaces import AssetRetriever, BoxDetector, PixelSegmenter
from real2sim.pipeline import Real2SimPipeline
from real2sim.render import MujocoSnapshotRenderer
from real2sim.retrieval import ChainedAssetRetriever, LocalCatalogRetriever, OpenFoodFactsRetriever
from real2sim.vision import (
    GrabCutSegmenter,
    GroundingDinoBoxDetector,
    MobileSamOnnxSegmenter,
    VlmSceneExtractor,
    resolve_grounding_dino_dir,
    resolve_mobilesam_paths,
)


def build_vlm_provider(backend: str, *, model: str | None = None, base_url: str | None = None) -> VLMProvider:
    key = backend.strip().lower()
    if key in ("claude-cli", "claude_cli"):
        # `real2sim` uses its own SceneSpec JSON structure rather than robot action PLAN_SCHEMA.
        return ClaudeCliProvider(model=model, output_schema=None)
    return create_provider(key, model=model, base_url=base_url)


def encode_image_b64(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    buf = io.BytesIO()
    with Image.open(path) as img:
        img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real2Sim: Photo -> Retrieval -> MuJoCo Physics World")
    parser.add_argument("--image", type=Path, required=True, help="Path to room/tabletop JPG or PNG")
    parser.add_argument("--backend", default="agy", help="VLM backend: agy | claude-cli | gemini | openai | anthropic")
    parser.add_argument("--model", default=None, help="Optional model name override")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    parser.add_argument("--hint", default="", help="Optional scene or task description")
    parser.add_argument("--out", type=Path, default=Path("runs/real2sim_preview"), help="Output directory")
    parser.add_argument("--seed", type=int, default=0, help="Physics sweep seed (-1 for midpoint)")
    parser.add_argument("--settle-steps", type=int, default=250, help="MuJoCo settling substeps under gravity")
    parser.add_argument("--segmenter", default="auto", help="Segmentation backend: auto | mobilesam | grabcut | none")
    parser.add_argument("--detector", default="auto", help="2D box detector: auto | grounding_dino | none")
    parser.add_argument("--web-retrieval", action="store_true", help="Enable live internet lookup via OpenFoodFacts")
    parser.add_argument("--ycb-root", type=Path, default=Path("third_party/ycb_google_16k"), help="Optional local YCB meshes dir")
    args = parser.parse_args(argv)

    segmenter: PixelSegmenter | None
    seg_key = args.segmenter.strip().lower()
    if seg_key == "none":
        segmenter = None
    elif seg_key == "grabcut":
        segmenter = GrabCutSegmenter()
    elif seg_key == "mobilesam":
        segmenter = MobileSamOnnxSegmenter()
    elif seg_key == "auto":
        try:
            resolve_mobilesam_paths()
            segmenter = MobileSamOnnxSegmenter()
        except FileNotFoundError:
            segmenter = GrabCutSegmenter()
    else:
        raise ValueError(f"Unsupported --segmenter: {args.segmenter!r}")

    detector: BoxDetector | None
    det_key = args.detector.strip().lower()
    if det_key == "none":
        detector = None
    elif det_key in ("grounding_dino", "grounding-dino", "dino"):
        detector = GroundingDinoBoxDetector()
    elif det_key == "auto":
        try:
            resolve_grounding_dino_dir()
            detector = GroundingDinoBoxDetector()
        except FileNotFoundError:
            detector = None
    else:
        raise ValueError(f"Unsupported --detector: {args.detector!r}")

    load_env_file(".env")
    provider = build_vlm_provider(args.backend, model=args.model, base_url=args.base_url)
    try:
        extractor = VlmSceneExtractor(provider)
        retrievers: list[AssetRetriever] = [
            LocalCatalogRetriever(ycb_root=args.ycb_root if args.ycb_root.is_dir() else None)
        ]
        if args.web_retrieval:
            retrievers.append(OpenFoodFactsRetriever())
        pipeline = Real2SimPipeline(
            extractor=extractor,
            retriever=ChainedAssetRetriever(retrievers),
            segmenter=segmenter,
            detector=detector,
        )

        img_b64 = encode_image_b64(args.image)
        spec = pipeline.build_scene_spec([(args.image.stem, img_b64)], hint=args.hint)

        args.out.mkdir(parents=True, exist_ok=True)
        if pipeline.last_segmentation_overlay is not None:
            Image.fromarray(pipeline.last_segmentation_overlay).save(args.out / "segmentation_overlay.png")
        seed_opt = None if args.seed < 0 else args.seed
        from real2sim.native_bridge import NativeSceneCompiler

        compiler = NativeSceneCompiler()
        xml = compiler.compile_xml(spec, seed=seed_opt)
        (args.out / "scene_spec.json").write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")
        (args.out / "scene.xml").write_text(xml, encoding="utf-8")

        report = MujocoSnapshotRenderer(compiler).render_and_settle(
            spec,
            args.out,
            seed=seed_opt,
            settle_steps=args.settle_steps,
            input_image_path=args.image,
        )
        summary = {
            "provider": provider.name,
            "scene_name": spec.scene_name,
            "num_objects": len(spec.objects),
            "objects": [{"id": o.id, "category": o.category, "source": o.source_note} for o in spec.objects],
            "detector_report": pipeline.last_detection_report,
            "max_displacement_m": report.max_displacement_m,
            "contacts_after_settle": report.total_contacts_after_settle,
            "comparison_png": str(report.comparison_png),
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        provider.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
