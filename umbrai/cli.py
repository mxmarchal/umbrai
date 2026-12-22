"""Command-line interface for UmbrAI 2.2 local CPU shadow generation."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

from .recipe import FRAMINGS, MARGINS, STYLES, Recipe
from .studio import MODELS, Studio


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="umbrai",
        description="Generate controllable transparent RGBA cast shadows locally on CPU with UmbrAI 2.2.",
    )
    p.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Input product photos (on white background or RGBA cutouts)",
    )
    p.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Directory containing weights.json and ONNX graphs (default: repo weights/)",
    )
    p.add_argument(
        "--mask",
        type=Path,
        help="White-on-black foreground mask (single image only)",
    )
    p.add_argument(
        "--clean",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Experimental cutout mode attempting to remove pre-existing shadows",
    )
    p.add_argument(
        "--model",
        choices=MODELS,
        help="Shadow network: 'primary' (Precision 2.2, 2.72 MB) or 'compact' (Compact 2.2, 0.75 MB)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=2,
        help="ONNX Runtime intra-op CPU threads (default: 2)",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--recipe",
        type=Path,
        help="Replay a Studio 2.2 recipe.json or layer pack ZIP",
    )
    group.add_argument(
        "--preset",
        choices=tuple(STYLES),
        help="Lighting preset (studio, close, side, linear)",
    )
    p.add_argument(
        "--only-shadow",
        action="store_true",
        help="Write only shadow.png and JSON metadata (memory-bounded strip path)",
    )
    p.add_argument(
        "--white",
        action="store_true",
        help="Also write white.png (composite over white background)",
    )
    p.add_argument(
        "--details",
        action="store_true",
        help="Also write individual model maps (direct, ambient, near, tight, skin, visible)",
    )
    p.add_argument(
        "--framing",
        choices=FRAMINGS,
        help="Multi-crop framing strategy (default: mix)",
    )
    p.add_argument(
        "--padding",
        type=float,
        choices=MARGINS,
        help="Extra margin on each side as a fraction of the longest photo side",
    )
    p.add_argument(
        "--relay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable out-of-frame shadow continuation into padded margins",
    )
    p.add_argument(
        "--preserve",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep the original photo region unchanged during continuation",
    )
    for flag, label in {
        "azimuth": "Light azimuth in degrees (0=right, 90=behind, 180=left, 270=front; 0..359)",
        "elevation": "Light elevation in degrees (5..90; lower casts longer shadows)",
        "camera": "Manual camera elevation in degrees (1..90; omit for automatic estimation)",
    }.items():
        p.add_argument("--" + flag, type=int, help=label)
    for field, label in {
        "softness": "Area-light half-side / height (0..1)",
        "power": "Global shadow opacity multiplier (0..1)",
        "key": "Direct cast shadow weight (0..1)",
        "near": "Diffuse contact shadow weight (0..1)",
        "tight": "Tight contact shadow weight (0..1)",
        "inverse-height": "Inverse light distance (0=distant, up to 0.75)",
        "lens": "Camera inverse distance (0..0.70; requires --camera)",
        "height": "Object height / longest dimension (0.01..1; omit for automatic)",
        "inner": "Optional interior grounding darkening on product (0..0.65)",
        "tint": "Optional reflected product color tint in shadow (0..1)",
        "contrast": "Cast shadow edge contrast (0.50..3.50)",
    }.items():
        p.add_argument("--" + field, type=float, help=label)
    return p


def resolve_options(args, studio: Studio):
    if args.mask and len(args.images) != 1:
        raise ValueError("--mask can only be used with a single input image")
    if args.only_shadow and (args.details or args.white):
        raise ValueError("--only-shadow cannot be combined with --white or --details")
    if args.recipe:
        recipe, model, clean = studio.recipe(args.recipe)
        if args.model and args.model != model:
            raise ValueError("--model does not match the model in --recipe")
    else:
        recipe = Recipe.preset(args.preset or "studio")
        model = args.model or "primary"
        clean = False
    if args.clean is not None:
        clean = args.clean
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in recipe.__dataclass_fields__ and v is not None
    }
    recipe = replace(recipe, **overrides)
    if recipe.style == "linear" and {"key", "near", "tight"}.intersection(overrides):
        raise ValueError("Linear style uses fixed energy weights")
    if args.lens is not None and recipe.camera is None:
        raise ValueError("--lens requires --camera")
    return recipe, model, clean


def main(argv=None) -> None:
    p = build_parser()
    args = p.parse_intermixed_args(argv)
    start = perf_counter()
    try:
        studio = Studio(weights_dir=args.weights_dir, threads=args.threads)
        recipe, model, clean = resolve_options(args, studio)
        sources = {x.resolve() for x in [*args.images, args.mask, args.recipe] if x}
        for i, path in enumerate(args.images, 1):
            t0 = perf_counter()
            folder = (
                args.out if len(args.images) == 1 else args.out / f"{i:04d}-{path.stem}"
            )
            names = ["shadow.png", "recipe.json", "settings.json"]
            if not args.only_shadow:
                names += ["product.png", "combined.png"]
            if args.white:
                names.append("white.png")
            if args.details:
                names.extend(
                    k + ".png"
                    for k in ("visible", "direct", "ambient", "tight", "near", "skin")
                )
            if any((folder / n).resolve() in sources for n in names):
                raise ValueError("Output directory would overwrite an input file")
            product = studio.open(path, mask=args.mask, clean=clean)
            t1 = perf_counter()
            output = studio.render(
                product, recipe, model=model, only_shadow=args.only_shadow
            )
            t2 = perf_counter()
            studio.write(
                output,
                folder,
                only_shadow=args.only_shadow,
                details=args.details,
                white=args.white,
            )
            t3 = perf_counter()
            print(
                json.dumps(
                    {
                        "path": str(path),
                        "folder": str(folder),
                        "model": model,
                        "matte": product.source,
                        "size": list(output.shadow.size),
                        "offset": output.metadata["offset"],
                        "prepare_s": round(t1 - t0, 4),
                        "render_s": round(t2 - t1, 4),
                        "save_s": round(t3 - t2, 4),
                        "elapsed_s": round(t3 - t0, 4),
                        "total_s": round(t3 - start, 4),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            del product, output
    except (ValueError, KeyError, TypeError, OSError, BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
