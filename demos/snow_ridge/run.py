"""Run a Snow Ridge stage inside Blender 5.1 in background mode."""

import argparse
import sys
from pathlib import Path

import bpy


def arguments(argv):
    parser = argparse.ArgumentParser(prog="blender -b -P run.py --")
    stages = parser.add_subparsers(dest="stage", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output",
        type=Path,
        default=Path("output/snow_ridge"),
        help="shared build directory, relative to the current directory",
    )
    build = stages.add_parser("build", parents=[common], help="bake the editable Blender file")
    build.add_argument("--mute", action="store_true", help="omit audio synthesis and sound strips")
    stages.add_parser("check", parents=[common], help="reopen and verify a stock build")
    render = stages.add_parser("render", parents=[common], help="render Cycles PNGs")
    render.add_argument(
        "--frames", type=int, nargs=2, default=(418, 418), metavar=("FIRST", "LAST")
    )
    render.add_argument("--camera", choices=["A", "B", "C", "D"], default="A")
    render.add_argument("--samples", type=int, default=12)
    render.add_argument("--cpu", action="store_true", help="disable GPU selection")
    render.add_argument("--overwrite", action="store_true", help="replace existing PNGs")
    layers = stages.add_parser("overlays", parents=[common], help="draw the mesh and English notes")
    layers.add_argument("--frames", type=int, nargs=2, default=(1, 900), metavar=("FIRST", "LAST"))
    layers.add_argument("--overwrite", action="store_true", help="replace existing overlays")
    edit = stages.add_parser("encode", parents=[common], help="encode 900 POV frames to MP4")
    edit.add_argument("--annotated", action="store_true", help="include the technical breakdown")
    edit.add_argument("--mute", action="store_true", help="encode without sound")
    args = parser.parse_args(argv)
    args.output = args.output.expanduser().resolve()
    if hasattr(args, "frames") and not 1 <= args.frames[0] <= args.frames[1] <= 900:
        parser.error("expected 1 <= FIRST <= LAST <= 900")
    if getattr(args, "samples", 1) < 1:
        parser.error("samples must be positive")
    return args


def main():
    if not bpy.app.background:
        raise RuntimeError(
            "Use Blender in background mode (-b). The scripts replace the current scene."
        )
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    args = arguments(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.stage == "build":
        from scene.build import build

        build(args.output, args.mute)
    elif args.stage == "check":
        from scene.verify import check

        check(args.output)
    elif args.stage == "render":
        from scene.render import render

        render(
            args.output,
            *args.frames,
            camera=args.camera,
            samples=args.samples,
            cpu=args.cpu,
            overwrite=args.overwrite,
        )
    elif args.stage == "overlays":
        from breakdown import overlays

        overlays(args.output, *args.frames, overwrite=args.overwrite)
    elif args.stage == "encode":
        from breakdown.edit import encode

        encode(args.output, args.annotated, args.mute)


if __name__ == "__main__":
    main()
