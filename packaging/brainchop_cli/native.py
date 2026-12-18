"""Compatibility adapter for brainchop-core's embedded model executables.

Only the five embedded checkpoints are supported. Legacy names with different
weights are rejected rather than mapped to a different checkpoint.
"""

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


NATIVE_MODELS = {
    "mindgrab": "Skull stripping in any modality (native)",
    "mindmap": "18-class cortical and subcortical segmentation (native, default)",
    "mindmap-omni": "Contrast-agnostic 18-class segmentation: T2w, FLAIR, T1w, 7T, ULF, PET, CT (native)",
    "mindsnap": "104-class Desikan-Killiany cortical and subcortical parcellation (native)",
    "mindmap-fast": "Fast lightweight 18-class segmentation (native)",
}
MODEL_ALIASES = {
    "16chan18cls": "mindmap-fast",
    "model16chan18cls": "mindmap-fast",
    "mindmap_omni": "mindmap-omni",
}
CLASS_COUNTS = {"mindgrab": 2, "mindmap-fast": 18, "mindmap": 18, "mindmap-omni": 18, "mindsnap": 104}
_LEGACY_HINTS = {
    "subcortical": "Try 'mindmap' (18-class) or 'mindmap-fast' (fast lightweight).",
    "subcortical_mini": "Try 'mindmap-fast' (fast lightweight 18-class).",
    "tissue_fast": "Try 'mindmap-fast' (18-class) or 'mindmap' with --pve (GM/WM/CSF fractions).",
    "tissue": "Try 'mindmap' with --pve for GM/WM/CSF tissue fractions.",
    "dkatlas": "Try 'mindsnap' (104-class Desikan-Killiany parcellation).",
    "aparc": "Try 'mindsnap' (104-class Desikan-Killiany parcellation).",
}


def unknown_model_message(model_name):
    hint = _LEGACY_HINTS.get(str(model_name).lower(), "")
    extra = f" {hint}" if hint else ""
    return (
        f"{model_name!r} is unavailable in this native release; "
        f"select mindgrab, mindmap-fast, mindmap, mindmap-omni or mindsnap.{extra} "
        "Use brainchop==0.2.5 if you need the retired Python models."
    )


def find_executable(model_name, adapt=True):
    """Prefer this Python environment's scripts over another environment's PATH."""
    name = "brainchop-" + model_name
    package=Path(__file__).parent
    manifest=json.loads((package/'build.json').read_text()) if (package/'build.json').exists() else {}
    if adapt and manifest:
        from .adaptive import select
        package,manifest=select(package,manifest)
    candidate = package / 'bin' / (name + ('.exe' if os.name == 'nt' else ''))
    if not candidate.is_file():
        raise ValueError(f"{name} is missing from this installation; reinstall brainchop.")
    if manifest.get('cpu_target')=='avx2-fma':
        from .adaptive import parse_probe
        try:
            result=subprocess.run([str(package/'bin'/('hardware-probe'+('.exe' if os.name=='nt' else ''))),'--cpu-only'],capture_output=True,text=True,timeout=10)
            cpu=parse_probe(result.stdout)[0] if result.returncode==0 else None
        except (OSError,subprocess.TimeoutExpired): cpu=None
        if cpu!='avx2-fma':
            raise ValueError('this build requires AVX2 and FMA on x86-64; the current CPU cannot be verified as compatible. No inference was run.')
    return str(candidate)


def validate_options(args, model_name):
    """Validate the entire request before launching or writing any volume."""
    if model_name not in NATIVE_MODELS:
        raise ValueError(unknown_model_message(model_name))
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    # Model/backend/flag conflicts are rejected by the native CLI before any
    # output is written; check here only what the adapter itself translates.
    if args.save_conform and model_name == "mindgrab":
        raise ValueError("MindGrab always writes in input space; omit --save-conform.")
    if args.threads is not None and args.threads < 0:
        raise ValueError("--threads must be nonnegative (0 selects automatically).")
    if args.threads is not None and args.native_backend not in (None, "auto", "cpu"):
        raise ValueError("--threads forces CPU execution; omit --backend or select cpu.")
    output_dir = getattr(args, "output_dir", None)
    if output_dir is not None:
        if not Path(output_dir).is_dir():
            raise ValueError(f"--output-dir does not exist or is not a directory: {output_dir}")
        if len(args.input) == 1 and args.output != "output.nii.gz":
            raise ValueError("--output and --output-dir cannot be combined.")
    # `--output-dir out --mask a.nii b.nii` would take scan a as the mask path.
    if _batched(args) and args.mask not in (None, "mask.nii.gz"):
        raise ValueError("--mask PATH applies to one input without --output-dir; use bare "
                         "--mask (writes <output>_mask.nii.gz beside each output).")
    # With --continue-on-error a missing scan fails alone, as in the native batch.
    for path in [] if getattr(args, "continue_on_error", False) else args.input:
        if not Path(path).is_file():
            raise ValueError(f"input does not exist: {path}")
    if args.export_classes and not args.output.endswith((".nii", ".nii.gz")):
        raise ValueError("--export-classes requires a .nii or .nii.gz output path.")


def _batched(args):
    return len(args.input) > 1 or getattr(args, "output_dir", None) is not None


def command(args, model_name, executable, input_path, output_path, mask_path=None):
    """Build native executable argv; input space is the default for all models."""
    cmd = [executable, "-o", output_path]
    if model_name != "mindgrab" and args.save_conform:
        cmd.append("--save-conform")
    for name in ("ct", "comply", "export_classes", "pve", "no_turbo"):
        if getattr(args, name):
            cmd.append("--" + name.replace("_", "-"))
    if args.crop is not None:
        cmd.extend(["--crop", str(args.crop)])
    if args.mask is not None:
        cmd.extend(["--mask", mask_path or args.mask])
    if args.border:
        cmd.extend(["--border", str(args.border)])
    if args.threads is not None:
        cmd.extend(["-cpu", str(args.threads)])
    elif args.native_backend is not None:
        cmd.extend(["-backend", args.native_backend])
    # Absolute input paths also prevent leading '-' from becoming an option.
    cmd.append(os.path.abspath(input_path))
    return cmd


def batch_command(args, model_name, executable, manifest="-"):
    """Build native executable argv for persistent multi-scan --batch mode."""
    cmd = [executable, "--batch", manifest]
    if model_name != "mindgrab" and args.save_conform:
        cmd.append("--save-conform")
    for name in ("ct", "comply", "export_classes", "pve", "no_turbo"):
        if getattr(args, name):
            cmd.append("--" + name.replace("_", "-"))
    if getattr(args, "continue_on_error", False):
        cmd.append("--continue-on-error")
    if args.crop is not None:
        cmd.extend(["--crop", str(args.crop)])
    if args.mask is not None and model_name != "mindgrab":
        # Forward invalid --mask so the native CLI emits its standard rejection.
        cmd.extend(["--mask", args.mask])
    if args.border:
        cmd.extend(["--border", str(args.border)])
    if args.threads is not None:
        cmd.extend(["-cpu", str(args.threads)])
    elif args.native_backend is not None:
        cmd.extend(["-backend", args.native_backend])
    return cmd


def _manifest_safe(path):
    return "\t" not in path and "\n" not in path and "\r" not in path


def export_legacy_filenames(output_path, model_name):
    """The Python CLI always exports uncompressed <base>_cN.nii raw maps."""
    if not output_path.endswith(".nii.gz"):
        return
    base = output_path[:-7]
    for index in range(CLASS_COUNTS[model_name]):
        source = Path(f"{base}_c{index}.nii.gz")
        destination = source.with_suffix("")
        with gzip.open(source, "rb") as reader, destination.open("wb") as writer:
            shutil.copyfileobj(reader, writer)
        source.unlink()


def run(args, model_name, output_path_for):
    validate_options(args, model_name)
    executable = find_executable(model_name)
    pairs = [
        (input_path, output_path_for(args, model_name, index, input_path))
        for index, input_path in enumerate(args.input)
    ]
    # One shared --mask path would be overwritten by every scan; derive one per output.
    masks = [out[:-7] + "_mask.nii.gz"
             if args.mask is not None and _batched(args) and out.endswith(".nii.gz")
             else args.mask for _, out in pairs]
    if len(pairs) > 1:
        sources = {os.path.abspath(inp) for inp, _ in pairs}
        maps = ([f"c{i}" for i in range(CLASS_COUNTS[model_name])] if args.export_classes
                else []) + (["gm", "wm", "csf", "brain"] if args.pve else [])
        dests = [os.path.abspath(p) for (_, out), m in zip(pairs, masks)
                 for p in [out, m] + [f"{out[:-7]}_{n}{ext}" for n in maps
                                      for ext in (".nii.gz", ".nii")] if p]
        if len(set(dests)) < len(dests) or sources.intersection(dests):
            raise ValueError("an output or mask path would overwrite an input or another output.")
    # Per-file runs for --export-classes convert each success even when a later scan fails.
    can_batch = len(pairs) > 1 and not args.export_classes and all(
        _manifest_safe(os.path.abspath(inp)) and _manifest_safe(out)
        for inp, out in pairs
    ) and (args.mask is None or all(map(_manifest_safe, masks)))

    if can_batch:
        lines = []
        for (input_path, output_path), mask_path in zip(pairs, masks):
            abs_in = os.path.abspath(input_path)
            if args.mask is not None and model_name == "mindgrab":
                lines.append(f"{abs_in}\t{os.path.abspath(output_path)}\t"
                             f"{os.path.abspath(mask_path)}\n")
            else:
                lines.append(f"{abs_in}\t{os.path.abspath(output_path)}\n")
        manifest_text = "".join(lines)
        try:
            subprocess.run(
                batch_command(args, model_name, executable, "-"),
                input=manifest_text,
                text=True,
                check=True,
            )
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        except subprocess.CalledProcessError as exc:
            # Native stderr is inherited, and a failure never triggers a different model.
            raise SystemExit(exc.returncode if exc.returncode > 0 else 128 - exc.returncode)
        kind = "partial-volume maps for " if args.pve else ""
        for _, output_path in pairs:
            if args.export_classes:
                export_legacy_filenames(output_path, model_name)
            print(f"brainchop :: Saved {kind}{output_path}", flush=True)
        print("brainchop :: Done!", flush=True)
        return

    failed = False
    for index, ((input_path, output_path), mask_path) in enumerate(zip(pairs, masks)):
        print(f"brainchop :: [{index + 1}/{len(pairs)}] {input_path}", flush=True)
        try:
            subprocess.run(command(args, model_name, executable, input_path, output_path,
                                   mask_path), check=True)
            if args.export_classes:
                export_legacy_filenames(output_path, model_name)
        except KeyboardInterrupt:
            raise SystemExit(130) from None
        except (subprocess.CalledProcessError, OSError) as exc:
            code = getattr(exc, "returncode", 1)
            if isinstance(exc, OSError):
                print(f"brainchop: {input_path}: {exc}", file=sys.stderr, flush=True)
            if getattr(args, "continue_on_error", False) and code > 0:
                failed = True
                continue
            # Native stderr is inherited, and a failure never triggers a different model.
            raise SystemExit(code if code > 0 else 128 - code)
        kind = "partial-volume maps for " if args.pve else ""
        print(f"brainchop :: Saved {kind}{output_path}", flush=True)
    if failed:
        raise SystemExit(1)
    print("brainchop :: Done!", flush=True)
