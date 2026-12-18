#!/usr/bin/env python3
"""Integration tests for native --batch mode, dispatcher forwarding, error handling
(fail-fast vs --continue-on-error), and session reuse across scans: single and
batch runs share one engine path, so parity here guards against session state
(scratch buffers, PVE priors) leaking from one scan into the next.

Uses only the Python standard library. Skips binary execution tests if native
executables have not been built in src/.
"""

import gzip
import os
import shutil
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TEST_DIR = ROOT / "test"
sys.path.insert(0, str(TEST_DIR))
import nii_diff


def _exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return SRC / (name + suffix)


def _make_nifti(shape, datatype, payload_bytes, pixdim=(1.0, 1.0, 1.0),
                sform=None, scl_slope=1.0, scl_inter=0.0) -> bytes:
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    ndim = len(shape)
    dims = [ndim, *shape, *([1] * (7 - ndim))]
    struct.pack_into("<8h", hdr, 40, *dims)
    bitpix = {2: 8, 4: 16, 8: 32, 16: 32, 64: 64}[datatype]
    struct.pack_into("<h", hdr, 70, datatype)
    struct.pack_into("<h", hdr, 72, bitpix)
    struct.pack_into("<8f", hdr, 76, 1.0, pixdim[0], pixdim[1], pixdim[2], 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<2f", hdr, 112, scl_slope, scl_inter)
    struct.pack_into("<2h", hdr, 252, 0, 1)  # qform_code=0, sform_code=1
    if sform is None:
        sform = (
            pixdim[0], 0.0, 0.0, 0.0,
            0.0, pixdim[1], 0.0, 0.0,
            0.0, 0.0, pixdim[2], 0.0,
        )
    struct.pack_into("<12f", hdr, 280, *sform)
    hdr[344:348] = b"n+1\x00"
    return bytes(hdr) + payload_bytes


def _make_variant_inputs(tmp_dir: Path) -> dict[str, Path]:
    """Create small-brain (<500 mL) and invalid test volumes."""
    # 1. Small skull-stripped brain (< 500 mL: >96% exact zeros inside 256^3,
    #    triggering foreground quantile fallback in normalize_input!)
    t1_crop_blob = nii_diff.read(str(TEST_DIR / "t1_crop.nii.gz"))
    crop_vals = bytearray(t1_crop_blob[352:])
    small = bytearray(len(crop_vals))
    # Keep only a 76x76x76 central core (~439 mL < 838.9 mL threshold)
    for z in range(90, 166):
        z_off = z * 65536
        for y in range(90, 166):
            row = z_off + y * 256
            small[row + 90 : row + 166] = crop_vals[row + 90 : row + 166]
    small_path = tmp_dir / "small_brain_u8.nii.gz"
    small_path.write_bytes(gzip.compress(t1_crop_blob[:352] + bytes(small)))

    # 2. Invalid inputs for error-handling tests
    const_path = tmp_dir / "constant_zero.nii"
    const_path.write_bytes(_make_nifti((8, 8, 8), 16, struct.pack("<f", 0.0) * 512))

    fourd_path = tmp_dir / "vol_4d.nii"
    fourd_path.write_bytes(_make_nifti((8, 8, 8, 2), 16, struct.pack("<f", 1.0) * 1024))

    return {
        "2mm": TEST_DIR / "t1_2mm.nii.gz",
        "small_brain": small_path,
        "constant": const_path,
        "4d": fourd_path,
    }


def _assert_bit_exact_nifti(tc: unittest.TestCase, ref_path: Path, cand_path: Path, label: str):
    a = nii_diff.read(str(ref_path))
    b = nii_diff.read(str(cand_path))
    tc.assertEqual(len(a), len(b), f"{label}: byte length mismatch")
    tc.assertEqual(a[:352], b[:352], f"{label}: 352-byte NIfTI header (including descrip) differs")
    tc.assertEqual(a[352:], b[352:], f"{label}: voxel payload differs")


@unittest.skipUnless(
    _exe("brainchop-mindmap-fast").is_file() and _exe("brainchop").is_file(),
    "native executables not built in src/",
)
class NativeBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bc-batch-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _run(self, cmd, stdin_text=None, env_extra=None, cwd=None):
        env = dict(os.environ)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [str(c) for c in cmd],
            input=stdin_text,
            text=True,
            capture_output=True,
            env=env,
            cwd=cwd,
        )

    def test_cli_parse_and_manifest_validation_guards(self):
        mm = _exe("brainchop-mindmap-fast")
        in1 = TEST_DIR / "t1_2mm.nii.gz"
        manifest = self.root / "m.tsv"
        manifest.write_text(f"{in1}\t{self.root / 'o.nii.gz'}\n", encoding="utf-8")

        # --batch combined with positional input -> exit 2
        r = self._run([mm, "--batch", manifest, in1])
        self.assertEqual(r.returncode, 2, r.stderr)

        # -o combined with --batch / several inputs -> exit 2
        r = self._run([mm, "-o", self.root / "x.nii.gz", "--batch", manifest])
        self.assertEqual(r.returncode, 2, r.stderr)
        r = self._run([mm, "-o", self.root / "x.nii.gz", in1, in1])
        self.assertEqual(r.returncode, 2, r.stderr)

        # Dispatcher forwards --help to the model, which lists the batch flags
        r = self._run([_exe("brainchop"), "-m", "mindmap-fast", "--help"])
        self.assertEqual(r.returncode, 0)
        for flag in ("--batch", "--output-dir", "--continue-on-error"):
            self.assertIn(flag, r.stdout)

        # -o combined with --output-dir -> exit 2
        r = self._run([mm, "-o", self.root / "x.nii.gz", "--output-dir", self.root, in1])
        self.assertEqual(r.returncode, 2, r.stderr)

        # Missing --output-dir -> exit 2
        r = self._run([mm, "--output-dir", self.root / "does_not_exist", in1])
        self.assertEqual(r.returncode, 2, r.stderr)

        # Empty / comment-only manifest -> exit 2
        r = self._run([mm, "--batch", "-"], stdin_text="\n# comment only\n   \n")
        self.assertEqual(r.returncode, 2, r.stderr)

        # 1-column manifest without --output-dir -> exit 2
        r = self._run([mm, "--batch", "-"], stdin_text=f"{in1}\n")
        self.assertEqual(r.returncode, 2, r.stderr)

        # 3-column mask manifest on non-mindgrab model -> exit 2
        r = self._run([mm, "--batch", "-"],
                      stdin_text=f"{in1}\t{self.root / 'o.nii.gz'}\t{self.root / 'm.nii.gz'}\n")
        self.assertEqual(r.returncode, 2, r.stderr)

        # 4-column manifest -> exit 2
        r = self._run([mm, "--batch", "-"],
                      stdin_text=f"{in1}\t{self.root / 'o.nii.gz'}\ta\tb\n")
        self.assertEqual(r.returncode, 2, r.stderr)

        # Two scans writing one path -> exit 2 before any write (data loss guard)
        r = self._run([mm, "--batch", "-"],
                      stdin_text=f"{in1}\t{self.root / 'o.nii.gz'}\n{in1}\t{self.root / 'o.nii.gz'}\n")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse((self.root / "o.nii.gz").exists())

        # --export-classes writes <stem>_cN beside an output; another scan's input there -> exit 2
        r = self._run([mm, "--export-classes", "--batch", "-"],
                      stdin_text=f"{in1}\t{self.root / 'case.nii.gz'}\n"
                                 f"{self.root / 'case_c0.nii.gz'}\t{self.root / 'o2.nii.gz'}\n")
        self.assertEqual(r.returncode, 2, r.stderr)

        # Rerunning a glob in the output dir: the CLI's ./ prefix must not hide the clash
        scan = self.root / "scan.nii.gz"
        shutil.copy(in1, scan)
        shutil.copy(in1, self.root / "scan_mindmap-fast_1.nii.gz")
        r = self._run([mm, "--output-dir", ".", "scan.nii.gz", "scan_mindmap-fast_1.nii.gz"],
                      cwd=self.root)
        self.assertEqual(r.returncode, 2, r.stderr)

        # `--output-dir d --mask a b` must not take scan a as the mask path -> exit 2
        r = self._run([_exe("brainchop-mindgrab"), "--output-dir", self.root, "--mask", self.root / "a.nii.gz", in1])
        self.assertEqual(r.returncode, 2, r.stderr)

    def test_mixed_geometry_parity_and_dispatcher_and_error_handling(self):
        vols = _make_variant_inputs(self.root)
        mm_fast = _exe("brainchop-mindmap-fast")
        dispatch = _exe("brainchop")

        # 1. Single-scan reference outputs (auto backend, e.g. Metal/CUDA/CPU)
        # 2mm after small_brain catches session state leaking between scans.
        order = ["2mm", "small_brain", "2mm"]
        refs = {}
        for key in ("2mm", "small_brain"):
            ref_out = self.root / f"ref_{key}.nii.gz"
            r = self._run([mm_fast, "-o", ref_out, vols[key]])
            self.assertEqual(r.returncode, 0, r.stderr)
            refs[key] = ref_out

        # 2. Pipelined --batch via dispatcher stdin
        batch_outs = [self.root / f"batch_pipe_{i}.nii.gz" for i in range(len(order))]
        manifest_text = "# mixed geometry test\n" + "".join(
            f"{vols[k]}\t{o}\n" for k, o in zip(order, batch_outs)
        )
        r = self._run([dispatch, "-m", "mindmap-fast", "--batch", "-"],
                      stdin_text=manifest_text,
                      env_extra={"BRAINCHOPC_PIPELINE": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        for i, (key, cand) in enumerate(zip(order, batch_outs)):
            _assert_bit_exact_nifti(self, refs[key], cand, f"pipelined[{i}] ({key})")

        # 3. Sequential persistent --batch (BRAINCHOPC_PIPELINE=0) via positional + --output-dir
        pos_dir = self.root / "pos_out"
        pos_dir.mkdir()
        r = self._run(
            [dispatch, "-m", "mindmap-fast", "--output-dir", pos_dir, vols["2mm"], vols["small_brain"]],
            env_extra={"BRAINCHOPC_PIPELINE": "0"},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        _assert_bit_exact_nifti(self, refs["2mm"], pos_dir / "t1_2mm_mindmap-fast_1.nii.gz", "pos[0]")
        _assert_bit_exact_nifti(self, refs["small_brain"], pos_dir / "small_brain_u8_mindmap-fast_2.nii.gz", "pos[1]")

        # 4. Error handling: fail-fast (default) vs --continue-on-error
        ff_0 = self.root / "ff_0.nii.gz"
        ff_1 = self.root / "ff_1.nii.gz"
        ff_2 = self.root / "ff_2.nii.gz"
        bad_manifest = (
            f"{vols['2mm']}\t{ff_0}\n"
            f"{vols['constant']}\t{ff_1}\n"
            f"{vols['2mm']}\t{ff_2}\n"
        )
        r = self._run([mm_fast, "--batch", "-"], stdin_text=bad_manifest,
                      env_extra={"BRAINCHOPC_PIPELINE": "0"})
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertTrue(ff_0.is_file())
        self.assertFalse(ff_1.is_file())
        self.assertFalse(ff_2.is_file())

        # Pipelined fail-fast with corrupt 4D input
        pff_0 = self.root / "pff_0.nii.gz"
        pff_1 = self.root / "pff_1.nii.gz"
        pff_2 = self.root / "pff_2.nii.gz"
        r = self._run(
            [mm_fast, "--batch", "-"],
            stdin_text=f"{vols['2mm']}\t{pff_0}\n{vols['4d']}\t{pff_1}\n{vols['2mm']}\t{pff_2}\n",
            env_extra={"BRAINCHOPC_PIPELINE": "1"},
        )
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertFalse(pff_1.is_file())
        self.assertFalse(pff_2.is_file())

        # A failed write must cancel the scan already in inference.
        bad_out = self.root / "missing" / "out.nii.gz"
        r = self._run([mm_fast, "--batch", "-"],
                      stdin_text=f"{vols['2mm']}\t{bad_out}\n{vols['2mm']}\t{pff_2}\n",
                      env_extra={"BRAINCHOPC_PIPELINE": "1"})
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("unable to write", r.stderr)
        self.assertFalse(pff_2.exists())

        # --continue-on-error (pipelined): processes scan 0 and scan 2 despite scan 1 missing/constant
        coe_0 = self.root / "coe_0.nii.gz"
        coe_1 = self.root / "coe_1.nii.gz"
        coe_2 = self.root / "coe_2.nii.gz"
        coe_3 = self.root / "coe_3.nii.gz"
        coe_manifest = (
            f"{vols['2mm']}\t{coe_0}\n"
            f"{self.root / 'missing.nii.gz'}\t{coe_1}\n"
            f"{vols['constant']}\t{coe_2}\n"
            f"{vols['small_brain']}\t{coe_3}\n"
        )
        r = self._run([mm_fast, "--batch", "-", "--continue-on-error"],
                      stdin_text=coe_manifest,
                      env_extra={"BRAINCHOPC_PIPELINE": "1"})
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertTrue(coe_0.is_file())
        self.assertFalse(coe_1.is_file())
        self.assertFalse(coe_2.is_file())
        self.assertTrue(coe_3.is_file())

    def test_mindgrab_batch_with_per_scan_masks_and_pve_batch_parity(self):
        mg = _exe("brainchop-mindgrab")
        mm = _exe("brainchop-mindmap")
        if not (mg.is_file() and mm.is_file()):
            self.skipTest("mindgrab/mindmap binaries not built")
        vols = _make_variant_inputs(self.root)

        # MindGrab 3-column mask manifest, pipelined so masks go through writeback
        ref_mg = self.root / "ref_mg.nii.gz"
        ref_mask = self.root / "ref_mask.nii.gz"
        r = self._run([mg, "-o", ref_mg, "--mask", ref_mask, vols["2mm"]])
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = [(self.root / f"b_mg_{i}.nii.gz", self.root / f"b_mask_{i}.nii.gz") for i in range(2)]
        r = self._run([mg, "--batch", "-"],
                      stdin_text="".join(f"{vols['2mm']}\t{o}\t{m}\n" for o, m in rows),
                      env_extra={"BRAINCHOPC_PIPELINE": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        for i, (out, mask) in enumerate(rows):
            _assert_bit_exact_nifti(self, ref_mg, out, f"mindgrab batch[{i}]")
            _assert_bit_exact_nifti(self, ref_mask, mask, f"mindgrab mask[{i}]")

        # MindMap --pve batch parity across mixed geometry (2mm + small_brain)
        ref_pve_0 = self.root / "ref_pve_0.nii.gz"
        ref_pve_1 = self.root / "ref_pve_1.nii.gz"
        self.assertEqual(self._run([mm, "--pve", "-o", ref_pve_0, vols["2mm"]]).returncode, 0)
        self.assertEqual(self._run([mm, "--pve", "-o", ref_pve_1, vols["small_brain"]]).returncode, 0)

        b_pve_0 = self.root / "b_pve_0.nii.gz"
        b_pve_1 = self.root / "b_pve_1.nii.gz"
        r = self._run(
            [mm, "--pve", "--batch", "-"],
            stdin_text=f"{vols['small_brain']}\t{b_pve_1}\n{vols['2mm']}\t{b_pve_0}\n",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        for tissue in ("gm", "wm", "csf", "brain"):
            _assert_bit_exact_nifti(
                self,
                self.root / f"ref_pve_0_{tissue}.nii.gz",
                self.root / f"b_pve_0_{tissue}.nii.gz",
                f"pve batch[0] {tissue}",
            )
            _assert_bit_exact_nifti(
                self,
                self.root / f"ref_pve_1_{tissue}.nii.gz",
                self.root / f"b_pve_1_{tissue}.nii.gz",
                f"pve batch[1] {tissue}",
            )

    def test_cpu_persistent_session_batch_parity(self):
        mm_fast = _exe("brainchop-mindmap-fast")
        vols = _make_variant_inputs(self.root)
        ref_0 = self.root / "cpu_ref_2mm.nii.gz"
        ref_1 = self.root / "cpu_ref_small.nii.gz"
        self.assertEqual(self._run([mm_fast, "-cpu", "0", "-o", ref_0, vols["2mm"]]).returncode, 0)
        self.assertEqual(self._run([mm_fast, "-cpu", "0", "-o", ref_1, vols["small_brain"]]).returncode, 0)

        b0 = self.root / "cpu_b0.nii.gz"
        b1 = self.root / "cpu_b1.nii.gz"
        r = self._run(
            [mm_fast, "-cpu", "0", "--batch", "-"],
            stdin_text=f"{vols['small_brain']}\t{b1}\n{vols['2mm']}\t{b0}\n",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        _assert_bit_exact_nifti(self, ref_0, b0, "cpu batch[0]")
        _assert_bit_exact_nifti(self, ref_1, b1, "cpu batch[1]")


if __name__ == "__main__":
    unittest.main()
