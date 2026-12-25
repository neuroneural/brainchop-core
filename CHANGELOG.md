# Changelog

All notable changes to BrainChop Core are documented in this file.

## [1.2.3] - 2026-12-25

Cuts WebGPU V4 binary-mask readback IPC `8×` (`16.0 → 2.0 MiB`) and lowers `mindgrab-fast` peak GPU memory by `-14.00 MiB` with zero voxel diffs (`#26`), while hardening macOS `arm64` cross-compilation and release packaging (`#27`).

### WebGPU V4 Performance & Memory (`@brainchop/core`)
- **Bit-Packed `2.0 MiB` Binary Mask Readback & `-14.00 MiB` `mindgrab-fast` Workspace Shrink (`#26`):** Packs `256^3` binary labels (`0`/`1`) into `2.0 MiB` (`524,288` `u32` words) on the GPU (`transpose_bitpack_u8_v4` / `bitpack_linear_u8_v4`) before `copyBufferToBuffer` + `mapAsync`, cutting GPU→Renderer readback transfer `8×` (`16.0 → 2.0 MiB`) for `mindgrab-fast` and `mindgrab` across `std` and `LowMem128` (Tiers 1/2/3), and shrinking `mindgrab-fast`'s `readbackBuf` to reduce peak live GPU memory from `381.67 → 367.67 MiB` (`std`) and `285.80 → 271.80 MiB` (`LowMem128`) with `0` differing voxels.
- **Cooperative `normWgsl` Staging, `16`-Row Halo Fan-Out & Zero-Alloc Cone Schedules (`#26`):** Vectorizes `act4(vec4<f32>)` across `normWgsl`/`clsWgsl`, stages GroupNorm moments into shared memory (`cs <= 32`), fans normalized background rows across `16` halo rows per workgroup in `norm_halo_fill` (with automatic `16 KiB` workgroup-storage fallback for `cs > 32`), prunes dead `nclass === 2` classifier lanes, caches `prep_in_u8` LUT UBOs, and eliminates ~55 per-inference `64 KiB` TypedArray allocations (`~3.6 MiB` GC churn) in `computeConeSchedule`.

### Build, CI & Release Packaging
- **First-Class `MACOS_ARCH` Cross-Compilation & `macos-15-intel` `arm64` Release Builds (`#27`):** Hardens `src/Makefile` and `packaging/` for deterministic Darwin `MACOS_ARCH=arm64` cross-builds (`LIBRARY_PATH`/`CPATH` isolation, target-arch `hardware-probe`, `lipo`/`codesign`/`minos 13.2`/`Metal.framework` Mach-O audits) and moves macOS CI and `macosx_14_0_arm64` wheel / Homebrew tarball builds onto `macos-15-intel`.

## [1.2.2] - 2026-12-24

Upgrades the shipped **`mindgrab-fast` (`MindGrab-8`)** weights to **`v1.1` (`v3_b4_locked`)** — cutting native clinical `QIN T1w` superior-crown tissue loss by `-50.4%` with zero architecture, latency, or memory changes — and includes the WebGPU CAT-Lite PVE GPU pipeline from `1.2.1`.

### Model Weights (`mindgrab-fast`)
- **MindGrab-8 `v1.1` Crown-Attenuation & Thick-Slice Hardened Weights (`#25`):** Drop-in `21,178`-parameter weight update (`model.bin` `9860ddd2...`, `model.safetensors` `d0160b6c...`) trained with paired clean→corrupted thick-slice/RF-attenuation consistency and disagreement-gated deep-parenchyma supervision across the 4-source zero-leakage stream. Cuts native `QIN T1w` (`N=54`) superior/crown missed brain volume by **`-50.4%`** (`3.27 → 1.62 mL`; `-48.6%` on the 4 hardest cases), improves `QIN T1w/T2w` Dice (`+0.09/+0.12 pp`), held-out `MRN[0:64]` cortical recall (`99.70%` with `-0.68 pp` less dura), `±90°` HCP rotation Dice (`+0.17 pp`), and 12-cohort clinical/64 mT macro Dice (`95.75%`) with `0` `<85%` failures across all 622 SynthStrip scans.

### WebGPU Partial-Volume Fitting (`@brainchop/core`, `1.2.1`)
- **GPU-Accelerated CAT-Lite PVE Fit & Reslice (`#24`):** Runs tissue-prior blurring, GMM fitting, and PVE reslicing on the GPU in WebGPU V4 with chunked pacing in `paced` mode and automatic fallback to the CPU tissue fit if GPU pipelines are unavailable.

## [1.2.0] - 2026-12-20

Adds the new **`mindgrab-fast`** (8-channel DEEP13, 87.6 kB) fast omnimodal skull-stripping model across every native, GPU, Python, and browser backend alongside major I/O, batching, Metal, CUDA, and WebGPU V4 speedups.

### New Model: `mindgrab-fast`
- **8-Channel DEEP13 Fast Omnimodal Skull Stripping (`#22`):** Ships canonical model `mindgrab-fast` (`87.6 kB` weights, `6.7×` smaller than `mindgrab`) across CPU (FP32 exact + ARM64 I8MM/SDOT/SME + x86-64 AVX2/F16C), Apple Metal, NVIDIA CUDA Driver API (`sm_60..90` + `compute_90` PTX block-diagonal `WMMA_TILE=32` kernel), AMD ROCm/HIP (`gfx1151`, `1.11 GiB` VRAM, `177 ms` GPU), opt-in OpenCL, Browser WebGPU V4 / WebGL2 / Threaded CPU WASM (`@brainchop/core/mindgrab-fast`), and Python CLI/API, while keeping published `mindgrab` intact (`--crop` disabled on `mindgrab-fast`).

### Performance & Architecture Across Native and Browser Backends
- **Fast Zero-Copy `.nii.gz` I/O (`#15`):** Vendored static `libdeflate` v1.27 for significantly faster NIfTI gzip decompression and compression with FIFO and zlib compatibility.
- **Persistent Pipelined `--batch` Mode & Unified Sessions (`#16`, `#20`):** Added `--batch MANIFEST`, `--output-dir`, and `--continue-on-error` across native C, the unified `brainchop` dispatcher, and Python CLI/API, routing single scans through persistent backend sessions with minimal peak memory.
- **Apple Metal & Turbo Accuracy/Speed Pareto (`#17`, `#19`):** Added decode-once threadgroup row staging in M1–M4 Metal simdgroup conv, per-block u8 scales, final-layer cone acceleration, and WebGPU V4 square-law GELU.
- **Parallelized `--pve` Post-Processing (`#18`):** Parallelized CAT-Lite tissue-fraction post-processing with zero-diff parity.
- **Faster Pure-JS WebGPU V4 Non-Inference I/O Pipeline (`#21`):** Fused decode/LUT/256-bin histogram (`O(256)` quantiles), row-clipped/axis-aligned JS conform, run-based `BWLabeler` CCL, and fast reslice — bringing `mindgrab-fast` under `700 ms` E2E on Apple M1 Chrome WebGPU.
- **Unified WebGL2 & Coalesced/Aligned CUDA WMMA (`#23`):** Unified WebGL2 `CS=8`/`CS=16` two-slice shaders, folded CUDA `CS=8` WMMA into the generic path with contiguous 64-byte coalesced warp stores (`3.1–3.3%` faster on `mindgrab`), and enforced strict 256-bit `wmma::load_matrix_sync` pointer alignment for forward compatibility on `compute_90` PTX / Blackwell.

## [1.1.7] - 2026-12-03

Fixes the iOS/iPadOS WebGPU crash on 24-channel models, post-crash tab freezes, and `pve` (`segmentTissues`) Jetsam tab reloads on iPhone/iPad while preserving desktop macOS Apple Silicon performance and bit-exact outputs.

### iOS / WebGPU Stability & Memory (`@brainchop/core`)
- **iOS/iPadOS `LowMem128 + paced` Routing (`#13`):** Split `isIOS` detection (`iPhone|iPad|iPod`, `CriOS`, `FxiOS`, and iPadOS desktop-mode `Macintosh` + `maxTouchPoints > 1`, with worker-safe fallback) out of desktop `isApple` in `detectV4Platform()`. iOS/iPadOS now defaults to `LowMem128 + paced` (`reason=ios`, ~678 MiB chunked submissions) instead of the desktop Apple Silicon `std + single` path (~1,016 MiB unpaced), while honoring explicit `?webgpuMode=standard` overrides and leaving desktop macOS M1–M5 untouched (`layout=std exec=single reason=apple`).
- **Bounded WebGPU Recovery Timeouts & Worker Reset (`#13`):** Added bounded timeouts to WebGPU adapter/device acquisition (`requestAdapter`, `requestDevice`) and Layer 3 safe-mode `requestFreshDevice()` so a wedged iOS WebKit GPU process can no longer hang indefinitely, and cleanly terminates/resets a wedged worker so subsequent runs in the same tab recover cleanly.
- **Automatic `webgpu → webgl2/cpu` Failover Under `backend: 'auto'` (`#13`):** When `backend: 'auto'` is active (no explicit `backend: 'webgpu'` and no caller-supplied `device`) and WebGPU still fails with `device-lost`, OOM, or device-acquisition timeout after Layer 3 safe-mode retry, marks WebGPU unhealthy for the session and automatically fails over to WebGL2 (if supported and non-software) or threaded WASM CPU instead of throwing a hard error.
- **Worker-Safe Safe-Mode Persistence (`#13`):** Added an in-memory safe-mode fallback alongside `localStorage` in `gpu-compatibility.js` and worker-side persistence handling so Layer 3 safe-mode downgrades survive retries and subsequent runs inside Web Workers where `localStorage` is unavailable.
- **Peak-Memory Reduction for `pve` / `segmentTissues` (`#13`):** Releases the pooled WebGPU workspace before CPU CAT-Lite partial-volume postprocessing, updates tissue priors in-place instead of allocating 3 extra 64 MiB `Float32Array` buffers, drops `catLiteIntensity` immediately after fitting, and quantizes the `brain` (`gm + wm`) output directly to `Uint8Array` — cutting ~1.1 GiB of combined GPU + JS peak RAM on 256³ scans with bit-exact parity (`0` differing bytes across `gm`, `wm`, `csf`, and `brain`).

## [1.1.6] - 2026-12-03

Fixes WebGPU frontal-only / anterior-extrusion segmentation corruption on Windows Chrome + NVIDIA Ampere (`neuroneural/brainchop#83`) by switching all subgroup conv shaders to 1D `@workgroup_size(256, 1, 1)` and hoisting divergent moment stores, and adds Metal 4 `matmul2d` convolution acceleration for Apple10 (M5) GPUs.

### WebGPU Portability & Diagnostics (`@brainchop/core`)
- **1D `@workgroup_size(256, 1, 1)` Conv Workgroups (`#12`):** Converted all four subgroup conv entrypoints (`conv0` and `conv_int8` in both `std` and `LowMem128`) from 2D `@workgroup_size(64, 4, 1)` to 1D `@workgroup_size(256, 1, 1)` (`lidx → (lidx & 63u, lidx >> 6u)`). Prevents HLSL Shader Model 6.6+ / NVIDIA D3D12 drivers from swizzling 2D workgroups into `16 × 2` warps that split each 32-lane half-row across two subgroups (verified on live Windows Chrome 158 + NVIDIA Ampere: `bad=117, maxErr=638` → `bad=0, maxErr=1.2e-4`).
- **Hoisted Branchless Coalesced Subgroup Epilogues (`#12`):** Eliminated all interleaved per-channel `if (slane == 0u)` moment writes across `buildStdEpilogue`, `build128Epilogue`, and `buildSgSmallDecls` (defense-in-depth against `crbug.com/535116173`), accumulating moments branchlessly via `select()` and emitting one coalesced warp store after all subgroup reductions finish.
- **Subgroup Diagnostics & Escape Hatch (`#12`):** Surfaced active subgroup mode and hardware subgroup range (`sg=<mode>(<min>-<max>)`) in `[WebGPU-V4]` plan logs, and exposed `disableSubgroups?: boolean` in `SegmentOptions` and `?disableSubgroups=1` URL overrides.

### Apple Silicon Performance (`C` / Metal)
- **Metal 4 `matmul2d` Conv on Apple10 / M5 (`#9`):** Added implicit-GEMM tensor-unit convolution kernel in `src/metal_turbo.h` for Apple10 (M5) GPUs (e.g., M5 Max `mindmap` 2.63 → 2.06 s, `mindsnap` 2.62 → 2.05 s, `mindgrab` 2.88 → 2.13 s), with automatic fallback on M1–M4 and pre-macOS 26 SDK compatibility (`BRAINCHOPC_METAL_NO_TENSOR=1` override).

## [1.1.5] - 2026-11-30

Hardens the WebGL2 browser fallback against OS GPU hangcheck watchdogs (`GL_CONTEXT_LOST` `0x0507`) on integrated GPUs such as Intel UHD 620 in Firefox (Linux and macOS), and adds automatic runtime fallback from WebGL2 to threaded WASM CPU under `backend: 'auto'` on cross-origin-isolated pages.

### WebGL2 & Browser Resilience (`C` & `@brainchop/core`)
- **Adaptive WebGL2 GPU Pacing (`#10`):** `src/backend_webgl2.c` calibrates GPU burst pacing on layer 1 (~180 ms chunks on slow iGPUs, single per-layer drain on fast GPUs with ~0.5% measured overhead in Firefox on Apple M1) and `src/webgl2_pve.h` paces PVE prior stages every 64 slices, preventing un-flushed 25-layer bursts from tripping Linux `i915`, macOS, or Windows TDR GPU watchdogs.
- **Linux/Mesa `0x0507` Context-Loss Detection & Masked Software-Rasteriser Guard (`#10`):** Recognizes OpenGL ES 3.2 / Mesa `GL_CONTEXT_LOST` (`0x0507`) alongside `GL_CONTEXT_LOST_WEBGL` (`0x9242`), checks `emscripten_is_webgl_context_lost()` in `gl_failed()`, detects context-loss logs in `js/src/run.ts` before Firefox flips `gl.isContextLost()`, aborts early if a masked software rasteriser crawls past layer 1's calibration guard, and recognizes Firefox's `, or similar` spoofed GPU strings as masked in `detectV4Platform()`.
- **Automatic `webgl2 → cpu` Runtime Fallback (`#10`):** Under `backend: 'auto'`, `@brainchop/core` catches WebGL2 runtime failures (context loss, VRAM OOM, slow-software abort, init stall), releases the GL context, marks WebGL2 unhealthy for the session until `disposeWorker()`, and completes transparently on threaded WASM CPU when cross-origin isolated. Explicit `backend: 'webgl2'` and bad/empty input errors still throw without silent fallback.

## [1.1.4] - 2026-11-27

Replaces nearest-neighbor native label reslicing on thin/isotropic grids with streaming 2×2×2 fixed-point trilinear one-hot label voting (eliminating cortical Moiré terraces and 1-voxel spikes on oblique scans with zero extra volume RAM) and accelerates ARM64 CPU Turbo via whole-row SME convolutions and NEON double-precision block moments.

### Native Label Reslicing (`C` & `@brainchop/core`)
- **Streaming 2×2×2 Trilinear One-Hot Label Voting (`#8`):** Replaced the single-tap nearest-neighbor path (`L <= 1.5001 mm`) in both `src/conform.c` and `js/src/webgpu/reslice-volume.js` with exact fixed-point (`Q = 16384 = 2^14`, integer weights summing to `2^42`) trilinear one-hot label voting, deterministic nearest-neighbor tie-breaking, uniform-8-corner fast path, double-precision affine inversion, and analytic foreground bounding-box row clipping. Eliminates oblique cortical surface spikes (`+1.9–2.1%` Macro Dice, `+2.2–2.3%` Cortex Dice, `+4.8–5.3%` Worst-Class Dice on continuous 0.5 mm ground-truth benchmarks) at `O(1)` extra RAM while preserving bit-exact C↔JS parity (199/199 oracle cases and 0/105M real oblique MRI voxel diffs) and keeping thick-slice midpoint majority voting (`L > 1.5001 mm`) unchanged.

### Performance & Memory Upgrades
- **ARM CPU Turbo (Apple SME & NEON):** SME hidden convolutions run whole rows with predicated edge taps instead of partially filled edge blocks, and the turbo row epilogue is vectorized in NEON with `double` (`float64x2_t`) 64-voxel block moments. Apple M4 Pro end-to-end: **1.27×** `mindmap`, **1.57×** `mindmap-fast`, **1.29×** `mindsnap`, **1.18×** int8 NEON (and **1.20–1.26×** int8 SDOT on Apple M1). Preserves bit-exact turbo and `--no-turbo` outputs.

## [1.1.3] - 2026-11-27

Restores bundler-visible static module worker instantiation in `@brainchop/core` so Vite, Rollup, and Webpack 5 emit the persistent segmentation worker chunk reliably.

### Browser Package (`@brainchop/core`)
- **Static Worker URL Fix:** Restored the direct `new Worker(new URL(__BC_WORKER__, import.meta.url), { type: 'module' })` expression in `js/src/index.ts` while retaining the persistent singleton worker and pooled GPU workspace introduced in `1.1.1`.
- **Bundler Regression Guards:** Added a build-time check in `js/esbuild.config.mjs` (covering `dist/index.js` and all per-model entry points) and a unit assertion in `js/test/webgpu_v4_unit.test.mjs` verifying that every published entry preserves the literal `new Worker(new URL("./worker*.js", import.meta.url), { type: "module" })` call.

## [1.1.2] - 2026-11-27

Upgrades the embedded `mindmap-fast` model (`model16chan18cls`) to clinical-grade MindMap-16 v4.1 weights with the same 84K-parameter architecture and memory footprint, refreshes validation documentation, and standardizes runtime diagnostic log prefixes to `brainchop-core:`.

### Embedded Model Upgrade
- **MindMap-16 v4.1 (`mindmap-fast`):** Replaced legacy v3.5 weights with locked MindMap-16 v4.1 (`model.bin` SHA-256 `f6ea86f9...`, `model.safetensors` SHA-256 `cfc06473...`) at identical ~1.3 GiB peak memory and 2.3 s Apple M1 WebGPU runtime. Delivers clinical-cohort dementia morphometry (OASIS-3 AD vs CN hippocampal `%TBVV` AUROC `0.830`, HarP AD vs CN AUROC `0.881`, Mindboggle-101 Shared-11 Dice `0.822`), thick-slice robustness (`0.772` at 5 mm, `+5.75 pp` over v3.5), lower focal-lesion false positives (`40.0%` surgical resection cavity FP rate), and `2.83%` OASIS-TRT-20 scan–rescan AVD. Updated `src/model_weights_sha.h` and frozen CPU fixtures (`test/labels16*.nii.gz`).

### Diagnostics & Documentation
- **`brainchop-core:` Runtime Log Prefix:** Replaced legacy `brainchopc:` diagnostic, error, tuning, and profiling prefixes with `brainchop-core:` across C/C++/CUDA/HIP/Metal/OpenCL backends, browser WebGPU JS/TS (`@brainchop/core`), and unit/script assertions (preserving `BRAINCHOPC_*` environment variables for backward compatibility).
- **Documentation & Validation Ledger Alignment:** Refreshed `README.md` with compute backend summaries, `v1.1.1` native runtime highlights, locked-ledger validation metrics (including OASIS-3 and resection-cavity rows across all models), and updated SHA-256 weight provenance; aligned `js/README.md`, `docs/building.md`, and `THIRD_PARTY_NOTICES.md` with actual `mindmap-fast` and `mindsnap` CLI/browser capabilities.

## [1.1.1] - 2026-11-26

Non-weight-changing accuracy guards and performance upgrades across native C/CUDA/Metal/CPU engines and Browser WebGPU (`@brainchop/core`), preserving 100% weight compatibility with `1.1.0`.

### Accuracy Guards & PVE Fixes
- **Small-Brain (`< 838.9 mL`) Normalization Guard:** When `q_high <= q_low` on tightly skull-stripped pediatric, infant, or hemispherectomy brains (`histogram[0] >= 95%`), `[q_low, q_high]` now falls back to non-zero foreground quantiles identically across C, CUDA, Metal, and WebGPU (`>= 839 mL` volumes remain bit-identical). Aligned Metal's `normalize_input()` with `BC_MODEL_QUANTILE_MODE`.
- **`mindmap --pve` (`cat_lite`) & Contract Parity:** Included `Brain-Stem (13)` in `BC_PRIOR_WM_MASK` (closing the brainstem hole in `brain_wm` / `brain_brain`), split myelinated deep subcortical nuclei `{7: Thalamus, 10: Pallidum, 17: VentralDC}` 50/50 across GM/WM with `STAT_PURITY = 0.55` to prevent cortical `mu_gm/sd_gm` skew, and aligned the JS `mindmap-fast` PVE capability contract with C.
- **MindGrab Intensity Encoding:** Preserved scaled NIfTI intensities and hardened integer-encoding rules across C and WebGPU.

### Performance & Memory Upgrades
- **Native CUDA ABI 3 (`nvcc 12.8.93`, PTX `8.7`):** Pre-padded 24-channel WMMA weights, fused warp→block→256-stripe FP64 moments inside convolution kernels (preserving byte-for-byte `--tune` invariance), exact `BC_TC_PURE` background row skipping, coalesced `half2` `norm_gelu`, fused L12 + `uint8` classifier, and GPU PVE priors/blur/support (**2.8–3.8×** faster GPU compute, **2.1–3.0×** faster end-to-end CLI wall time on V100 / RTX 2080 Ti).
- **Apple Silicon Metal `--pve` Turbo:** Attached turbo PVE priors, blur, and support kernels directly to Layer-12 `y8` output (`~1.6 GiB` peak footprint vs `~4.0 GiB` FP16 fallback on Apple M1).
- **CPU Turbo on Apple M1 (`ARMv8.2 SDOT`) & Non-VNNI x86-64 (`F16C + AVX2 / AVX-512F`):** Unlocked `vdotq_s32` int8 CPU turbo on Apple M1 (`FEAT_DotProd=1, FEAT_I8MM=0`), added compact `fp16` + `F16C` + `AVX2`/`AVX-512F` kernels and compact 64-voxel block `y8` storage (`~60%` lower peak RAM) with exact `BC_TC_PURE` row skipping.
- **Parallel Native C Host Loops:** Rewrote `src/bwlabel.c` with `uint8` bitshift indexing and parallel z-slab scanline union-find (bit-exact vs 488 browser-oracle phantoms), skipped `private_float_copy` on label/`--pve` CLI runs, and parallelized `conform.c`, `brainchopc.c`, and `cat_lite.c` (**11–20×** faster host pre/post-processing).
- **Browser WebGPU (`@brainchop/core`):** Replaced per-call Worker creation/termination with a lazy persistent singleton Worker + `disposeWorker()`, defaulted warm calls on the same `GPUDevice` to pooled workspace reuse (`keepSharedWorkspace: true`), memoized parsed/packed weights, removed redundant uncompressed output buffer copies, fused constant-input validation into `conform-volume.js`, and reused flat typed-array scratch in `bwlabels.js`.

## [1.1.0] - 2026-11-23

### Breaking Changes

- **Default Model & Output Space (Python CLI, Python API & C Dispatcher):** Compared to `1.0.0` (which shipped on PyPI with `mindmap-fast` and conformed `256³` output by default in the Python CLI/API):
  - Default model is now `mindmap` (full-capacity atrophy-repaired 18-class model) instead of `mindmap-fast`. Pass `-m mindmap-fast` / `model="mindmap-fast"` to retain the faster lightweight model.
  - Default output space is now **native input space** across the C dispatcher, Python CLI, Python API (`save_conform=False`), and browser package. Pass `--save-conform` / `save_conform=True` to preserve the previous conformed `256³` output grid (`--inverse-conform` / `inverse_conform` remain accepted as compatibility aliases).

### Public Release Polish

- **NIfTI-1 Provenance Header:** Stamped version, model, 8-character `model.bin` SHA-256 weight prefix, backend, and precision/mode provenance into the NIfTI-1 `descrip` header (`brainchop <version> <model>/<sha256[:8]> <backend>[ <mode>]`, e.g., `brainchop 1.1.0 mindmap/58006d19 metal turbo`, `brainchop 1.1.0 mindsnap/995cdb52 cpu exact`, `brainchop 1.1.0 mindmap/58006d19 webgpu`) across native and browser outputs.
- **Input Validation & Actionable Diagnostics:** Reject constant / zero-contrast (e.g. all-zero) volumes explicitly in C/WASM and WebGPU instead of emitting hallucinated segmentations; report clear format errors for `.mgz`/`.mgh`/DICOM/NRRD CLI inputs and full dimensions for 4D+ NIfTI inputs; eliminate unused-static compiler warnings in `src/nifti_io.c`.
- **Model Cards, Checksums & Naming:** Added Model Cards with locked validation metrics, honest limitations, and SHA-256 weight provenance table in `README.md`; unified user-facing names (`mindmap`, `mindsnap`, `mindmap-fast`, `mindgrab`, and experimental GM/WM/CSF partial-volume tissue fractions `--pve`), dropping internal nicknames and unproven surface claims.
- **Browser Fallback Progress:** Emit `inference` progress stage when Emscripten CPU/WebGL2 fallback begins execution.
- **Repository & Documentation Hygiene:** Split `docs/building-and-testing.md` into `docs/building.md` and `docs/testing-and-wasm.md`, cleaned dangling internal pointers and archived test tarballs, clarified macOS `14_0` PEP 425 wheel vs `13.2+` native builds and portable wheel CPU ISAs, and updated `THIRD_PARTY_NOTICES.md`.

## [1.0.0] - 2026-11-22

First public release of **BrainChop Core** (`neuroneural/brainchop-core`), replacing the Python/tinygrad runtime (`brainchop==0.2.5`) with a zero-dependency native C/Metal/CUDA/HIP/CPU engine and WebGPU/WebGL2/WASM browser runtime.

### Highlights

- **Embedded Models:** Upgraded embedded checkpoints to **MindMap-24** (`mindmap`), **MindSnap-104** (`mindsnap`), and **MindMap-16** (`mindmap-fast`), alongside modality-agnostic **MindGrab** (`mindgrab`).
- **8-Bit Activation Turbo Mode & Apple M1 Determinism Fix:** Enabled fast 8-bit activation execution by default on Apple Metal, Apple SME, and x86-64 AVX-512 VNNI / AVX-VNNI CPUs (with exact fp32/fp16 available via `--no-turbo`), and fixed an Apple7/M1 `simdgroup_barrier` threadgroup-memory ordering bug in `metal_turbo.h` (`threadgroup_barrier`), ensuring bit-exact run-to-run Metal Turbo determinism.
- **Coil-Flare-Safe Conform & Parity Cleanup:** Unified `f_high = 0.98` conform quantile scaling, `NaN`/`±Inf` sanitization, singular-affine guard, 8-sample majority native-space reslicing, and class-aware connected-component cleanup (`bwlabel_cleanup18`, `bwlabel_cleanup104`) across native and browser runtimes.
- **Portable Prebuilt Wheels & Zero-Dep Python API:** Added prebuilt `win_amd64`, `macosx_arm64`, and `linux_x86_64` wheels with portable ABI checks and zero ML dependencies, plus a backward-compatible stdlib-only `import brainchop` Python API (`Volume`, `load`, `segment`, `save`, `list_models`).
- **Unified Native CLI Dispatcher:** Renamed `brainchop-16chan18cls` to `brainchop-mindmap-fast` and added a tiny zero-dependency C `brainchop` dispatcher for Homebrew, macOS `.pkg`, and standalone Linux/Windows archives.
- **Pure-JS WebGPU V4 Browser Package (`@brainchop/core`):** Replaced `-gpu.wasm` binaries with a pure-JS + WGSL WebGPU V4 runtime supporting `shader-f16`/subgroups/f32 fallback and automatic `LowMem128` + paced Z-chunking for mobile and integrated GPUs, alongside Emscripten WebGL2 and threaded-CPU WASM fallbacks.
- **Explicit-Only OpenCL:** Removed OpenCL from automatic backend selection to avoid slow/TDR-prone integrated-GPU paths; OpenCL remains available via explicit `--backend opencl`.
