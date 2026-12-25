# Model Card: `mindgrab-fast` (MindGrab-8)

**21,178 parameters (`44.7 KiB` FP16) · Omnimodal 3D brain skull stripping · Sub-second in a browser tab · Zero runtime ML dependencies.**

- **Try in browser (local WebGPU, zero upload):** [brainchop.org](https://brainchop.org) → **`⚡🪓🧠 Omnimodal Skull Stripping`**
- **Install:** `pip install brainchop` (`>=1.2.0`) · `brew install neuroneural/tap/brainchop` · `npm install @brainchop/core` (`>=1.2.0`)
- **Repository & Release:** [neuroneural/brainchop-core](https://github.com/neuroneural/brainchop-core) · [v1.2.3](https://github.com/neuroneural/brainchop-core/releases/tag/v1.2.3)
- **License:** MIT

---

## 1. Model Overview

`mindgrab-fast` (**MindGrab-8**) is an 8-channel, 13-layer dilated 3D MeshNet distilled from published **MindGrab** ([Fani et al., *NeuroImage* 2026](https://doi.org/10.1016/j.neuroimage.2026.122074)) for modality-agnostic 3D brain extraction across MRI, CT, PET, angiography, diffusion, EPI, infant, and ultra-low-field scans.

It was built to test whether careful 3D architectural inductive bias and clean-teacher → degraded-student distillation can compete directly with much larger networks without sacrificing accuracy. With **21,178 parameters** (`0.069%` of HD-BET v2's `30.8M` nnU-Net, `99.3%` fewer than SynthStrip's ~`2.9M` U-Net, and `6.9×` fewer than MindGrab's `146K` MeshNet), `mindgrab-fast` delivers competitive or slightly higher aggregate Dice across the 622-scan, 17-collection SynthStrip benchmark while running **4.6–6.6× faster than MindGrab** and **`28×`–`94×` faster than default HD-BET v2** at substantially lower memory — including locally in a plain unflagged web browser tab.

| Property | Value |
| :--- | :--- |
| **CLI / API name** | `mindgrab-fast` (standalone binary: `brainchop-mindgrab-fast`; npm subpath: `@brainchop/core/mindgrab-fast`) |
| **Paper / Checkpoint name** | MindGrab-8 (`v1.1` / `v3_b4_locked`, locked `2026-12-24`; replaces `v1.0`) |
| **Task** | Omnimodal 3D skull stripping / binary brain masking (`2` classes: background, brain) |
| **Architecture** | 8-channel `DEEP13` dilated 3D MeshNet: 13 × `3×3×3` convs with dilations `[1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1]` (`RF = 255` voxels), `GroupNorm(8, 8, affine=True)` + `GELU(tanh)`, `1×1×1` classifier head, **zero skip connections** |
| **Parameters** | **`21,178`** trainable parameters (`20,952` conv + `208` GroupNorm + `18` head) |
| **Shipped Weight Size** | **`44.7 KiB`** (`45,776 B` FP16 `model.safetensors`) · **`85.6 KiB`** (`87,624 B` FP32 `model.bin`) |
| **Compute (`256³` volume)** | **`351.8 GMAC` / `703.6 GFLOPs`** (`7.0×` fewer FLOPs than MindGrab's `4,905.8 GFLOPs`) |
| **Input & Preprocessing** | Any 3D NIfTI-1 volume, auto-conformed to `1 mm` `256³` RAS, quantile-normalized `[q02, q98]` to `[0, 1]` (optional `--ct` Cormack windowing) |
| **Output** | Resliced back to the **original native input voxel grid** (`--mask`, `--border`, `--export-classes`, `--batch`); `--crop` intentionally disabled |
| **Backends** | Apple Metal, NVIDIA CUDA Driver API (`sm_60`–`sm_90` + `compute_90` PTX), AMD ROCm/HIP (`gfx1151`), CPU (Apple SME/NEON, x86-64 AVX2/AVX-512), Browser WebGPU V4 / WebGL2 / Threaded CPU WASM, opt-in OpenCL |
| **Intended Use** | **Research and educational neuroimaging only; not cleared as a medical device for clinical diagnosis.** |

---

## 2. Competitive Accuracy at `0.069%` of the Parameter Count

Across 622 scans spanning 17 SynthStrip collections, `mindgrab-fast` achieved a mean Dice of **`96.02%`**, slightly exceeding **HD-BET v2's `95.76%`** (`96.04%` vs `95.93%` across the `582` MRI scans alone). At the collection level, `mindgrab-fast` led in seven collections, HD-BET v2 led in eight, and two clinical tumor collections (`QIN FLAIR` and `QIN T2w`) were statistically tied (`7–8–2`, paired two-sided Wilcoxon `p < 0.05`). That close agreement in aggregate accuracy is particularly striking given the difference in model capacity: with **21,178 parameters**, `mindgrab-fast` uses **`0.069%` of HD-BET v2's parameter count** (`1,454×` smaller) and runs locally in a browser using less than a second of GPU time on an Apple M1.

| Model | Architecture | Parameters | Weight Size | Compute (`256³`) | Skip Connections | Browser WebGPU |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **HD-BET v2** (`v2.0.1`, *clinical MRI*) | 6-stage `PlainConvUNet` (`nnUNetv2`, `20` tiles) | 30,785,994 | `117.8 MiB` `.pth` (`109.4 MiB` zip) | — | Yes | No |
| **deepbet** (Fisch et al., 2024; *T1w*) | 2-stage LinkNet3D (`bbox` + `mask`) | 4,252,516 | `16.6 MiB` (FP32) / `8.12 MiB` (FP16) | — | Yes | ~1 s *(WebGPU/WASM)* |
| **SynthStrip** (Hoopes et al., 2022) | 3D U-Net | ~2.9M | ~`11 MiB` (FP32) | — | Yes | No |
| **MindGrab** (Fani et al., 2026) | 15ch 25L MeshNet | 146,205 | `571 KiB` (FP32) / `288 KiB` (FP16) | `4,906 GFLOPs` | No | `3.69 s` GPU (`707 MiB`) |
| **`mindgrab-fast` (MindGrab-8)** | **8ch 13L `DEEP13` MeshNet** | **21,178** | **`85.6 KiB` (FP32) / `44.7 KiB` (FP16)** | **`704 GFLOPs`** | **No** | **`0.56 s` GPU (`390 MiB`)** |

Three design choices explain why a **21K-parameter** network matches or outperforms models **7× to 1,454× larger**:

1. **Geometry-matched dilation schedule (`DEEP13`):** Starting with fine local denoising (`d = 1, 3, 5, 7`), expanding to full-head context (`d = 31`, `RF = 255 mm`), and refining back to `1 mm` boundaries beat deeper 15- and 20-layer spectral schedules (`[16, 8, 4, 2, 1]×k`) by `+6.3 pp` and `+1.3 pp` Dice in controlled ablations — while keeping every layer's weights small enough to stay hot in GPU constant/L1 cache.
2. **Clean-teacher → degraded-student distillation:** During training, the frozen `MindGrab` teacher always sees clean full-head (or Cormack-enhanced CT) anatomy, while `mindgrab-fast` sees paired severe corruptions (raw-HU CT, pediatric `0.55–0.82×` scale, 64 mT Rician noise, strong B1 bias, `2–6×` thick slices, heavy PET blur, sharp FOV slab cutoffs). That teaches the 21K student to predict uncorrupted boundaries directly on hard inputs — letting it outperform its own teacher on CT, EPI, and infant scans.
3. **Training-only capacity folded algebraically to zero runtime cost:** Reparameterized weight normalization (`RepWNConv3d`) and auxiliary multi-scale deep supervision (`DeepSup`) boost optimization during training and fold out with `0.00` numerical error before export.

---

## 3. Accuracy & Robustness Benchmarks

**Strict Zero-Leakage Evaluation Protocol:** The `v1.1` (`v3_b4_locked`) checkpoint was fine-tuned from `v1.0` with paired clean→corrupted thick-slice/RF-attenuation consistency and disagreement-gated deep-parenchyma supervision, selected exclusively on a 644-view internal validation gate (`MRN dev64` [`id ≥ 64`] + held-out clinical CT/7T), and **SHA-256 locked (`2026-12-24T03:57:00Z`) before touching SynthStrip, `MRN[0:64]`, or any external evaluation cohort**. Compared to `v1.0`, `v1.1` cuts native-grid `QIN T1w` (`N = 54`) superior/crown missed brain volume by **`-50.4%`** (`3.27 → 1.62 mL`, paired 95% CI `[-2.96, -0.61] mL`; **`-48.6%`** on the 4 hardest scans, `30.79 → 15.82 mL`) and lifts held-out `MRN[0:64]` cortical recall to **`99.70%`** (`+0.02 pp`, with dural inclusion reduced from `74.29% → 73.61%`) with zero architecture or latency change. All `mindgrab-fast` metrics below were evaluated in exact `@brainchop/core` WebGPU V4 **INT8** (`int8_v4_f16w`) activation quantization unless noted.

### 3.1 SynthStrip Benchmark — All 17 Modalities (`N = 622`)

Reproduces Table 1 of Fani et al. (*NeuroImage* 2026, `606` adult scans across 16 cohorts) plus `Infant T1w` (`N = 16`), with **HD-BET v2** (`hd-bet==2.0.1`, `nnunetv2==2.9.0`, `nnUNetTrainerDA5`, Zenodo `release_2.0.0` weights, default TTA enabled, `30.8M` params) and **`deepbet` v1.0.2** ([Fisch et al., 2024](https://doi.org/10.1016/j.compbiomed.2024.108845), `4.25M` params) evaluated head-to-head on the exact same 622 scans after exact `LIA → RAS` canonical reorientation and identical 1 mm `cKDTree` HD95 / AVD scoring. HD-BET v2 programmatic inference was verified bit-identical (`diff_voxels = 0`, `Dice = 1.000000`) to the official `hd-bet` CLI on `fsm_t1` IDs `0–2`. Baseline columns (`SynthStrip`, `ROBEX`, `BET`, and adult `MindGrab`) are taken from the published paper; paired statistical tests (`•`/`◦`/`·`, two-sided Wilcoxon `p < 0.05`) compare each listed model per scan against `MindGrab` (with the direct `HD-BET v2` vs `mindgrab-fast` cohort tally reported below):

| Cohort / Modality | `N` | **`mindgrab-fast`** *(INT8 V4)* | `HD-BET v2` *(TTA)* | `MindGrab` | `SynthStrip` | `deepbet`† *(T1w)* | `ROBEX` | `BET` | HD95 (mm) `MG-fast / HDBET / MG` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FSM T1w | 38 | `97.4 ± 0.4` • | `94.4 ± 0.9` • | `97.5 ± 0.3` | `97.8 ± 0.3` | `96.9 ± 0.4` • | `96.0 ± 0.7` | `66.8 ± 8.9` | **`3.18`** / `7.09` / `2.92` |
| IXI T1w | 50 | **`97.5 ± 0.4` ◦** | `95.6 ± 0.7` • | `97.5 ± 0.4` | `97.1 ± 0.5` | `97.2 ± 0.5` • | `96.1 ± 0.8` | `88.2 ± 6.9` | **`3.01`** / `6.19` / `3.12` |
| FSM qT1 | 32 | `96.5 ± 0.5` • | `94.9 ± 0.8` • | `97.4 ± 0.4` | `97.7 ± 0.2` | `70.1 ± 8.5` • | `81.7 ± 11.8` | `68.2 ± 4.0` | **`4.42`** / `6.68` / `3.01` |
| ASL T1w | 43 | `97.4 ± 0.5` ◦ | `95.2 ± 0.8` • | `97.3 ± 0.5` | `97.3 ± 0.5` | **`97.7 ± 0.3` ◦** | `96.8 ± 1.1` | `89.4 ± 5.7` | **`2.96`** / `6.24` / `2.98` |
| FSM T2w | 36 | `97.0 ± 0.4` · | `96.5 ± 0.9` • | `97.1 ± 0.5` | `97.8 ± 0.3` | `96.5 ± 0.5` • | `93.0 ± 1.8` | `92.0 ± 5.7` | **`3.57`** / `5.22` / `3.22` |
| IXI T2w | 50 | `96.8 ± 0.8` • | `96.6 ± 0.7` • | `97.0 ± 0.7` | `96.6 ± 0.5` | `96.2 ± 1.0` • | `91.4 ± 2.6` | `92.5 ± 3.5` | **`3.77`** / `4.41` / `3.32` |
| IXI PDw | 50 | `96.8 ± 0.7` · | **`97.1 ± 0.7` ◦** | `96.9 ± 0.6` | `96.7 ± 0.5` | `96.7 ± 0.8` • | `94.5 ± 1.3` | `94.7 ± 1.9` | `3.64` / **`3.53`** / `3.38` |
| IXI MRA | 50 | `96.1 ± 0.8` • | **`97.0 ± 0.8` ◦** | `96.7 ± 0.7` | `97.4 ± 0.5` | `82.9 ± 12.1` • | `73.9 ± 8.4` | `86.7 ± 9.5` | `4.02` / **`3.35`** / `3.55` |
| FSM PDw | 32 | `96.0 ± 0.4` • | **`97.7 ± 0.6` ◦** | `96.4 ± 0.5` | `97.6 ± 0.3` | `96.3 ± 0.5` · | `95.6 ± 1.0` | `87.4 ± 6.9` | `3.70` / **`2.93`** / `3.63` |
| QIN FLAIR | 17 | **`96.1 ± 0.5` ·** | `95.6 ± 1.0` · | `96.0 ± 0.5` | `96.0 ± 0.5` | `95.6 ± 0.5` • | `93.0 ± 4.1` | `95.4 ± 1.2` | **`4.49`** / `5.07` / `4.65` |
| CIM CT\* | 20 | **`96.6 ± 0.3` ◦** *(NIfTI: `95.7 ± 0.7` ·)* | `91.4 ± 4.7` • | `95.9 ± 1.2` | `95.3 ± 1.0` | `45.7 ± 4.8` • | `73.8 ± 2.4` | `41.5 ± 4.4` | **`3.46`** / `114.35` / `16.11` |
| QIN T1w | 54 | `95.3 ± 1.3` ◦ | **`97.0 ± 0.7` ◦** | `94.9 ± 1.5` | `95.8 ± 1.0` | `95.3 ± 2.5` ◦ | `92.9 ± 3.6` | `92.8 ± 3.1` | `6.10` / **`4.18`** / `6.80` |
| CIM PET | 20 | `94.7 ± 1.4` · | `95.2 ± 1.6` ◦ | `94.7 ± 1.4` | `95.0 ± 1.0` | **`95.7 ± 1.1` ◦** | `91.9 ± 3.5` | `89.2 ± 5.9` | **`5.15`** / `7.91` / `5.31` |
| IXI DWI | 32 | `93.6 ± 1.6` • | `93.9 ± 1.4` · | `93.7 ± 1.7` | `95.6 ± 0.9` | `94.0 ± 1.2` · | `87.2 ± 6.3` | `93.9 ± 1.3` | `7.11` / **`6.69`** / `6.99` |
| QIN T2w | 39 | `93.9 ± 1.9` ◦ | **`94.5 ± 1.6` ◦** | `93.5 ± 1.8` | `95.0 ± 1.1` | `89.9 ± 7.0` • | `87.1 ± 6.7` | `89.3 ± 4.4` | `8.10` / **`6.79`** / `9.10` |
| ASL EPI | 43 | `94.1 ± 0.8` ◦ | **`95.4 ± 0.9` ◦** | `92.4 ± 0.9` | `95.2 ± 1.0` | `93.5 ± 0.9` ◦ | `80.8 ± 6.4` | `94.6 ± 1.1` | `6.26` / **`4.80`** / `8.05` |
| **4 Adult T1w Cohorts** | **185** | **`96.9 ± 1.1`** | `95.6 ± 0.9` | `96.8 ± 1.1` | `97.0 ± 0.7` | `96.8 ± 0.9` | `95.5 ± 1.5` | `84.3 ± 10.2` | **`3.81`** / `5.92` / `3.96` |
| **10 Clinical MRI Cohorts** | **409** | **`96.4 ± 1.1`** | `96.0 ± 1.1` | `96.4 ± 1.2` | `96.8 ± 0.9` | `95.8 ± 2.1` | — | — | **`4.25`** / `5.17` / `4.31` |
| **15 MRI Cohorts (excl. CT/PET)** | **582** | **`96.04`** *(macro `95.93`)* | `95.93` *(macro `95.85`)* | `95.98` | — | `92.66` | — | — | **`4.63`** / `5.07` / `4.67` |
| **16-Adult Macro Mean ± SD** | **606** | **`96.0 ± 1.3`** *(NIfTI CT: `95.9 ± 1.3`)* | `95.5 ± 1.5` | `95.9 ± 1.6` | `96.5 ± 1.1` | `90.0 ± 13.4` | `89.1 ± 7.7` | `85.2 ± 14.4` | **`4.56`** / `12.21` / `5.38` |
| *Infant T1w (pediatric)* | *16* | `94.5 ± 1.6` · | **`96.4 ± 2.3` ◦** | `94.1 ± 2.2` | — | `80.4 ± 24.4` · | — | — | `5.09` / **`2.90`** / `5.33` |
| **All-17 Macro / Micro** | **622** | **`95.90` / `96.02`** | `95.55` / `95.76` | `95.73` / `95.89` | — | `89.45` / `91.24` | — | — | **`4.59`** / `11.67` / `5.38` |
| **Failures `<85%` / `<90%`** | **622** | **`0` / `3`** | `3` / `8` | `0` / `6` | — | `90` / `99` | — | — | **`0` `<85%` on all 622** |

> *Markers:* `◦` = listed model statistically superior to `MindGrab`; `•` = `MindGrab` statistically superior; `·` = no significant difference (`p ≥ 0.05`, paired two-sided Wilcoxon). Across the 17 collections, **`mindgrab-fast` vs HD-BET v2 is `7–8–2`** (`mindgrab-fast` leads `fsm_t1`, `ixi_t1`, `fsm_qt1`, `asl_t1`, `fsm_t2`, `ixi_t2`, and `cim_ct`; HD-BET v2 leads `ixi_pd`, `ixi_mra`, `fsm_pd`, `qin_t1`, `cim_pet`, `ixi_dwi`, `asl_epi`, and `infant_t1`; `qin_flair` [`p = 0.051`] and `qin_t2` [`p = 0.070`] are statistical ties). Against `MindGrab`, `mindgrab-fast` wins `6`, ties `4`, and trails `6` across the 16 adult cohorts.
> *HD-BET v2 summary:* HD-BET v2 performs strongly across MRI modalities — recording `0` `<85%` failures across all `602` non-CT scans and leading on `8` collections including `Infant T1w` (`96.4%`), `QIN T1w` (`97.0%`), `FSM PDw` (`97.7%`), and `IXI MRA` (`97.0%`). It is trained on clinical MRI rather than CT, PET, MRA, or infants; all `3` `<85%` failures and its elevated `CIM CT` HD95 (`114.35 mm`) occur on CT, where raw nnU-Net output leaves distant false-positive regions without largest-connected-component post-processing. Across all 622 scans, `mindgrab-fast` achieves higher aggregate Dice (`96.02%` vs `95.76%`), higher 582-scan MRI micro Dice (`96.04%` vs `95.93%`), lower macro HD95 (`4.59` vs `11.67 mm`; `4.63` vs `5.07 mm` across MRI), and fewer `<90%` failures (`3` vs `8`). Neither result establishes formal statistical equivalence or universal superiority across every individual cohort.
> *†`deepbet` note:* `deepbet` (`v1.0.2`, `4.25M` params, `8.12 MiB` FP16 browser safetensors, `156 ms/scan` on A100) targets healthy-adult T1w MRI (`threshold=0.5`, `n_dilate=0`). On the 4 adult T1w cohorts (`N = 185`), `mindgrab-fast` edges `deepbet` (`96.9%` vs `96.8%`, `0` vs `1` `<85%` failure) with **`201×` fewer parameters**, while remaining robust across non-T1 contrasts where `deepbet` degrades (`cim_ct` `45.7%`, `fsm_qt1` `70.1%`, `infant_t1` `80.4%`, `ixi_mra` `82.9%`, `qin_t2` `89.9%`).
> *\*CIM CT note:* On the conformed SynthStrip CT archive, `mindgrab-fast` scores `96.6 ± 0.3` vs `MindGrab` `94.5 ± 3.5` (`p = 8.5e-4`, `0` vs `3` `<90%` failures); on native-space NIfTI CIM CT files (where `MindGrab` matches the paper's `95.9 ± 0.7`), `mindgrab-fast` scores `95.7 ± 0.7` (`p > 0.05`, statistical tie).
> *INT8 Quantization & Native CLI Parity:* Across all 622 scans, `INT8 V4` (`95.90%` macro / `96.02%` micro) matches `FP16` (`95.89%` / `96.01%`) within `0.007 pp`, and isolated native Core CUDA CLI matches `FP16` at `99.9994%` Dice.

### 3.2 `±90°` Head-Rotation Stress Test (HCP T1w `N=50` & T2w `N=20`)

Mean Precision (vs intracranial mask) and Recall (vs brain tissue mask) averaged across all six single-step `±90°` rotations (`±x`, `±y`, `±z`, reproducing Fig. 9 of Fani et al., 2026). Despite training only with `±30°` rotations, `mindgrab-fast` retains near-perfect brain recall under `90°` reorientations where SynthStrip drops `19–24 pp`:

| Dataset (6 × `±90°` Mean) | Metric | **`mindgrab-fast`** *(INT8 V4)* | `MindGrab` *(Paper)* | `SynthStrip` *(Paper)* | `BET` *(Paper)* | `ROBEX` *(Paper)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **HCP T1w** | Precision | `90.2%` | `~92.2%` | `~94.6%` | `~97.0%` | `~92.6%` |
| **HCP T1w** | **Recall** | **`98.8%`** | `~97.6%` | `~74.9%` | `~99.7%` | `~85.8%` |
| **HCP T2w** | **Precision** | **`94.4%`** | `~93.1%` | `~92.9%` | `~93.0%` | `~76.3%` |
| **HCP T2w** | **Recall** | **`97.6%`** | `~97.3%` | `~79.4%` | `~99.0%` | `~86.8%` |

### 3.3 Hard Clinical & Out-of-Distribution Cohorts (`N = 328`, 12 External Strata)

Native-geometry post-lock evaluation across 12 independent clinical and low-field cohorts (`macro Dice = 95.75%` vs `MindGrab 96.03%`, `0.9805` direct agreement, `2×` fewer `<85%` failures):

| Cohort / Modality | `N` | **`mindgrab-fast`** | `MindGrab` | `Δ` | Agreement | Fails `<85%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CERMEP FLAIR & PET | 74 | `99.24%` / `98.55%` | `99.36%` / `98.63%` | `-0.12` / `-0.09 pp` | `98.3%` / `97.7%` | `0 / 0` |
| Multiple Sclerosis (FLAIR, T2w, PDw, T1ce) | 108 | `98.16% – 98.91%` | `98.34% – 98.95%` | `-0.18` to `+0.05 pp` | `98.2% – 98.5%` | `0 / 0` |
| ARC Chronic Stroke (T2w) | 40 | `97.97%` | `98.68%` | `-0.70 pp` | `98.0%` | `0 / 0` |
| Raw-HU Head CT (`cim_ct` native NIfTI) | 20 | `95.68%` | `95.94%` | `-0.26 pp` | `97.3%` | `0 / 0` |
| Ultra-Low-Field **64 mT** Portable MRI (`2.34 mm` iso) | 23 | `93.83%` | `94.87%` | `-1.04 pp` | `97.6%` | `0 / 0` |
| Ultra-Low-Field **64 mT** Portable MRI (`5 mm` axial) | 23 | `92.64%` | `93.76%` | `-1.12 pp` | `97.3%` | `0 / 0` |
| Mindboggle-101 T1w & HCP T2w *(parenchyma mask ref)* | 40 | `86.76%` / `90.00%` | `86.21%` / `90.18%` | `+0.55` / `-0.18 pp` | `98.2%` / `98.6%` | **`2`** / `4` |

---

## 4. Measured Hardware Performance (`256³` Full Volume, No Crop)

All timings run on full `256³` volumes without cropping:

| Platform / Backend | `mindgrab` | **`mindgrab-fast`** | Speedup | Peak GPU / Mem |
| :--- | ---: | ---: | :---: | :--- |
| **Apple M1 Chrome 159 WebGPU V4** *(ABBA pure GPU / wall)* | `3,691 ms` / `3,759 ms` | **`557 ms` / `604 ms`** | **`6.63×` GPU** | **`390 MiB`** (`-45%` vs `707 MiB`) |
| **Apple M1 Chrome 159 WebGL2** *(E2E)* | `17.96 s` | **`3.41 s`** | **`5.27×`** | — |
| **Windows 11 Intel UHD 620 Chrome 159 WebGPU** *(7-yr-old iGPU)* | `29.7 s` | **`6.1 s`** *(WebGL2 `12.2 s`)* | **`4.87×`** | Local browser tab, zero upload |
| **Apple M2 Max Native CLI (Metal turbo / exact E2E)** | `901 ms` / `1,838 ms` | **`389 ms` / `913 ms`** | **`2.32×` / `2.01×`** | *(`>100×` faster than SynthStrip `44–171 s`)* |
| **Apple M1 Native CLI (Metal turbo / exact E2E)** | `4,036 ms` / `8,206 ms` | **`882 ms` / `2,711 ms`** | **`4.58×` / `3.03×`** | — |
| **AMD Radeon 8060S (`gfx1151`, HIP GPU / E2E)** | `674 ms` / `941 ms` | **`177 ms` / `398 ms`** | **`3.81×` GPU** | **`1.11 GiB`** (`-49%` vs `2.18 GiB`) |
| **NVIDIA A100-40GB (`sm_80`, CUDA Driver API WMMA)** | `4.74 ms/L` | **`2.29 ms/L`** | **`2.07×/L`** (`~4.1×` GPU) | Embedded fatbin, no CUDA Toolkit |
| **NVIDIA A40 48GB (`sm_86`, CUDA Driver API WMMA)** | `5.14 ms/L` (`677 ms` E2E) | **`2.53 ms/L` (`519 ms` E2E)** | **`2.03×/L`** | Embedded fatbin, no CUDA Toolkit |
| **NVIDIA RTX 2080 Ti (`sm_75`, CUDA FP16 GPU / CLI E2E)** | `728 ms` GPU / `1,048 ms` E2E | **`130 ms` GPU / `795 ms` E2E** | **`5.60×` GPU** | **`1.06 GiB`** (`6–8×` less than SynthStrip `6.4–8.8 GB`) |
| **Apple M2 Max CPU-Only (turbo / exact E2E)** | `7.17 s` / `9.57 s` | **`1.81 s` / `4.41 s`** | **`3.97×` / `2.17×`** | Zero GPU required |
| **Intel i5-8265U Linux Laptop CPU (2018 ultrabook)** | `29.3 s` / `36.4 s` | **`9.50 s` / `9.35 s`** | **`3.08×` / `3.89×`** | Zero GPU required |

*(Native CLI parity vs FP32 CPU reference on `t1_crop.nii.gz`: `34–38 / 16.77M` voxels on CUDA/HIP, `41` voxels on Metal exact, `0.99986` Dice / `99.972%` foreground agreement on 8-bit turbo.)*

### 4.1 Matched Head-to-Head vs HD-BET v2 (`fsm_t1` `N = 5`, RTX 2080 Ti)

Same-node paired benchmark (`torch==2.16.0+cu132`, `hd-bet==2.0.1`, `nnunetv2==2.9.0`, `NVIDIA GeForce RTX 2080 Ti`, `fsm_t1` IDs `0–4`, identical `21,178`-param `8ch DEEP13` graph timed on `v1.0` `97fa088f...`; `mg_compiled` uses `torch.compile` FP16 single full-volume pass, while HD-BET v2 runs `20` sliding-window tiles with `8×` mirroring TTA = `160` forwards in default mode or `20` forwards with `--disable_tta`):

| Implementation | Forward Calls | Network Inference | Brain Extraction Wall | Speedup (`mg_compiled`) | Peak GPU VRAM (`fsm_t1`) |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **`mindgrab-fast`** (`torch.compile` FP16) | **`1`** | **`133.6 ± 0.8 ms`** | **`578.7 ± 8.9 ms`** | **`1.0×`** | **`1.06 GiB`** alloc |
| `mindgrab-fast` (eager FP16) | `1` | `1,235.6 ± 2.9 ms` | `1,675.0 ± 7.8 ms` | `0.11×` fwd / `0.35×` wall | — |
| **HD-BET v2** (`--disable_tta`) | `20` | `1,579.2 ± 7.5 ms` | `5,079.8 ± 228.3 ms` | **`11.8×` fwd / `8.8×` wall** | `2.06 GiB` alloc / `2.64 GiB` res |
| **HD-BET v2** *(default TTA=True)* | `160` | `12,530.7 ± 24.9 ms` | `16,090.2 ± 225.7 ms` | **`93.8×` fwd / `27.8×` wall** | `1.97 GiB` alloc / `2.54 GiB` res |

*(On `NVIDIA A100-SXM4-80GB` `.nii.gz` profiling, `N = 5` `fsm_t1`, HD-BET v2 ran in `7.86 s` predict / `8.95 s` E2E with TTA and `1.29 s` predict / `2.36 s` E2E without TTA; on an `Intel Xeon Gold 6130` CPU, `N = 1` `fsm_t1`, HD-BET v2 required `605.8 s` (`10.1 min`) with TTA and `73.4 s` without TTA — vs `1.81 s` on M2 Max CPU and `9.50 s` on a 2018 i5-8265U laptop CPU for `mindgrab-fast`.)*

---

## 5. Training Data & Privacy

`mindgrab-fast` was trained strictly on-the-fly (`106,496` streamed base volumes in `v1.0` followed by `2,048` 4-source `v1.1` fine-tuning volumes, zero pre-generated volumes saved on disk) using four zero-leakage sources:
- **34–35% Real full-head MRI:** `MRN[64:6102]` (with `MRN[0:64]` strictly held out) and `HCP` (`769` scans) preserving necks, jaws, eyeballs, and extracranial tissue.
- **35–38% Live synthetic streaming (`wirehead`):** Online GPU domain-randomized brain synthesis covering broad contrast, bias, and resolution shifts, augmented in `v1.1` with paired clean→corrupted thick-slice (`2.5–7.0 mm`), superior RF receive-coil roll-off, noisy/painted air-floor, and disagreement-gated 26-class deep-parenchyma supervision.
- **18–20% Real clinical head CT:** `233` training volumes (`SynthRAD` + `PHE-SICH`), with `49` held out for validation; teacher always runs on Cormack-enhanced CT while the student trains on raw-HU (`55%`) and Cormack (`45%`).
- **10% Real 7T MRI:** `128` training volumes (OpenNeuro), with `18` held out for validation.

A runtime firewall excluded `MRN[0:64]`, all 17 SynthStrip collections, and all 12 external test cohorts throughout training and selection. At inference time, **all computation runs 100% locally** on the user's device (including in-browser on `brainchop.org`) — no scans or PHI ever leave the machine.

---

## 6. Honest Limitations & Choosing Between `mindgrab-fast` and `mindgrab`

- **Where larger models edge ahead on specific cohorts:**
  - Across the 17 SynthStrip collections, `mindgrab-fast` (`21K` params) achieves **`7–8–2`** in per-cohort comparisons against **HD-BET v2** (`30.8M` params) while reaching slightly higher aggregate Dice (`96.02%` vs `95.76%` overall; `96.04%` vs `95.93%` on the `582` MRI scans) and far lower latency/VRAM (`28×`–`94×` faster than default HD-BET v2 on RTX 2080 Ti, `8.8×` faster wall without TTA). On individual collections where HD-BET v2 or `MindGrab` lead (full details in Section 3.1), those differences are typically `0.3–1.8 pp` Dice.
  - On quantitative T1 (`fsm_qt1`: `96.5%` vs `97.4%`), angiography (`ixi_mra`: `96.1%` vs `96.7%`), and ultra-low-field `64 mT` portable MRI (`93.8% / 92.6%` vs `94.9% / 93.8%`), published `mindgrab` holds a `0.6–1.1 pp` Dice edge.
  - Across the 16 adult SynthStrip cohorts, `SynthStrip` averages `0.5 pp` higher macro Dice (`96.5%` vs `96.0%`), at the cost of `~137×` more parameters, `~6–50×` higher memory, `100–400×` slower Apple Silicon runtime, no browser support, and `19–24 pp` lower recall under `±90°` head rotations.
- **No `--crop` flag:** `--crop` is intentionally disabled on `mindgrab-fast` (`capabilities.crop = false`) because full-volume `256³` execution is already sub-second and cropping truncates the `255 mm` full-head receptive field.
- **Single conformed pass without registration:** Extreme sub-voxel padding shifts, severe surgical hardware artifacts, or heavily clipped fields of view should be visually inspected.
- **Cross-backend boundary consistency:** Default 8-bit turbo and FP16 GPU paths agree on `>99.9%` of voxels across platforms; for strict longitudinal or multi-site reproducibility, pin a single backend or run `-cpu 0 --no-turbo` for bit-exact FP32 CPU execution.
- **Not a medical device:** Intended for research and educational workflows only.

---

## 7. Quick Usage & Weight Provenance

```bash
# Python CLI (zero PyTorch/CUDA dependencies)
pip install brainchop
brainchop scan.nii.gz -m mindgrab-fast --mask brain_mask.nii.gz -o stripped.nii.gz

# Or run immediately with uv (no virtualenv required)
uvx brainchop scan.nii.gz -m mindgrab-fast -o stripped.nii.gz

# Homebrew (macOS arm64 & Linux x86_64)
brew install neuroneural/tap/brainchop
brainchop-mindgrab-fast scan.nii.gz -o stripped.nii.gz
```

Every output NIfTI-1 file stamps weight & backend provenance into its 80-byte `descrip` header (e.g., `brainchop 1.2.3 mindgrab-fast/9860ddd2 webgpu`):

| Artifact | Size | SHA-256 |
| :--- | ---: | :--- |
| Shipped `src/models/mindgrab_fast/model.bin` (FP32) | `87,624 B` (`85.6 KiB`) | `9860ddd2a614d0a29432ba4a5ac53ed512e075cb67134be966838fb6626baf29` |
| Shipped `src/models/mindgrab_fast/model.safetensors` (FP16) | `45,776 B` (`44.7 KiB`) | `d0160b6ce6b58458353195b00f8c5e4e586d9e812373311a7c80596b34a7da8b` |
| Locked training checkpoint (`.pth`) | `95,562 B` | `4577c35a41f01f4dbc4b5f0acbbb907236416d7d12d891892f06a8e3f57e4893` |

---

## 8. Citation

If you use `mindgrab-fast` (`MindGrab-8`) or BrainChop Core in published work, please cite:

- Armina Fani, Mike Doan, Isabelle Le, Alex Fedorov, Malte Hoffmann, Chris Rorden, and Sergey Plis. *MindGrab: A spectrally-motivated architecture for accessible deep learning in neuroimaging.* **NeuroImage**, 338:122074, 2026. [DOI: 10.1016/j.neuroimage.2026.122074](https://doi.org/10.1016/j.neuroimage.2026.122074)
- Sergey M. Plis, Mohamed Masoud, Farfalla Hu, Taylor Hanayik, Satrajit S. Ghosh, Chris Drake, Roger Newman-Norlund, and Christopher Rorden. *Brainchop: Providing an edge ecosystem for deployment of neuroimaging artificial intelligence models.* **Aperture Neuro**, 4, 2024. [DOI: 10.52294/001c.123059](https://doi.org/10.52294/001c.123059)
