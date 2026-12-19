# TAC-4DGS vs. RD4DGS: code differences

TAC-4DGS is a fork of the official RD4DGS release,
[HyeongminLEE/RD4DGS](https://github.com/HyeongminLEE/RD4DGS), commit `eb7ef6f`
("Initial release of RD4DGS", 4 Dec 2025). That is still the only commit upstream.
This repository starts from a fresh history, so fetch upstream once to compare against it:

```shell
git remote add upstream https://github.com/HyeongminLEE/RD4DGS.git
git fetch upstream
git diff -M20% eb7ef6f HEAD                 # everything
git diff -M20% eb7ef6f HEAD -- '*.py'       # source code only
git diff -M20% -w eb7ef6f HEAD -- '*.py'    # ignoring whitespace (part of the diff is reformatting)
```

All code now lives in `src/` (upstream keeps it at the repository root); the repository root
holds only the README, the license, `docs/` and the README images. `-M20%` makes git pair each
moved file with its upstream original: `train.py`, `scene_wavelet/c_gaussian_model.py` and
`gaussian_renderer_wavelet/__init__.py` changed too much for git's default 50% similarity
threshold, and would otherwise show as deleted and re-added. **File paths below are relative
to `src/`.**

The data loading, the LPIPS code, the CUDA rasteriser, simple-knn, the entropy coder
(`submodules/imcl-compression`) and the pretraining stage are unchanged.

## What the method changes

RD4DGS stores each dynamic Gaussian's position trajectory as Haar wavelet coefficients and
quantises scale, rotation and colour with entropy-constrained vector quantisation (ECVQ). Two
parts of its bitstream stay uncoded or poorly coded: the wavelet **approximation**
coefficients of the position trajectories (stored as raw float arrays) and the per-keyframe
**absolute rotations**. TAC-4DGS changes how both are represented before quantisation:

| Paper (Sec. 3) | What the code does | Where |
|---|---|---|
| Wavelet-approximation ECVQ | A new ECVQ quantiser `wv` (codebook size `vq_wv_cbsize` = 1024, rate weight `vq_wv_lmbda` = 1024) codes the approximation coefficients, which are entropy-coded into `index_bitstream.bin`. The detail band is dropped, as in RD4DGS. | `c_gaussian_model.py` (`apply_and_save_vq`, `load_vq`), `train.py` (k-means init of `wv`), `vq/ecvq.py`, `utils/encode_utils.py` |
| Reference-frame position delta (Eq. 2) | Each trajectory has its first keyframe position subtracted before the Haar transform. The reference is stored once per Gaussian (`position_motion_ref.npz`, float16) and added back on decode. | `c_gaussian_model.py`, renderer forward pass, `train.py` |
| Delta rotation coding (Eq. 1) | Dynamic rotations are coded as a reference quaternion (`rotation_ref.npz`) plus K-1 inter-keyframe deltas `q_{k-1}^{-1} q_k`, which cluster near the identity. | `c_gaussian_model.py` (quaternion helpers, `apply_and_save_vq`, `load_vq`), renderer |
| Median-calibrated µ-law companding (Eqs. 5-6) | Before ECVQ, rotation deltas (`quat_compand`) and wavelet coefficients (`compand_vector`) are companded with a µ equal to the median magnitude at codebook initialisation. µ is fixed for the RD stage, saved to `compand_mu.json` (for resuming) and to `bitstream/compand_mu.bin` (for decoding). | `c_gaussian_model.py`, `train.py`, renderer |
| Straight-through estimator (Eq. 8) | Quantised positions are used in the forward pass with `sg(µ_quant - µ) + µ`. | `gaussian_renderer_wavelet/__init__.py` |

### Not described in the paper, but part of the code that produced the reported numbers

1. **Adaptive rotation keyframe smoothing at export.** Before delta coding, `apply_and_save_vq`
   measures each dynamic Gaussian's rotation variation and re-samples its K rotation keyframes
   to a budget of 1, K/4, K/2 or K keyframes (thresholds 0.5°, 2° and 5°), then SLERPs back to K
   keyframes. All K-1 deltas are still coded, so this is a lossy smoothing that makes the deltas
   cheaper for the entropy coder, not a change of format. The per-Gaussian budgets are written to
   `bitstream/rotation_budgets.npz` (uncompressed, about 0.6% of each bitstream), but the decoder
   never reads that file (the read is commented out in `load_vq`). It is counted in every
   reported size.
2. **Lossless compression of side arrays.** These arrays are written with `np.savez_compressed`
   instead of upstream's `np.savez`: `opacity_var`, `sort_idx`, `position_static`,
   `position_disp`, `position_motion_ref`, and `motion_wavelet_approx` (only written when the
   wavelet ECVQ is off). `codebook`, `logits`, `rotation_ref` and `rotation_budgets` are still
   plain `np.savez`. The RD4DGS baseline in the paper was run with upstream code, i.e. without this.
   The paper reports it as its own line, "Lossless Metadata Compression, -12.1%" (Table 3).

## Files changed

Line counts are from `git diff --numstat eb7ef6f`. The second column ignores whitespace;
most of the gap between them is reformatting.

| File | +/- lines | +/- ignoring whitespace | Content |
|---|---:|---:|---|
| `scene_wavelet/c_gaussian_model.py` | +3158 / -875 | +2967 / -684 | Quaternion and companding helpers (NumPy + Torch), rotation variation / keyframe subsampling / SLERP, parsing of `use_delta_rot`, `use_pos_delta` and `use_companding`, the `wv` quantiser, encode (`apply_and_save_vq`) and decode (`load_vq`) for all of the above. Also contains an unused `decode()` method that predates the position delta and is not called anywhere, opt-in debug dumps (`DUMP_VQ_DEBUG_ARRAYS=1`), and `extract_dynamic_points_from_static` edits. |
| `gaussian_renderer_wavelet/__init__.py` | +643 / -102 | +629 / -88 | Delta-rotation composition, companding/expanding of the quantiser inputs in the differentiable forward pass, position STE, opt-in gradient logging (`--log_grad_stats`). |
| `train.py` | +573 / -156 | +540 / -123 | Fits µ at k-means initialisation and saves/restores `compand_mu.json`; initialises the `wv` codebook on reference-subtracted coefficients; `--log_grad_stats`. The config argument is `--configpath` (upstream: `--config`; the old spelling still works because argparse accepts unique prefixes). |
| `utils/encode_utils.py` | +152 / -78 | +129 / -55 | Entropy coding of the `wv` indexes in `index_bitstream.bin`. |
| `vq/ecvq.py` | +75 / -45 | +68 / -38 | `wv` codebook size and rate weight in `get_vq_cfg`; the three method flags. |
| `arguments/__init__.py` | +21 / -7 | +16 / -2 | New options `vq_wv_lmbda`, `vq_wv_cbsize`. |
| `configs/N3V/n3v_rdo_wv_lev{1..6}.json` | +4 / -1 each | | Add `vq_wv_lmbda = 1024`, `vq_wv_cbsize = 1024`. All other values are upstream's. |

## Files added

| Path | What |
|---|---|
| `scripts/run_tac4dgs.sh`, `scripts/pretrain.sh`, `scripts/eval_released_model.sh` | Drivers for one scene and level. |
| `tools/bitstream_size.py` | Size of a bitstream folder as reported in the paper (bytes / 1024²). |
| `tools/verify_paper_numbers.py` | Recomputes the N3V comparison from the released models. |
| `docs/DIFF_VS_RD4DGS.md` (repository root) | This file. |
| `assets/readme/` (repository root) | Images of the README, rendered from the project page. |

## Bitstream contents (`<model>/bitstream/`)

| File | Upstream RD4DGS | TAC-4DGS |
|---|---|---|
| `index_bitstream.bin`, `header.bin` | entropy-coded indexes | same, plus the `wv` indexes |
| `codebook.npz`, `logits.npz` | `np.savez` | `np.savez`, plus the `wv` codebook |
| `motion_wavelet_approx.npz` | raw float approximation coefficients | not written while wavelet ECVQ is on |
| `position_static.npz`, `position_disp.npz`, `opacity_var.npz`, `sort_idx.npz` | `np.savez` | `np.savez_compressed` |
| `position_motion_ref.npz` | - | per-Gaussian reference position (float16) |
| `rotation_ref.npz`, `n_delta_frames.bin`, `use_delta_rot.bin` | - | delta-rotation reference and keyframe count |
| `compand_mu.bin` | - | µ for rotations and wavelet coefficients (2 × float64) |
| `is_even.bin` | keyframe-count parity | same |
| `use_wavelet_vq.bin` | - | format flag (wavelet ECVQ on/off) |
| `rotation_budgets.npz` | - | adaptive-keyframe budgets; written, never read |
