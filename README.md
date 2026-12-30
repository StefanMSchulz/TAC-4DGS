<p align="center">
  <a href="https://stefanmschulz.github.io/TAC-4DGS_webpage">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero_dark.png">
      <img src="assets/readme/hero_light.png" width="900"
           alt="TAC-4DGS: Trajectory-Aware Compression for Rate-Distortion Optimized 4D Gaussian Splatting. WACV 2027.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://stefanmschulz.github.io"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/author_schulz_dark.png"><img src="assets/readme/author_schulz_light.png" height="35" alt="Stefan Schulz"></picture></a>
  <a href="https://cg.cs.uni-bonn.de/people/fernando-edelstein"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/author_edelstein_dark.png"><img src="assets/readme/author_edelstein_light.png" height="35" alt="Fernando Edelstein"></picture></a>
  <a href="https://cg.cs.uni-bonn.de/people/hannah-droege"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/author_droege_dark.png"><img src="assets/readme/author_droege_light.png" height="35" alt="Hannah Dröge"></picture></a>
  <a href="https://cg.cs.uni-bonn.de/people/reinhard-klein"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/author_klein_dark.png"><img src="assets/readme/author_klein_light.png" height="35" alt="Reinhard Klein"></picture></a>
  <a href="https://cg.cs.uni-bonn.de/people/markus-plack"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/author_plack_dark.png"><img src="assets/readme/author_plack_light.png" height="35" alt="Markus Plack"></picture></a>
  <br>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/affiliation_dark.png"><img src="assets/readme/affiliation_light.png" height="26" alt="University of Bonn, Germany"></picture>
</p>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/WACV2027/papers/Schulz_TAC-4DGS_Trajectory-Aware_Compression_for_Rate-Distortion_Optimized_4D_Gaussian_Splatting_WACV_2027_paper.pdf"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_paper_dark.png"><img src="assets/readme/btn_paper_light.png" height="47" alt="Paper"></picture></a>
  <a href="https://stefanmschulz.github.io/TAC-4DGS_webpage"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_project_dark.png"><img src="assets/readme/btn_project_light.png" height="47" alt="Project page"></picture></a>
  <a href="https://huggingface.co/StefanMS/TAC-4DGS"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_models_dark.png"><img src="assets/readme/btn_models_light.png" height="47" alt="Models on Hugging Face"></picture></a>
  <a href="https://arxiv.org/abs/2612.44502"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_arxiv_dark.png"><img src="assets/readme/btn_arxiv_light.png" height="47" alt="arXiv"></picture></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/stats_dark.png">
    <img src="assets/readme/stats_light.png" width="836"
         alt="Key results: 41.9% smaller bitstreams on N3V at -0.31 dB PSNR; 93.6-99.1% smaller than the uncompressed 4DGS representation; 0 ms render-time overhead, same renderer as 4DGS.">
  </picture>
</p>

<p align="center">
  <img src="assets/readme/teaser_coffee_martini.webp" width="560"
       alt="Coffee Martini test view: ground truth on top, RD4DGS on the left and TAC-4DGS on the right, at Level 6 and Level 1.">
  <br>
  <sub>Held-out test view of <i>Coffee Martini</i> (N3V). Ground truth on top, RD4DGS left, TAC-4DGS right,
  at Level&nbsp;6 (weakest compression) and Level&nbsp;1 (strongest).
  More scenes are on the <a href="https://stefanmschulz.github.io/TAC-4DGS_webpage">project page</a>.</sub>
</p>

## How it works

TAC-4DGS extends [RD4DGS](https://github.com/HyeongminLEE/RD4DGS) (Lee & Baek, NeurIPS 2025).
In RD4DGS, position wavelet approximation coefficients and rotation keyframes make up
*over 30% of the bitstream* but skip rate-distortion optimized coding entirely.
TAC-4DGS brings them under entropy-constrained vector quantization (ECVQ).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/pipeline_dark.png">
    <img src="assets/readme/pipeline_light.png" width="900"
       alt="TAC-4DGS pipeline: positions pass through reference-frame delta coding, a Haar wavelet, logarithmic magnitude companding and wavelet ECVQ; quaternions pass through delta-rotation coding and rotation ECVQ; static attributes use static ECVQ; all streams are entropy coded into the compressed bitstream.">
  </picture>
  <br>
  <sub>Coloured boxes are our contributions; grey boxes are the existing RD4DGS pipeline.</sub>
</p>

#### <img src="assets/readme/swatch_red.svg" width="14" height="14" alt=""> Logarithmic magnitude companding

Wavelet approximation coefficients range from near-static to fast-moving Gaussians, over orders
of magnitude. Quantized naively, this leads to gradient imbalances of up to 47&nbsp;000× during
training. A median-calibrated μ-law compander evens out the scale so the codebook trains stably
end to end.

#### <img src="assets/readme/swatch_blue.svg" width="14" height="14" alt=""> Inter-frame δ-rotation coding

Instead of independent absolute quaternions, each keyframe stores its rotation relative to the
previous one, q<sub>k−1</sub><sup>−1</sup>·q<sub>k</sub>. These deltas cluster around the
identity, so codebook entries go to actual motion rather than global orientation.

#### <img src="assets/readme/swatch_green.svg" width="14" height="14" alt=""> Reference-frame delta coding

Subtracting each Gaussian's reference position before the Haar wavelet removes the global scene
layout from the trajectory and shrinks the dynamic range the quantizer has to cover.

> [!NOTE]
> TAC-4DGS works purely at the coding level: the 4DGS scene representation, training procedure
> and renderer stay unchanged, so decoded scenes render exactly as fast as before.
> The complete difference from RD4DGS is documented in
> [`docs/DIFF_VS_RD4DGS.md`](docs/DIFF_VS_RD4DGS.md).

## Results on Neural 3D Video

| Method | Coffee Martini | Cook Spinach | Cut Roasted Beef | Flame Salmon | Flame Steak | Sear Steak | **Avg. PSNR** ↑ | **Size (MB)** ↓ | FPS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RD4DGS&nbsp;Level&nbsp;1 | 26.11 | 28.37 | 27.92 | 25.12 | 28.40 | 28.73 | 27.44 | 1.59 | 165.2 |
| RD4DGS&nbsp;Level&nbsp;6 | 27.97 | 30.87 | 30.55 | 27.23 | 31.42 | 32.28 | 30.05 | 13.86 | 104.1 |
| **Ours&nbsp;Level&nbsp;1** | 25.84 | 28.05 | 27.75 | 25.28 | 27.81 | 28.88 | 27.27 | **0.99**<br><sub>−37.8%</sub> | 165.2 |
| **Ours&nbsp;Level&nbsp;6** | 27.74 | 30.33 | 30.09 | 27.03 | 30.59 | 31.87 | 29.61 | **7.40**<br><sub>−46.6%</sub> | 104.1 |

<sub>PSNR in dB. FPS measured on an NVIDIA RTX 3090. RD4DGS and TAC-4DGS were both retrained from
the same stage-1 checkpoints; size changes are relative to RD4DGS at the same level. The full
table with NeRF- and 4DGS-based methods is in the paper and on the project page.</sub>

## Repository layout

```
TAC-4DGS/
├── README.md, LICENSE.txt
├── docs/DIFF_VS_RD4DGS.md      every change relative to RD4DGS
├── assets/readme/              images of this README
└── src/                        all code
    ├── train.py, validation.py
    ├── arguments/  configs/  dataset_utils/  gaussian_renderer_wavelet/
    ├── lpipsPyTorch/  scene_wavelet/  utils/  vq/
    ├── scripts/                training / evaluation drivers
    ├── tools/                  bitstream size, paper-number check
    ├── submodules/             rasteriser, simple-knn, entropy coder
    └── requirements.txt
```

## Setup

Tested with Python 3.10, PyTorch 2.1.2 + CUDA 11.8, on an RTX 4090.
The upstream instructions (Python 3.9) also work.

```shell
git clone https://github.com/StefanMSchulz/TAC-4DGS.git
cd TAC-4DGS/src          # all commands below are run from src/
conda create -n tac4dgs python=3.10 -y
conda activate tac4dgs
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install submodules/diff_gaussian_rasterization_df
pip install submodules/simple-knn
pip install submodules/imcl-compression
```

## Data

This release covers **Neural 3D Video (N3V)** (six scenes).
Download and preprocess it as described in [Ex4DGS](https://github.com/juno181/Ex4DGS);
`scripts/pre_n3d_colmap.py` and `scripts/preprocess_all_n3v.sh` are the upstream helpers.

> [!NOTE]
> The Technicolor models and configs from the paper (Table 2) are not part of this release yet
> and will be added later.

## Pretrained models

The N3V models from the paper are on Hugging Face: **https://huggingface.co/StefanMS/TAC-4DGS**

| Folder | Content |
|---|---|
| `models/n3v/<scene>/lev{1,2,4,6}/` | TAC-4DGS, all 6 N3V scenes (Table 1) |
| `baselines/rd4dgs_retrained/n3v/<scene>/lev{1,2,4,6}/` | Our retrained RD4DGS models that the paper compares against |
| `pretrained/n3v/<scene>/chkpnt30000.pth` | Stage-1 checkpoints (30k iterations). Both TAC-4DGS and RD4DGS were fine-tuned from these |

Each model folder holds the `bitstream/` (this *is* the compressed model; its total size is
the reported size), `cfg_args`, `compand_mu.json` and the evaluation results
(`mean_metrics.json`, per view in `all_metrics.json`).

Download and evaluate a model (from `src/`):

```shell
pip install -U huggingface_hub
hf download StefanMS/TAC-4DGS --include "models/n3v/coffee_martini/lev1/*" --local-dir hf
bash scripts/eval_released_model.sh hf/models/n3v/coffee_martini/lev1 <N3V_ROOT>/coffee_martini
```

`validation.py` decodes the model from `bitstream/` alone; no checkpoint is needed.
It overwrites `mean_metrics.json` in the model folder, so compare against the downloaded copy.

Recompute the paper's comparisons (sizes, savings, ΔPSNR/SSIM/LPIPS) from the downloaded files:

```shell
hf download StefanMS/TAC-4DGS --exclude "pretrained/*" --local-dir hf
python tools/verify_paper_numbers.py hf
```

## Training

Training has two stages. Stage 1 is RD4DGS's pretraining (30k iterations). Stage 2 adds
TAC-4DGS's rate-distortion fine-tuning (10k iterations). Levels 1 to 6 go from the lowest
rate to the highest; the paper uses 1, 2, 4 and 6. Run everything from `src/`.

```shell
# stage 1 (or download pretrained/ from Hugging Face to reproduce the paper exactly)
DATA_ROOT=/data/n3v bash scripts/pretrain.sh n3v coffee_martini

# stage 2 + evaluation + size
DATA_ROOT=/data/n3v bash scripts/run_tac4dgs.sh n3v coffee_martini 4
```

The equivalent direct call is:

```shell
python train.py --configpath configs/N3V/n3v_rdo_wv_lev4.json \
    --model_path output/n3v/coffee_martini/lev4 \
    --source_path /data/n3v/coffee_martini \
    --start_checkpoint pretrained/n3v/coffee_martini/chkpnt30000.pth
python validation.py --model_path output/n3v/coffee_martini/lev4 \
    --source_path /data/n3v/coffee_martini \
    --iteration 40000 --skip_train --static_or_dynamic both
```

> [!TIP]
> - Values in the config JSON override command-line flags (e.g. `-r`), as in RD4DGS.
>   The configs set `resolution: 2`.
> - Reported size = all files in `<model>/bitstream/`, in MB = bytes / 1024²
>   (`python tools/bitstream_size.py <model>/bitstream`).
> - GPU training is not bit-exact, so retrained models differ slightly from the released ones.

## Citation

```bibtex
@InProceedings{Schulz_2027_WACV,
    author    = {Schulz, Stefan and Edelstein, Fernando and Dr\"oge, Hannah and Klein, Reinhard and Plack, Markus},
    title     = {TAC-4DGS: Trajectory-Aware Compression for Rate-Distortion Optimized 4D Gaussian Splatting},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {5735-5744}
}
```

Please also cite RD4DGS, which this code builds on:

```bibtex
@inproceedings{lee2025rd4dgs,
  title     = {Temporal Smoothness-Aware Rate-Distortion Optimized 4D Gaussian Splatting},
  author    = {Lee, Hyeongmin and Baek, Kyungjune},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

## Acknowledgements

This work has been funded by the Ministry of Culture and Science North Rhine-Westphalia under
grant number PB22-063A (InVirtuo 4.0: Experimental Research in Virtual Environments), and by the
state of North Rhine-Westphalia as part of the Excellency Start-up Center.NRW (U-BO-GROW) under
grant number 03ESCNW18B.

This code is a fork of [RD4DGS](https://github.com/HyeongminLEE/RD4DGS), which builds on
[Ex4DGS](https://github.com/juno181/Ex4DGS) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).
It is released under the upstream license, [CC BY-NC 4.0](LICENSE.txt).

<p align="center"><sub>© 2026 <a href="https://stefanmschulz.github.io">Stefan Schulz</a> · <a href="https://stefanmschulz.github.io/TAC-4DGS_webpage">TAC-4DGS project page</a></sub></p>
