# GPM

**Efficient Test-Time Adaptation of Vision-Language Models via Geometric Prototype Matching**

## Edge Deployment

[![Eight examples of GPM correcting CLIP predictions on Flowers102. Open the full video.](assets/jetson_preview.gif)](assets/Flowers102_Jetson_GPM_Stream_1080p60.mp4?raw=true)

This video demonstrates real-time online inference with GPM on an NVIDIA Jetson Orin NX. GPM corrects CLIP’s misclassifications of visually similar flowers in the image stream, adding only **1.93 ms** of processing time per image on average.

## Main Results

![Table 2. Mean accuracy across ten datasets with CLIP ViT-B/16 is 70.34% for GPM, 69.15% for PTA and 65.70% for CLIP.](assets/table2_vit_b16.png)

## Visualization

![Figure 11. Class scores, margins and Grad-CAM maps for Stanford Cars, Oxford Pets, FGVC Aircraft and Flowers102.](assets/figure11_attribution.png)

**Figure 11.** The Grad-CAM maps compare PTA with GPM before frequency correction (“Ours”).

## Installation

Run these commands from the repository root with Git, Conda and an NVIDIA driver compatible with CUDA 11.8.

```bash
conda create -n gpm python=3.10.15 -y
conda activate gpm
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt -r requirements-clip.txt
python -m pip install -e . --no-deps
```

## Evaluation

```bash
python scripts/prepare_manifest.py --image-root data/images --classes data/classes.json --shuffle-seed 1 --output manifests/example
python scripts/extract_features.py --manifest manifests/example --checkpoint weights/ViT-B-16.pt --protocol single --output cache/example
python scripts/replay.py --cache cache/example --config configs/default.json --output outputs/example/predictions.npz
python scripts/score.py --predictions outputs/example/predictions.npz --labels manifests/example/labels.npy
```

## Acknowledgments

We thank the authors of [CLIP](https://github.com/openai/CLIP), [PTA](https://github.com/hzhxmu/PTA) and [AugMix](https://github.com/google-research/augmix) for sharing their work.
