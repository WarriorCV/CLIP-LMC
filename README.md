# CLIP-LMC

**[CLIP-Driven Lifelong multi-view clustering](https://doi.org/10.1016/j.patcog.2026.113425)**<br>
Shen Ouyang, Honglin Yuan, Dongliang Wang, Yuan Sun, Zhenwen Ren and Xingfeng Li<br>
*Pattern Recognition* 178 (2026), 113425

[Paper](https://doi.org/10.1016/j.patcog.2026.113425) · [Oxford data](data/) · [Weights](https://github.com/WarriorCV/CLIP-LMC/releases/tag/v1.0.0) · [Implementation notes](#implementation-notes) · [Citation](#citation)

This repository contains an Oxford-only, paired-view adaptation of CLIP-LMC. It includes all 800 samples, three aligned feature views and cached CLIP scores. One command trains the clustering model from scratch. You can also evaluate both stages using the released checkpoints.

## Quick start

The reference run used Python 3.9.25, PyTorch 2.8.0 with CUDA 12.8 and an RTX 3090. Use a fresh Python environment.

```bash
git clone https://github.com/WarriorCV/CLIP-LMC.git
cd CLIP-LMC
python -m pip install -r requirements.txt
python main.py
```

By default the program initializes a new model with seed 11, trains **RPS** and writes to `runs/train-RPS-s11/`. It uses the bundled frozen CLIP similarities, so training needs no checkpoint download. The script selects CUDA if available. Pass `--device cpu` to run on CPU. Numerical results can vary with the hardware and software stack. Use a new `--out` directory for each repeat.

## Checkpoints

| Download | When it was saved | How to use it |
| --- | --- | --- |
| [initial.pt](https://github.com/WarriorCV/CLIP-LMC/releases/download/v1.0.0/initial.pt) | Seed 11, after prototype initialization and before the first optimizer step | Optional reference for training from scratch |
| [V2.pt](https://github.com/WarriorCV/CLIP-LMC/releases/download/v1.0.0/V2.pt) | After 50 epochs on X1 and X2 | Reconstruct the fused representation for V3 |
| [V3.pt](https://github.com/WarriorCV/CLIP-LMC/releases/download/v1.0.0/V3.pt) | After 50 epochs on the fused representation and X3 | Evaluate the final model together with V2 |
| [SHA256SUMS](https://github.com/WarriorCV/CLIP-LMC/releases/download/v1.0.0/SHA256SUMS) | SHA-256 digests of the three state dictionaries | Verify downloads |

### Evaluate the trained model

Download both stages into `weights/`. V3 takes the representation computed with V2 as input.

```bash
mkdir -p weights
base=https://github.com/WarriorCV/CLIP-LMC/releases/download/v1.0.0
for file in initial.pt V2.pt V3.pt SHA256SUMS; do
    curl -fL "$base/$file" -o "weights/$file"
done
(cd weights && sha256sum -c SHA256SUMS)
python main.py --weights weights
```

### Replay the initialization

```bash
python main.py --initial weights/initial.pt --out runs/replay
```

This strict replay checks the saved tensors against a fresh seed-11 initialization before loading them. Run it on the reference setup. If the initialization differs across devices, use `python main.py` with a fresh output directory for native initialization. On the reference GPU, a fresh run and a replay produced byte-identical V2 and V3 checkpoints. Evaluation from those checkpoints reproduced both stages' predictions.

## Oxford results

Each row reports the final V3 clustering on all 800 samples, in percent. The default seed was selected after reviewing seeds 7–21. It is a reproducibility example. The last column gives the mean and sample standard deviation across all 15 seeds for context.

| Objective | ACC | NMI | ARI | 15 seeds · ACC / NMI / ARI |
| --- | ---: | ---: | ---: | --- |
| R | 35.250 | 7.190 | 6.098 | 36.925 ± 3.340 / 7.637 ± 2.883 / 6.213 ± 2.467 |
| RP | 41.000 | 6.186 | 5.431 | 35.175 ± 3.964 / 4.882 ± 2.295 / 4.025 ± 2.199 |
| RS | 37.875 | 9.257 | 7.142 | 38.717 ± 3.146 / 9.003 ± 2.698 / 7.362 ± 2.081 |
| **RPS** | **42.500** | **10.350** | **9.262** | 39.917 ± 3.645 / 9.223 ± 2.256 / 7.835 ± 2.300 |

For comparison, the paper reports 39.120 / 7.860 / 6.580 for Oxford in Table 2. The results above describe this release.

To run the three additional ablations after the default run, use

```bash
for loss in R RP RS; do
    python main.py --loss "$loss" --seed 11
done
```

Each run saves `initial.pt`, `V2.pt`, `V3.pt`, `run.json` (configuration and training traces), `predictions.npz` and `metrics.json`. Evaluation mode writes only the metadata, predictions and metrics. Prediction rows in `p` correspond to V2 and V3. The scoring module reads Y after the predictions are written and their checksum is verified.

## Implementation notes

- **Inputs.** [Oxford-IIIT Pet](data/README.md) with four known category names, 200 samples per category and 1764-, 10- and 128-dimensional views. We compute the top ten anchors for each prompt from the cached CLIP ViT-B/32 similarities.
- **Stages.** V2 jointly learns from X1 and X2. V3 transfers the compatible weights and takes the mean of the standardized V2 latents together with X3. The new X3 encoder gets ten reconstruction steps. The first encoder in each pair stays frozen.
- **Objective.** R applies attention regularization with γ = 0.02 and a batch-size reduction. P combines prototype contrast P1 and anchor compactness P2. The P1 weight first becomes positive at epoch 7 and reaches 1 at epoch 31. P2 has weight 1 from epoch 1. S contrasts projected attention features, excluding self-pairs. All variants share the same initialization and readout rules. Without S, the final sample projection receives no S gradients.
- **Training.** Adam, learning rate 0.001, batch size 200, latent dimension 256, TeLU encoders and 50 epochs per stage. Prototypes are calibrated at the start of each stage. The release uses fixed CLIP class order and contrasts the two branches. It omits the paper's explicit historical prototype bank, training-time Hungarian alignment, dynamic neighbor expansion and five-epoch calibration.
- **Readout.** Standardize and row-normalize the concatenated features, reduce to four dimensions with PCA, then run seeded KMeans with ten initializations. ACC uses optimal label matching only at evaluation.

See [configuration](clip_lmc/config.py), [model and losses](clip_lmc/model.py), [training](clip_lmc/engine.py) and [evaluation](clip_lmc/evaluation.py). The [data notice](data/README.md#data-license) covers attribution and sharing terms for the Oxford files.

## Citation

```bibtex
@article{ouyang2026cliplmc,
  title   = {{CLIP}-Driven Lifelong multi-view clustering},
  author  = {Ouyang, Shen and Yuan, Honglin and Wang, Dongliang and Sun, Yuan and Ren, Zhenwen and Li, Xingfeng},
  journal = {Pattern Recognition},
  volume  = {178},
  pages   = {113425},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.113425}
}
```
