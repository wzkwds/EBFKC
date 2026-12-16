# EBFKC

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-6554C0)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2610.01933-b31b1b)](https://arxiv.org/abs/2610.01933)

**[Error-Corrected Inference-Time Scaling for Imperfect Diffusion Models](https://arxiv.org/abs/2610.01933)**

Zuokai Wen, Louis Grenioux, Weinan E, Jiequn Han

Official PyTorch implementation of the **Energy-based Feynman–Kac Corrector (EBFKC)**.

[Environment](#environment) · [Experiments](#experiments) · [Training](#training) · [Citation](#citation)

[![Particle trajectories for four samplers on a reward-tilted Gaussian mixture.](assets/figure1.png)](https://arxiv.org/html/2610.01933v1#S3.F1)

<a id="environment"></a>

## Environment 🏝️

```bash
conda create -n ebfkc -c conda-forge python=3.10 pip openmm=8.2 openmmtools=0.25.0
conda activate ebfkc
python -m pip install -r requirements.txt
```

<a id="experiments"></a>

## Experiments 🧪

Diffusion sampling uses **EBFKC on EAT** with VCG by default. Use `--method all` to compare all four samplers or `--no-vcg` to disable VCG.

### Gaussian Mixture Models

```bash
# --task: annealing | reward | both
# --method: ebfkc-eat | ebfkc-mit | fkc-eat | fkc-mit | all
python gmm.py --task both
```

### Double Well and Lennard-Jones

DW-4 👇

```bash
python sample_reference.py --system dw --task annealing --output data/dw_annealing.pt
python sample_reference.py --system dw --task reward --output data/dw_reward.pt
python dw.py --checkpoint checkpoint/dw4_ebm.pt \
    --annealing-reference data/dw_annealing.pt --reward-reference data/dw_reward.pt
```

LJ-13 👇

```bash
python sample_reference.py --system lj --task annealing --output data/lj_annealing.pt
python sample_reference.py --system lj --task reward --output data/lj_reward.pt
python lj.py --checkpoint checkpoint/lj13_ebm.pt \
    --annealing-reference data/lj_annealing.pt --reward-reference data/lj_reward.pt
```

### Alanine Dipeptide Annealing

Download `trajectory800.h5` and `trajectory300.h5` from [RNE-ALDP](https://huggingface.co/datasets/JJHE/RNE-ALDP/tree/main) into `data/rne/`.

```bash
# Prepare the Ala-2 inputs once
python prepare_aldp.py --checkpoint checkpoint/ala2_800K_ebm.pt \
    --base-reference data/rne/trajectory800.h5 --target-reference data/rne/trajectory300.h5

# Anneal from 800 K to 300 K
python aldp.py
```

### Free Energy Estimation

Generate the 300 K references.

```bash
python umbrella_md.py --system aldp
python opes.py --system ala4
```

Diffusion sampling 👇

```bash
python free_energy.py --system aldp
python free_energy.py --system ala4
```

<a id="training"></a>

## Training 🏋️

Pretrained models are in [`checkpoint/`](checkpoint/). To train from scratch, run the commands for your system.

```bash
# DW-4 and LJ-13
system=dw  # dw | lj
python sample_reference.py --system "$system" --task base --output "data/${system}_base.pt"
python train_ebm.py --system "$system" --data "data/${system}_base.pt"

# Ala-2
python train_ebm.py --system aldp --train-temperature 800 --data data/aldp/aldp_rne_800K.pt
python train_ebm.py --system aldp --train-temperature 300 --data data/aldp/aldp_rne_300K.pt

# Ala-4
python train_ebm.py --system ala4 --data data/ala4_opes_300K.pt
```

<a id="citation"></a>

## Citation 📖

```bibtex
@article{wen2026error,
  title={Error-Corrected Inference-Time Scaling for Imperfect Diffusion Models},
  author={Wen, Zuokai and Grenioux, Louis and E, Weinan and Han, Jiequn},
  journal={arXiv preprint arXiv:2610.01933},
  year={2026}
}
```
