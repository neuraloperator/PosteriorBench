# PosteriorBench: From Point Estimates to Posterior Matching in Evaluating Generative Inverse Solvers

**🎉 We are thrilled to announce that our work has been accepted to NeurIPS 2026! 🎉**

[📦 Arxiv](https://arxiv.org/abs/2609.20794) &nbsp;&nbsp; [📝 Paper](https://arxiv.org/pdf/2609.20794) &nbsp;&nbsp; [🤗 HuggingFace ](https://huggingface.co/datasets/jcy20/PosteriorBench)

Official implementation of **PosteriorBench**, a benchmark for evaluating whether generative scientific inverse solvers recover full posterior distributions, beyond accurate single estimates.

The dataset covers five physics-based inverse tasks, with reference posteriors and a common evaluation suite for posterior-generating solvers.

![Figure 1. PosteriorBench overview](assets/posteriorbench_figure1.png)

## Setup

Run commands from the repository root with the intended Python environment activated.

Most methods use the PyTorch/CUDA environment described by `requirements.txt`:

```shell
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

FunDiff uses a separate JAX environment. After creating that environment, source the helper for FunDiff experiments:

```shell
export POSTERIORBENCH_FUNDIFF_VENV=/path/to/fundiff-jax-venv
source ./fundiff_jax_env.sh
```

From the repository root, download the [PosteriorBench datasets](https://huggingface.co/datasets/jcy20/PosteriorBench) from Hugging Face:

```shell
hf download jcy20/PosteriorBench --repo-type dataset --local-dir ./data
```

The command saves the training fields and reference posteriors under `./data` with the following layout:

```text
data/
├── PDEFieldDataset_hf/     # For training
│   ├── Poisson/
│   ├── Darcy/
│   ├── LTMI/
│   ├── CCS/
│   └── RiskQuantification/
└── PosteriorDataset_hf/    # For evaluation
    ├── Poisson/
    ├── Darcy/
    ├── LTMI/
    ├── CCS/
    └── RiskQuantification/
```

Checkpoint artifacts are expected under `artifacts/checkpoints/`.

## Usage

Training code lives under `training/`, with configs under `configs/training/`.
Evaluation profiles live under `configs/evaluations/`.
Training configs and evaluation defaults use the datasets under `./data`.

```shell
# Example: train a FunDPS prior on Darcy.
python -m training.train_fundps \
  -c configs/training/darcy_fundps_64_pretrain.yml \
  --name darcy_fundps_pretrain

# Example: generate posterior samples for the first 50 Darcy cases.
DATASET=darcy
METHOD=fundps
CHECKPOINT=artifacts/checkpoints/fundps/darcy_fundps.pkl

python -m posteriorbench.generate \
  --dataset "${DATASET}" \
  --method "${METHOD}" \
  --case-source "./data" \
  --checkpoint "${CHECKPOINT}" \
  --profile "configs/evaluations/${METHOD}_${DATASET}.yaml" \
  --output "outputs/${METHOD}_${DATASET}_first50" \
  --num-samples 100 \
  --batch-size 10 \
  --max-cases 50

# Evaluate the generated posterior ensemble against the reference posterior.
python -m posteriorbench.evaluate \
  --dataset "${DATASET}" \
  --case-source "./data" \
  --predictions "outputs/${METHOD}_${DATASET}_first50" \
  --output "outputs/${METHOD}_${DATASET}_first50_eval" \
  --training-source "./data/PDEFieldDataset_hf" \
  --max-cases 50
```

Use `DATASET` in `{poisson,darcy,light_transport,ccs,risk_quantification}` and `METHOD` in `{fundps,diffusionpde,funddps,ddis,fundiff,eci,esmda,mcdropout}`.

Typical checkpoint paths are:

| Method | `CHECKPOINT` |
| --- | --- |
| `fundps` | `artifacts/checkpoints/fundps/${DATASET}_fundps.pkl` |
| `diffusionpde` | `artifacts/checkpoints/diffusionpde/${DATASET}_diffusionpde.pkl` |
| `funddps` | `artifacts/checkpoints/funddps/${DATASET}_funddps.pkl` |
| `ddis` | `artifacts/checkpoints/ddis/${DATASET}_ddis.pkl` |
| `fundiff` | `artifacts/checkpoints/fundiff/${DATASET}_fundiff` |
| `eci` | `artifacts/checkpoints/eci/${DATASET}_eci.pt` |
| `mcdropout` | `artifacts/checkpoints/mcdropout/${DATASET}_mcdropout.pt` |

## Data generation

Generation code and setup instructions are available for [Darcy and Poisson](data_generation/README.md) and [risk quantification](data_generation/risk_quantification/README.md).

## Results

Table 2 from the paper reports the main PosteriorBench results. Lower is better for all metrics.

![Table 2. Main benchmark results](assets/main_table.png)

## Citation

If you use PosteriorBench, please cite our paper:

```bibtex
@misc{yao2026posteriorbench,
  title = {{PosteriorBench}: From Point Estimates to Posterior Matching in Evaluating Generative Inverse Solvers},
  author = {Jiachen Yao and Zi-Siang Hsu and Xi Deng and Aditi Gupta and Zhuoyuan Wang and Xin Ju and Sally M Benson and Gege Wen and Anima Anandkumar},
  year = {2026},
  eprint = {2609.20794},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2609.20794}
}
```
