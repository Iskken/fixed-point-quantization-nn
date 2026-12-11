# Thesis guide: post-training quantization

This guide connects the BSc thesis *Post-training quantization in resource efficient neural networks* (Budapest University of Technology and Economics, Department of Artificial Intelligence and Systems Design, 2026; supervisor: Dániel Hadházi) to the code and results in this repository. For each figure and table of the thesis it names the script that produces it and the file in `results/` that holds it.

The repository is shared by two theses that grew out of the same lab work. This guide covers only the post-training quantization thesis. Quantization-aware training is the topic of A. Maksatbek uulu's thesis; its code is listed under [Not used in this thesis](#not-used-in-this-thesis).

## Setup

```bash
git clone https://github.com/Iskken/fixed-point-quantization-nn
cd fixed-point-quantization-nn
pip install -r requirements.txt
```

Run every script as a module from the root of the repository, for example:

```bash
python -m experiments.run_conditioning_vs_quantization
python -m experiments.PTQ_techniques_on_complex_model.run_multiseed_ptq_comparison
python -m experiments.cnn_image_classification.run_cnn_multiseed
```

- Chapters 4 and 5 run on a CPU. They use NumPy, and PyTorch for the fine-tuning on quantized activations.
- Chapter 6 uses PyTorch. MNIST and SVHN are downloaded by `torchvision` on first use.
- Chapter 7 uses ResNet-20 on CIFAR-10 from `piecewise_nonlinearity/`. A GPU is recommended.
- The trained floating-point models are committed, so the post-training scripts run without retraining: `results/complex_model/complex_mlp_float.npz`, `results/cnn_image_classification/{mnist,svhn}_cnn_float.pt` and `piecewise_nonlinearity/pretrained/`.
- The scripts fix their random seeds. Most of them save their figures and a JSON file with all numbers to the matching folder in `results/`. The early scripts of Sections 4.1 and 4.2 print their numbers and show their figures instead; their PNG files in `results/` were saved from the figure window.
- Figures 4.1, 4.2, 5.2 and 5.3 of the thesis are drawn by `python -m experiments.plot_thesis_figures` from the result files, in the style of Figures 4.3 and 5.1. It writes them to `results/thesis_figures/`. For Figures 4.1 and 4.2 it reads the values recorded from a rerun of their scripts (`results/thesis_figures/*_data.json`); `--capture` reruns them.

## Code map

| File | Contents | Thesis |
|---|---|---|
| `src/quantization/quantize.py` | Fixed-point quantizer in NumPy: B total bits, F fractional bits, round half to even, saturation | 3.1 |
| `src/quantization/torch_quantize.py` | The same quantizer in PyTorch, bit for bit equal to the NumPy one (checked in `experiments/test_torch_mlp.py`) | 3.1, 3.6 |
| `src/data/conditioned_dataset.py` | Linear regression data with a chosen condition number | 3.4.1 |
| `src/data/dataset.py` | Sine regression and the complex regression task | 3.4.2, 3.4.3 |
| `src/data/image_datasets.py` | MNIST and SVHN, split into training, validation and test sets | 3.4.4 |
| `src/models/linear_regression.py`, `neural_network.py`, `mlp.py` | NumPy models: linear regression, the sine network and the deeper MLP | 3.4 |
| `src/models/torch_mlp.py`, `torch_cnn.py` | The MLP in PyTorch (checked against the NumPy model in `experiments/test_torch_mlp.py`) and the LeNet-style CNN | 3.4, 3.6 |
| `src/models/layerwise_ptq.py`, `layerwise_ptq_cnn.py` | Layer-by-layer post-training quantization with fine-tuning on floating-point or on quantized activations, for the MLP and the CNN | 3.5 |
| `piecewise_nonlinearity/models/resnet20.py`, `models/quant_layers.py`, `quantizers/base.py`, `train_float.py` | ResNet-20, its quantized layers, the calibrated uniform quantizer and the floating-point training | 3.4.5, 7 |

## Figures and tables

Scripts are in `experiments/` and outputs in `results/` unless the path says otherwise.

### Chapter 4: Sensitivity to fixed-point quantization

| Thesis | Script | Output |
|---|---|---|
| Table 4.1 | `run_conditioning_vs_quantization.py` | printed, per seed |
| Figure 4.1 | `run_egv_distribution.py` at commit `632a8be` (see the note below); drawn by `plot_thesis_figures.py` | `thesis_figures/cond_sensitivity_data.json`, `thesis_figures/cond_sensitivity.png` (first version: `quantization_sensitivity/Qu_Sensitivity_VS_Cond_ns.png`) |
| Eigenvalue scale (Section 4.1, text) | `run_cond_number_scale.py` | printed |
| Section 3.4.2: width and learning rate of the sine network | `run_mlp_sine_experiment.py` | `sine_experiment/` |
| Table 4.2 | `run_quantized_mlp_experiment.py`, with `total_bits` set to 8 and 16 (and fractional bits 5 and 7 added for the 8-bit column) | printed |
| Figure 4.2 | `run_quantized_mlp_experiment.py` with `total_bits=8`; drawn by `plot_thesis_figures.py` | `thesis_figures/sine_quantized_data.json`, `thesis_figures/sine_quantized.png` |
| Floating-point MLP (Section 3.4.3) | `run_complex_model_training.py` | `complex_model/` |
| Figure 4.3 | `PTQ_techniques_on_complex_model/run_quantize_layers_at_once.py` | `PTQ_techniques_on_complex_model/quantize_all_at_once_mse_vs_fbits.png`, `quantize_all_at_once_results.json` |
| Table 4.3, Figure 4.4 | `quantization_noise_budget/run_noise_budget.py` | `quantization_noise_budget/noise_budget_results.json`, `noise_budget_crossover.png` |
| Figure 4.5 | `quantization_noise_budget/run_noise_level_sweep.py` | `quantization_noise_budget/noise_level_sweep_results.json`, `noise_level_sweep.png` |
| Figure 4.6 | `quantization_noise_budget/run_noise_budget.py` | `quantization_noise_budget/noise_budget_per_layer.png` |

Notes on two figures:
- **Figure 4.1** was made by the first version of `run_egv_distribution.py` (commit `632a8be`: weights drawn from U(−2, 2), noise standard deviation 0.01). The script was changed later, and the current version gives different numbers. `python -m experiments.plot_thesis_figures --capture` reruns that version in a temporary worktree and records the plotted values. Only the first point (dimension 3, condition number 2) can differ slightly between runs, because its eigenvalues are drawn before any seed is set.
- **Figure 4.2** shows the 8-bit run. The committed script sets `total_bits=16`, which gives `sine_experiment/float_vs_quantized_NN_large_total_bits.png` and the 16-bit column of Table 4.2. The 8/2 curve of the earlier `sine_experiment/float_vs_quantized_NN.png` does not come out of the committed code; the redrawn figure shows what the committed code gives, whose test MSE (0.135) is the one in Table 4.2.

### Chapter 5: Layer-by-layer post-training quantization (MLP)

All scripts are in `experiments/PTQ_techniques_on_complex_model/`, and all outputs are in `results/PTQ_techniques_on_complex_model/`.

| Thesis | Script | Output |
|---|---|---|
| Figure 5.1, Table 5.1 | `run_quantize_layer_by_layer_no_finetune.py`, `run_quantize_layer_by_layer.py` | `quantize_layer_by_layer_no_finetune_vs_finetune.png`, `quantize_layer_by_layer_no_finetune_results.json`, `quantize_layer_by_layer_results.json` |
| Table 5.2 | `run_quantize_layer_by_layer.py` | `quantize_layer_by_layer_results.json` |
| Section 5.3 (learning rates on the reference seed) | `run_torch_quantized_activation_finetune.py`, `run_finetune_lr_scan.py` | `torch_layerwise_comparison.json`, `finetune_lr_scan_results.json` |
| Tables 5.3 and 5.4, Figures 5.2 and 5.3 (24 seeds) | `run_multiseed_ptq_comparison.py`; Figures 5.2 and 5.3 drawn by `plot_thesis_figures.py` | `multiseed_summary.json`, `multiseed/`, `thesis_figures/mlp_paired_scatter.png`, `thesis_figures/mlp_lr_sensitivity.png` |

### Chapter 6: Quantizing convolutional networks

| Thesis | Script | Output |
|---|---|---|
| Section 6.1 (floating-point baselines) | `cnn_image_classification/run_cnn_float_training.py` | `cnn_image_classification/{mnist,svhn}_cnn_float.pt`, `{mnist,svhn}_cnn_config.json` |
| Table 6.1, Figures 6.1 and 6.2 | `cnn_image_classification/run_cnn_one_shot_ptq.py` | `cnn_image_classification/one_shot_ptq_results.json`, `cnn_one_shot_bit_allocation.png`, `cnn_tensor_formats.png` |
| Section 6.3 (distributions) | `distributions_normalization/run_tensor_distributions.py` | `distributions_normalization/tensor_distributions.json` |
| Table 6.2, Figure 6.3 | `distributions_normalization/run_normalization.py`; BatchNorm folding check: `run_batchnorm_bias_check.py` | `distributions_normalization/normalization_results.json`, `normalization_one_shot.png`, `batchnorm_bias_check.json` |
| Table 6.3, Figure 6.4 | `cnn_image_classification/run_cnn_layerwise_ptq.py` | `cnn_image_classification/layerwise_ptq_{mnist,svhn}.json`, `cnn_layerwise_progression.png` |
| Table 6.4, Figure 6.5 (8 seeds) | `cnn_image_classification/run_cnn_multiseed.py` | `cnn_image_classification/multiseed_summary.json`, `multiseed/`, `cnn_multiseed_comparison.png` |

### Chapter 7: ResNet-20 on CIFAR-10

- **Floating-point models:** `piecewise_nonlinearity/train_float.py`. The models are in `piecewise_nonlinearity/pretrained/` and their accuracies in `piecewise_nonlinearity/results/float/`.
- **Table 7.1:** the numbers come from the `start` entry of the ResNet-20 result files in `piecewise_nonlinearity/results/qat/main/` (seeds 1 to 4). This entry is the validation accuracy after the quantizers are calibrated on one training batch and before any training step, without (`val_acc`) and with (`val_acc_reest`) BatchNorm re-estimation. All runs of the same seed and bit width start from the same floating-point model, and their `start` values agree to within 0.6 points; for each seed, the thesis gives the mean of the distinct values. Only this starting point is used in the thesis. The training that follows it belongs to the joint lab work on quantization-aware training.

## Not used in this thesis

The following parts of the repository belong to the joint lab work on quantization-aware training (QAT), which is also the topic of A. Maksatbek uulu's thesis. The post-training thesis does not use them.

- `QAT_UPDATE_RULE.md`
- `src/models/torch_qat.py`, `src/models/torch_qat_batched.py`, `src/quantization/torch_stair.py`, `src/visualization/qat_plots.py`
- `experiments/torch_qat/` and `results/torch_qat/`
- the QAT, gradient-deadlock and α-schedule scripts in `experiments/`, for example `run_gradient_deadlock_solution.py`, `run_optimal_alpha.py` and `run_optimal_alpha_converge.py`
- in `piecewise_nonlinearity/`: the QAT training code (`train_qat.py`, `train_layerwise.py`, `tune.py`, `schedule_study.py`) and the staircase, STE, EWGS and DSQ quantizers
