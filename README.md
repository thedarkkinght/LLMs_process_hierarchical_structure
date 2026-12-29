# Hierarchical Structure Processing in Large Language Models

This repository provides a unit-level analysis pipeline for studying hierarchical structure processing in large language models (LLMs). The code identifies MLP units whose activations track syntactic depth beyond token length, tests their causal contribution to Chinese reading comprehension through activation interventions, and evaluates their representational alignment with human fMRI responses.

## Overview

The workflow contains four main stages:

1. **Structure-sensitive unit identification** - extract final-token MLP activations and rank units using stable held-out incremental R-squared scores across repeated stratified splits.
2. **Behavioral baseline** - evaluate the unmodified model on the C3 Chinese multiple-choice reading comprehension dataset.
3. **Targeted intervention** - ablate selected units or scale their activations during inference.
4. **Model-brain alignment** - compare incremental LLM representations with fMRI representational geometry across language-network ROIs.

## Repository Structure

```text
.
|-- 0_unit_leve_stable_r2.ipynb       # Stable unit screening with repeated train/test splits
|-- 1_test_model_raw.ipynb            # Unmodified-model C3 baseline
|-- 2_ablation.ipynb                  # Targeted unit ablation on C3
|-- 3_enhcancement.ipynb              # Two-stage activation-scaling search on C3
|-- 4_rsa_roi.ipynb                   # ROI-level model-fMRI RSA and surface visualization
|-- own_data/
|   `-- word&phrase.csv               # Chinese stimuli with different lengths and depths
|-- c3-master/                        # C3 dataset and its original baseline code
|-- top_neuron_activations_rsa/       # Precomputed incremental unit representations
|-- Match_pre-post.xlsx               # Phrase-stage stimulus correspondence
`-- langParcels_symmetrical_res03.nii.gz  # Language-network ROI atlas
```

Generated directories such as `Results_direct_depth/`, `test_c3/`, `rsa_result_roi/`, and `plots/` are created automatically by the notebooks.

## Requirements

## Installation

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

The analyses were developed with PyTorch, Hugging Face Transformers, scikit-learn, Nilearn, MNE-RSA, ANTsPy, NumPy, Pandas, and related scientific Python packages. GPU acceleration is recommended for model training.

The intervention notebooks load the model in FP16 and are intended primarily for GPU execution. Adjust the batch size and model dtype in the notebooks if required by your hardware.

## Model Setup

Place a Hugging Face-compatible model and tokenizer under `model/`. The default configuration expects:

```text
model/
`-- chinese-llama-2-7b/
    |-- config.json
    |-- tokenizer_config.json
    |-- tokenizer.model
    `-- model weight files
```

The default model identifier is configured independently near the beginning of each notebook:

```python
model_name = "chinese-llama-2-7b"
MODEL_PATH = f"./model/{model_name}/"
```

If a different compatible LLaMA-style model is used, update `MODEL_NAME` or `model_name` consistently in the relevant notebooks. Unit indices are model-specific; rerun the screening stage before performing interventions on a different checkpoint.

## Data Setup

The repository includes the following inputs:

- `own_data/word&phrase.csv`: Chinese materials grouped into 2-, 4-, 8-, and 16-character conditions with predefined syntactic-depth mappings.
- `c3-master/data/c3-m-train.json`: the C3 split used by the behavioral notebooks. Change `TEST_FILE_PATH` to evaluate another included split.
- `Match_pre-post.xlsx`: mappings between constituent-level and complete-phrase stimuli.
- `langParcels_symmetrical_res03.nii.gz`: the ROI atlas used by the fMRI analysis.
- `top_neuron_activations_rsa/`: precomputed incremental representations for eight unit-selection ratios.

The fMRI arrays used by `4_rsa_roi.ipynb` are not stored in this repository. Place them in the following layout before running the RSA analysis:

```text
subject_fmri_data/
|-- subject_1_label_<ROI>_neural_data.npy
|-- subject_2_label_<ROI>_neural_data.npy
`-- ...
```

Each array should contain stimulus-by-voxel response patterns for one participant and one ROI. The notebook currently iterates over 35 participants and all nonzero labels in the atlas.

## Running the Pipeline

Launch Jupyter from the repository root so that all relative paths resolve correctly:

```bash
jupyter lab
```

Run the notebooks in numerical order.

### 1. Identify structure-sensitive units

Open `0_unit_leve_stable_r2.ipynb` and review the configuration block before running all cells.

The notebook:

- balances stimuli across character-length conditions;
- extracts final-token activations from every MLP layer;
- compares a token-length-only regression with a regression that also includes syntactic depth;
- evaluates the incremental held-out R-squared score over 100 stratified half-splits;
- aggregates stable scores and selects the top 0.1%, 0.2%, 0.4%, 0.8%, 1%, 2%, 4%, and 8% of units.

Key settings include:

```python
BATCH_SIZE = 4
N_SPLITS = 100
TOP_RATIOS = [0.001, 0.002, 0.004, 0.008, 0.01, 0.02, 0.04, 0.08]
LOAD_EXISTING_ACTIVATIONS = False
SAVE_EACH_SPLIT_RESULTS = False
```

Set `LOAD_EXISTING_ACTIVATIONS = True` to reuse previously saved layer activations.

Main outputs are written to:

```text
Results_direct_depth/<model_name>/
|-- activations_by_layer/
|-- all_mlp_neuron_index.csv
|-- direct_depth_stimuli_metadata.csv
|-- multi_split_stability_delta_r2/
`-- top_selection_global_stable_delta_r2/
    |-- global_stable_top_0p0010_stable_delta_r2_score.csv
    `-- ...
```

### 2. Evaluate the unmodified model

Run `1_test_model_raw.ipynb` to obtain the zero-shot C3 baseline. The model chooses among A-D using the final-token logits. Per-item correctness is saved to:

```text
test_c3/<model_name>_c3_ablation_raw.npy
```

### 3. Run targeted ablation

Run `2_ablation.ipynb` after unit selection. It registers forward pre-hooks on each selected layer's MLP `down_proj` input and multiplies the selected channels by zero.

The notebook evaluates all eight selection ratios and saves a binary correctness vector for each condition under `test_c3/`.

### 4. Search for activation-scaling factors

Run `3_enhcancement.ipynb` to multiply selected channels by factors greater than or equal to one. The default two-stage search uses:

- a coarse grid from 1.0 to 2.0 in steps of 0.1;
- a fine grid within 0.1 of the best coarse value in steps of 0.01.

The notebook saves per-condition correctness vectors, logit margins, search summaries, and the best factor for each unit-selection ratio under `test_c3/`.

### 5. Run ROI-level fMRI RSA

After preparing `subject_fmri_data/`, run `4_rsa_roi.ipynb`. The analysis:

- computes a Euclidean representational dissimilarity matrix from incremental LLM unit activations;
- computes the corresponding RDM for each participant and language-network ROI;
- measures model-brain correspondence with Spearman correlation;
- performs one-sided one-sample t-tests and Benjamini-Hochberg FDR correction;
- exports significant ROI and t-statistic NIfTI maps;
- projects the results to cortical surfaces for visualization.

Outputs are saved to `rsa_result_roi/` and `plots/`.

## Reproducibility Notes

- Run notebooks from the repository root; paths are relative to the current working directory.
- Unit screening uses fixed stimulus and split seeds by default.
- Selected unit CSV files use zero-based layer indices in `layer_idx0` and MLP-channel indices in `unit`.
- The A-D labels must each map to a valid single tokenizer ID. The enhancement notebook checks this explicitly.
- The selected units and precomputed activations must come from the same model checkpoint used in downstream analyses.
- Model weights, generated activations, behavioral outputs, and participant-level fMRI arrays can be large and should normally remain outside version control.

## Third-Party Data

The bundled `c3-master/` directory contains the C3 Chinese machine reading comprehension dataset and its original documentation. See `c3-master/README.md` and `c3-master/license.txt` for dataset details, attribution, and licensing terms.
