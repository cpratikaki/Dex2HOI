<div align="center">

# Dex2HOI: Dexterous Bimanual Two-Object Interaction Generation

[![Project](https://img.shields.io/badge/Project-Page-green)](https://cpratikaki.github.io/dex2hoi/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.30444-b31b1b.svg)](https://arxiv.org/pdf/2605.30444)
[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](#)

</div>


<div align="center">
<img src="assets/teaser.jpg" width="90%">
</div>

---

## 🔎 Abstract

Recent advances in 4D Human-Object Interaction (HOI) generation have enabled increasingly realistic motion synthesis, particularly for single-object manipulation. Yet current research overlooks an inherent property of human behavior: people naturally coordinate both hands and manipulate multiple objects simultaneously. To address this gap, we present **Dex2HOI**, a unified diffusion model for single- and two-object HOI synthesis from text. At its core, Dex2HOI employs a Dual-Stream Diffusion approach, where each object is processed in a dedicated interaction stream and coordinated through bidirectional cross-attention. To synthesize the final motion, we introduce a Motion Fusion Network integrated with novel hand-relative object representations and contact-aware conditioning applied across the whole sequence. By sampling the diffusion process autoregressively over prefix-conditioned windows, Dex2HOI generates arbitrarily long sequences at real-time speed omitting redundant test-time optimization, achieving up to ×540 inference speed-up over prior state-of-the-art methods. Extensive evaluation on both single- and two-object benchmarks demonstrates *state-of-the-art* quantitative results, marking a step beyond conventional single-object HOI generation and toward expressive multi-object manipulation.

---

## Installation

**Python 3.11, CUDA 12.6+**

```bash
conda create -n dex2hoi python=3.11
conda activate dex2hoi
```

**PyTorch**:
```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```

**PyTorch Geometric**:
```bash
pip install torch-geometric==2.7.0
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
```

**PyTorch3D** — see [install guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)):
```bash
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

**BPS (Basis Point Sets)**:
```bash
pip install git+https://github.com/otaheri/bps_torch
```

**Blender / bpy** — two separate installs are needed:

- `bpy` (Python library) — used during inference to build `.blend` scene files:
  ```bash
  pip install bpy==4.3.0 --extra-index-url https://download.blender.org/pypi/
  ```
- **Blender 4.3 binary** — required only for rendering `.blend` files to images/video and FBX export (scripts call `blender --background --python ...`). Download from [blender.org](https://www.blender.org/download/) and set the path in rendering scripts.

**Remaining dependencies**:
```bash
pip install -r requirements.txt
```

---

## HUMOTO Dataset Preprocessing

End-to-end preparation of the [HUMOTO](https://adobe-research.github.io/humoto/) dataset for Dex2HOI training and evaluation.  The pipeline converts FBX files into 60-frame sequences with our provided train/test split on HUMOTO.

### Overview

```
Step 1 — Clear root scale         
Step 2 — Transfer to Mixamo-bone   
Step 3 — Extract pickle data      
Step 4 — Copy YAML metadata
Step 5 — Cut into sub-sequences
```

### Prerequisites

---

The full [HUMOTO](https://adobe-research.github.io/humoto/) dataset is organized as follows:
```
humoto
├── humoto_0805
│   ├── <sequence_name>
│   │   ├── <sequence_name>.fbx
│   │   │── <sequence_name>.glb
│   │   └── <sequence_name>.yaml
│   └── ...
└── humoto_objects_0805
│   ├── <object_name>
│   │   ├── <object_name>.fbx
│   │   ├── <object_name>.glb
│   │   ├── <object_name>.obj
│   │   └── <object_name>.yaml
├── └── ...
```
The `humoto_0805` folders contain the motion sequences, while the `humoto_objects_0805` folder contains object meshes and metadata.


**Steps 1–4** follow the standard HUMOTO conversion pipeline (see
[humoto/README.md](https://github.com/adobe-research/humoto/blob/main/README.md))


**Step 5: Cut sequences:**

```bash
python scripts/prepare_humoto.py \
    --src /path/to/humoto_0805 \
    --dst data/datasets/HUMOTO \
    --max-frames 60 \
    --min-frames 20
```

Key options:

| Argument | Default | Description |
|----------|---------|-------------|
| `--max-frames` | 60 | Maximum frames per sequence; longer segments are truncated from the start |
| `--min-frames` | 20 | Minimum frames; shorter segments are skipped |
| `--move-threshold` | 0.01 | Translation displacement (m) to classify an object as moving |


Suggest train-test splits for two object sequences are placed in `data/`.


---

## GRAB Dataset

Download the GRAB dataset from [grab.is.tue.mpg.de](https://grab.is.tue.mpg.de/) and place it under `data/datasets/`:

```
data/datasets/
└── GRAB/
    └── grab_extracted/
    └── grab_neutral/
```

## SMPL Models

Download the SMPL and MANO models from [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/) and place them under `data/datasets/smpl_models/`:

```
data/datasets/
└── smpl_models/
    └── mano/
    └── smpl/
    └── smplh/
    └── smplx/       
```

---

## Checkpoints

Pre-trained model checkpoints and evaluators are available for download from [Google Drive](https://drive.google.com/drive/folders/1aCd23aVG9lh95DXYOIFfM3k2V_8uLAYO?usp=sharing).

Download and place the contents under `checkpoints/`:

```
checkpoints/
├── humoto/
│   └── model.pt
├── humoto_eval/
│   └── humoto_eval.pt
├── grab/
│   └── model.pt
└── grab_eval/
    └── (evaluator files)
```

---

## Inference

### HUMOTO

```bash
MODEL_PATH=checkpoints/humoto/model.pt  ./scripts/run_infer_humoto.sh
```

### GRAB

```bash
MODEL_PATH=checkpoints/grab/model.pt ./scripts/run_infer_grab.sh
```

Add `RENDER=1` to render with Blender after inference.

---



## Evaluation



### HUMOTO

Run multi-seed inference over the test set and compute metrics; Results are written to `<model_dir>/eval/metrics.json`.

```bash
MODEL_PATH=checkpoints/humoto/model.pt \
EVALUATOR_DIR=checkpoints/humoto_eval \
bash scripts/run_eval_humoto.sh
```


### GRAB

Run multi-seed inference over the test set and compute metrics; Results are written to `<model_dir>/eval/metrics.json`.

```bash
MODEL_PATH=checkpoints/grab/model.pt \
EVALUATOR_DIR=checkpoints/grab_eval \
bash scripts/run_eval_grab.sh
```



## Metrics

| Metric | Description |
|--------|-------------|
| `FID` | Fréchet distance between GT and generated embeddings |
| `diversity` | Mean pairwise L2 distance among generated embeddings |
| `multimodality` | Mean pairwise distance within the same condition |
| `MM_dist` | Mean motion-text embedding distance (HUMOTO) |
| `R_precision@3` | Top-k text retrieval accuracy (HUMOTO) |
| `precision_accuracy` | Top-3 action label accuracy (GRAB) |
| `pen_depth_mean/std` | Mean per-frame hand-object penetration depth (set `COMPUTE_PEN=1`) |



---

## Training

### HuMoTo

```bash
bash scripts/train_humoto.sh
```

### GRAB

```bash
bash scripts/train_grab.sh
```


---

## Citation

If you find our work helpful, please cite:

```bibtex
@misc{pratikaki2026dex2hoidexterousbimanualtwoobject,
      title={Dex2HOI: Dexterous Bimanual Two-Object Interaction Generation}, 
      author={Chrysa Pratikaki and Pablo Ruiz-Ponce and Jiankang Deng and Stefanos Zafeiriou and Rolandos Alexandros Potamias},
      year={2026},
      eprint={2605.30444},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.30444}, 
}
```

---


## Acknowledgements

This codebase builds on several prior works:

- **[HOIDiNi](https://github.com/hoidi/hoidini)** — GRAB data manipulation, body model and forward kinematics utils used in GRAB training.
- **[CLoSD](https://github.com/GuyTevet/CLoSD)** — The diffusion planner backbone (`model/diffusion_planner/`) is adapted from CLoSD.
- **[HUMOTO](https://adobe-research.github.io/humoto/)** — HUMOTO dataset sequences and the Mixamo skeleton utils.


> [!IMPORTANT]
> We do not redistribute HUMOTO and GRAB datasets and SMPL-X models in this repository. Please consider following original licenses from each project as well as citing them for your own work.
