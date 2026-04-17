# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a PyTorch-based machine learning project that classifies hand silhouettes from rock art paintings to predict demographic features (sex/age classification). The project uses deep learning models (EfficientNet, MobileViT) with customizable training pipelines.

## Common Commands

### Training a Model

```bash
# Basic training with default config parameters
python train.py --config hand_mask_b3_all

# Override batch size and number of epochs
python train.py --config hand_mask_b3_all --batch 32 --epochs 50

# Track multiple runs
python train.py --config hand_mask_b3_all --run run1
python train.py --config hand_mask_b3_all --run run2
```

Available configs are YAML files in `configs/` directory. Common ones:
- `hand_mask_b3_all` - EfficientNet-B3 on full hand mask dataset
- `cave_b3.yaml` - Cave-specific hand data with EfficientNet-B3
- `mobilevit_s_all` - MobileViT-S variant

### Setup

```bash
# Create conda environment with Python 3.10.16
conda create -n rock-art python=3.10.16
conda activate rock-art

# Install dependencies
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip install torchsummary numpy scikit-learn pyyaml munch matplotlib torchmetrics opencv-python scikit-image
```

Or use the provided requirements file (note: typo in filename - `requeriments.txt`):
```bash
# Manually execute commands from requeriments.txt since it's not standard pip format
```

### Jupyter Notebooks for Data Processing

The `cave/` directory contains data preparation notebooks:
- `v1_silhouette_extraction.ipynb` - Extract hand silhouettes from contours
- `v2_geometric_transformations.ipynb` - Apply geometric transformations
- `v3_augmentation_binary.ipynb` - Binary image augmentation
- `v4_augmentation_3D_composition.ipynb` - 3D augmentation techniques
- `v5_create_numpy_arrays.ipynb` - Convert processed images to NPZ datasets

### Analysis and Visualization

```bash
# Trace and visualization scripts in stats/ directory
python stats/trace.py           # Model tracing
python stats/confusion_matrix.py # Confusion matrix analysis
python stats/plots.py           # Generate plots
```

## Architecture Overview

### Training Pipeline

```
train.py
├── Load Config (YAML) → parameters
├── Load Dataset (NPZ) → train_loader, valid_loader
├── Build Model (CustomModel wrapper + head)
└── Train Loop (trainer.py)
    ├── Forward pass
    ├── Compute loss (configurable: CrossEntropyLoss, FocalLoss)
    ├── Backward pass
    └── Optimize weights
```

### Configuration System

Configs are YAML files with parameters (see `configs/hand_mask_b3_all.yaml` for structure):

```yaml
model:              # Base model selection (torchvision or timm)
  source: 'torchvision'
  name: "efficientnet_b3"
  pretrained: True

batch: 24           # Batch size
epochs: 100         # Training epochs
initial_lr: 0.001   # Learning rate

dataset:            # Dataset file paths (NPZ format)
  train_file: './datasets/hand_mask/tra_masks_400x300.npz'
  validation_file: './datasets/hand_mask/val_masks_400x300.npz'
  checkpoint_dir: 'output/models'

augmentation:       # Data augmentation parameters
  rotation_range: 10
  width_shift_range: 0.1
  height_shift_range: 0.1

classifier:         # Custom head parameters
  dropout: 0.2
  activation: 'none'
  out_features: 2   # Number of output classes

loss:               # Loss function configuration
  type: 'CrossEntropyLoss'
```

Parameters can be overridden via command line:
- `--config <name>` - Config file name (without .yaml)
- `--batch <int>` - Override batch size
- `--epochs <int>` - Override epoch count
- `--run <name>` - Run identifier for tracking

### Model Architecture

**CustomModel** (src/models/CustomModel.py) wraps base models:
1. Loads base model from torchvision or timm (EfficientNet, MobileViT, etc.)
2. Gets feature output size via `num_features()`
3. Replaces default classifier head with custom head from `get_head()`
4. Supports both `torchvision` models (replace `.classifier`) and timm models (replace `.head`)

**Custom Heads** (src/models/CustomHead*.py):
- `CustomHeadEfficientNet` - For EfficientNet models
- `CustomHeadMobilevit` - For MobileViT models
- Both implement dropout + activation + output layer

### Data Loading

**BoneAgeDataLoader** (src/dataloader/BoneAgeDataLoader.py):
- Loads NPZ files containing image arrays and labels
- Supports optional filtering by sample count or demographic segments
- Applies transformations (augmentation for training, normalization for validation)

**Transformations** (src/loaddataset.py):
- Training: Random affine transforms (rotation, translation)
- Validation: Simple normalization (ToImage + convert to float32)
- Applied using torchvision v2 transforms

### Loss Functions and Metrics

- **CategoricalAccuracy** (src/models/CategoricalAccuracy.py) - Standard accuracy metric
- **CrossEntropyLoss** - Standard PyTorch loss (configurable weight)
- **FocalLoss** (src/models/FocalLoss.py) - For handling class imbalance (configurable gamma)
- **CategoricalFocalCrossentropy** - Alternative focal loss implementation

### Learning Rate Scheduling

Optional warmup and cosine decay (src/utils/warmup_cosine_decay.py):
- Warmup phase: Linear increase from start_lr to target_lr
- Hold phase: Maintain target_lr
- Decay phase: Cosine annealing to alpha (minimum lr)

Configured via optional `warmup` section in config YAML.

### Checkpoint and Metrics Management

**modelfile.py** (src/utils/modelfile.py):
- Saves/loads model checkpoints to `checkpoint_dir`
- Tracks training metrics (loss, accuracy) per epoch
- Implements early stopping logic based on validation loss

### Device Management

**torch_setup.py** (src/utils/torch_setup.py):
- Configures CUDA/GPU availability
- Sets precision settings (matmul precision from config)
- Moves model to appropriate device (GPU/CPU)

## Key Files Reference

| File | Purpose |
|------|---------|
| `train.py` | Main entry point - orchestrates training pipeline |
| `src/trainer.py` | Training loop implementation |
| `src/validate.py` | Validation loop |
| `src/loaddataset.py` | Dataset loading and transformation |
| `src/buildmodel.py` | Model instantiation |
| `src/utils/config.py` | Configuration loading from YAML + CLI args |
| `src/models/CustomModel.py` | Model wrapper for base models |
| `src/models/utils.py` | `get_base_model()`, `get_head()` factories |
| `src/dataloader/BoneAgeDataLoader.py` | Custom PyTorch Dataset class |
| `configs/*.yaml` | Training configuration files |
| `cave/*.ipynb` | Data preprocessing and exploration notebooks |

## Common Development Tasks

### Adding a New Model Architecture

1. Update config YAML with model name/source
2. Ensure model is available in torchvision or timm
3. Create corresponding custom head in `src/models/CustomHead*.py` if needed
4. Update `get_head()` logic in `src/models/utils.py` to select correct head

### Modifying Loss Function

Edit `src/utils/train.py` function `get_loss_function()` to add new loss types. Update config to reference new loss name.

### Changing Data Augmentation

Modify `transform_train()` in `src/loaddataset.py` to add new augmentation strategies. Add configurable parameters to config YAML.

### Analyzing Training Results

Notebooks in root directory analyze outputs:
- `data_outputs_trace_plot.ipynb` - Plot training traces
- `data_outputs_ensemble_paper.ipynb` - Ensemble analysis
- `data_cave_outputs_analysis.ipynb` - Cave-specific analysis

## Dataset Format

Training data is stored as NPZ (compressed NumPy) files with structure:
```
{
  'images': np.ndarray of shape (N, H, W, 3) or (N, H, W),
  'labels': np.ndarray of shape (N,),
  'metadata': optional additional fields
}
```

Default image size: 400x300 pixels. Paths and sizes defined in config YAML.

## Important Notes

- Input image sizes are typically 400x300 (height x width)
- Batch size and augmentation parameters significantly impact training
- Early stopping is based on validation loss (see `modelfile.py`)
- Config files override each other in precedence: default config < command line args
- Models are saved to `output/models/` directory (configurable)
- GPU CUDA 11.8 is assumed for default PyTorch installation
