
# Mechanical3D

**Deep Learning-Based 3D Reconstruction of Mechanical Parts from Multi-View Smartphone Images**

Mechanical3D is a research-oriented computer vision and deep learning project focused on reconstructing mechanical components from multi-view smartphone images.

The project investigates accessible, reproducible, and computationally efficient approaches to 3D reconstruction, with potential applications in mechanical engineering, dimensional inspection, and digital manufacturing.

---

## Project Vision

Mechanical3D aims to reduce the dependency on expensive industrial 3D scanning equipment by investigating reconstruction methods based on conventional smartphone cameras.

The long-term vision is to develop an accessible reconstruction framework that students, researchers, engineers, and developers can study, reproduce, and extend.

## Research Objectives

- Reconstruct 3D geometry from multi-view RGB images.
- Investigate metric-scale reconstruction of mechanical components.
- Develop lightweight Multi-View Stereo (MVS) architectures.
- Estimate depth maps from multiple calibrated images.
- Evaluate geometric accuracy and dimensional measurement errors.
- Investigate active Next-Best-View (NBV) selection.
- Establish reproducible research and evaluation workflows.

## Research Pipeline

```mermaid
flowchart TD
    A[Multi-View RGB Images] --> B[Image Preprocessing]
    B --> C[Camera Parameter Preparation]
    C --> D[MVS Triplet Generation]
    D --> E[Dataset Validation]
    E --> F[MechanicalMVS V1]
    F --> G[Depth Estimation]
    G --> H[3D Reconstruction]
    H --> I[Geometric Evaluation]
    I --> J[Next-Best-View Selection]
```

The pipeline represents the overall research architecture, including both implemented components and planned development stages.

## Datasets

Mechanical3D currently investigates two complementary datasets.

| Dataset | Purpose |
|---|---|
| uCO3D | Model development and multi-view geometry research |
| Skoltech3D | Independent geometric evaluation |

The dataset preparation pipeline includes:

- RGB image preprocessing.
- Object mask and valid-region preparation.
- Camera intrinsic and extrinsic parameter normalization.
- OpenCV camera convention conversion.
- Intrinsic parameter adjustment after cropping and resizing.
- Multi-view image triplet generation.
- Depth range estimation.
- Training, validation, and test separation.
- DataLoader implementation and data validation.

All prepared input images are standardized to a resolution of 256 × 192 pixels.

Skoltech3D is maintained separately from the training dataset to support independent evaluation.

## MechanicalMVS V1

MechanicalMVS V1 is a custom lightweight neural network developed as part of the Mechanical3D research project.

The architecture is designed to estimate a reference-view depth map using one reference image and two source images.

| Specification | Description |
|---|---|
| Architecture | Custom Multi-View Stereo network |
| Input views | 3 |
| Input resolution | 256 × 192 |
| Learnable parameters | 40,241 |
| Framework | PyTorch |
| Output | Estimated reference-view depth map |
| Status | Architecture development and validation |

The project also investigates the feasibility of training from scratch versus fine-tuning existing pretrained MVS architectures.

Model training and quantitative performance evaluation are planned research stages.

## Development Roadmap

### Phase 1 — Dataset Preparation

- [x] Dataset selection and acquisition
- [x] Image preprocessing
- [x] Camera parameter preparation
- [x] MVS triplet generation
- [x] Depth range estimation
- [x] Dataset splitting
- [x] DataLoader implementation
- [x] Data validation

### Phase 2 — Neural Network Development

- [x] Initial MechanicalMVS V1 architecture
- [x] Network component verification
- [ ] Pretrained model compatibility investigation
- [ ] Training strategy selection
- [ ] Model training
- [ ] Hyperparameter optimization
- [ ] Quantitative depth evaluation

### Phase 3 — 3D Reconstruction

- [ ] Depth map fusion
- [ ] Point cloud generation
- [ ] Point cloud filtering
- [ ] Surface reconstruction
- [ ] Metric-scale recovery

### Phase 4 — Scientific Evaluation

- [ ] Independent dataset evaluation
- [ ] Geometric accuracy assessment
- [ ] Dimensional error analysis
- [ ] Comparison with existing approaches
- [ ] Computational efficiency evaluation

### Phase 5 — Active View Selection

- [ ] Reconstruction uncertainty analysis
- [ ] Next-Best-View strategy
- [ ] Active image acquisition guidance

### Phase 6 — Software Platform

- [ ] Reconstruction API
- [ ] User-facing application
- [ ] Automated reconstruction workflows
- [ ] Deployment architecture

## Project Structure

```text
Mechanical3D/
├── src/                   # Core implementation
├── research/              # Research scripts and analysis
├── data/                  # Local datasets
├── outputs/               # Generated research outputs
├── experiments/           # Experimental configurations
├── notebooks/             # Exploratory analysis
├── models/                # Neural network architectures
├── documentation/         # Technical documentation
├── uco3d/                 # Independent official repository
├── environment_test.py    # Environment verification
├── gpu_test.py            # GPU availability verification
├── requirements.txt       # Python dependencies
└── .gitignore
```

## Technology Stack

- Python 3.11
- PyTorch
- NVIDIA CUDA
- OpenCV
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Getting Started

### Clone the repository

```bash
git clone https://github.com/AhmatIssaAnnadif/Mechanical3D.git
cd Mechanical3D
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Verify the research environment

```bash
python environment_test.py
python gpu_test.py
```

Dataset acquisition and experiment-specific instructions will be documented progressively as the research develops.

## Data Management and Reproducibility

Large datasets, virtual environments, and external repositories are excluded from the main Git repository.

Research scripts, experimental configurations, selected CSV results, and scientific visualizations are maintained under version control where appropriate.

Third-party datasets and dependencies remain subject to their respective licenses and usage conditions.

The project aims to improve reproducibility through documented preprocessing pipelines, consistent experimental configurations, and transparent evaluation methods.

## Open Source Vision

Mechanical3D is intended to evolve into an open-source research framework for accessible 3D reconstruction.

The project aims to support:

- Students exploring computer vision and deep learning.
- Researchers investigating Multi-View Stereo.
- Developers working on lightweight reconstruction systems.
- Engineers exploring image-based geometric inspection.
- Educational and reproducible research initiatives.

Future development will prioritize clear documentation, modular architecture, reproducibility, code quality, and community collaboration.

## Contributing

Feedback, technical discussions, bug reports, and research suggestions are welcome.

Potential contribution areas include:

- Multi-view geometry.
- Depth estimation.
- Neural network optimization.
- Dataset preprocessing.
- 3D reconstruction.
- Scientific evaluation.
- Testing and documentation.

Contribution guidelines will be expanded as the project develops.

## Maintainer

**Ahmat Issa Annadif**

Final-year Software Engineering Student

Research interests:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- 3D Reconstruction
- Software Engineering

GitHub: [AhmatIssaAnnadif](https://github.com/AhmatIssaAnnadif)

## Development Status

**Active Research and Development**

Mechanical3D is currently an experimental research project. The dataset preparation pipeline has been implemented, and the initial neural network architecture has been developed.

Model training, reconstruction performance, and geometric accuracy remain subject to further scientific validation.

The project is not yet intended for production or industrial measurement applications.

## License

An open-source license will be selected following a review of academic requirements, third-party dependencies, and dataset usage conditions.

## Acknowledgments

This project builds upon research and publicly available resources from the computer vision, Multi-View Stereo, and open-source communities, including the uCO3D and Skoltech3D datasets.
