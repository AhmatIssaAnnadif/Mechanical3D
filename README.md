# Mechanical3D

Mechanical3D is a research and development project focused on 3D reconstruction of mechanical parts from smartphone images.

## Project Objective

The project aims to reconstruct metric 3D geometry from multi-view smartphone images, estimate dimensional measurement errors, and investigate active next-best-view selection.

## Current Research

- uCO3D dataset exploration and analysis.
- Multi-view camera and geometry diagnostics.
- Depth consistency and visibility evaluation.
- Analysis of selected MOTOR sequences.
- Preparation of scientific datasets and evaluation methods.

## Project Structure

```text
Mechanical3D/
├── src/
├── research/
├── data/                   # Local datasets (not versioned)
├── outputs/
├── experiments/
├── notebooks/
├── models/
├── documentation/
├── uco3d/                  # Independent official repository
├── environment_test.py
├── gpu_test.py
├── requirements.txt
└── .gitignore
```

## Research Environment

- Python 3.11
- PyTorch with CUDA
- OpenCV
- NumPy
- SciPy
- Pandas
- Scikit-learn

## Data Management

Large datasets, virtual environments, and the independent uCO3D repository are excluded from the main Git repository.

Research scripts, CSV results, and selected scientific visualizations are maintained under version control.

## Development Status

The project is currently in its research and scientific validation phase. The SaaS platform architecture and implementation will be developed in later stages.

## License

To be determined.
