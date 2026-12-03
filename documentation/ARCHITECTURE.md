# Mechanical3D workspace architecture

## Frozen research layer (Aşama 1)

The historical root Python scripts, `uco3d/`, `research/`, `data/` and `outputs/` retain their original paths. The two releases contain path-bound provenance and hashes. Do not relocate or edit their dependencies in place.

- uCO3D: 3,372 train, 449 validation, 397 test triplets; approximate pseudo-depth supervision.
- Skoltech3D: 2,000 external evaluation triplets, no training or hyperparameter selection.
- Archive: `archive/asama1_20261203/` contains the 1,638 previously moved files and restoration journal.
- Keep the existing `README.md`, release manifests, annotations and acquisition receipts.
- Keep all test depth maps even though they are deliberately excluded from the uCO3D V1 media hash list.

## New software layer (Aşama 2 onward)

`src/mechanical3d/` is the importable package. Add modules only when implemented:

| Module | Responsibility |
|---|---|
| geometry | Camera transforms, plane sweep, fusion |
| data | Adapters around frozen datasets; future capture pipeline |
| models | Shared CNN, cost volume, regularizer, depth decoder |
| training | Losses, optimizer, training and checkpoint logic |
| evaluation | Depth and 3D metrics, baselines |
| measurement | Metric scale and geometric dimension extraction |
| error_prediction | Dimension error estimation |
| nbv | Candidate ranking, subset-safe active acquisition |

`configs/`: experiment parameters. `scripts/`: entry points. `tests/`: automated tests.
`models/`: local trained weights, not model source code. `experiments/`: protocols and summaries.
`outputs/`: local generated results; new runs should use separate run directories, never overwrite V1.

## Design rules

- Model inputs and targets remain separate. Test and external reference data are not training inputs.
- Every new geometry operation needs synthetic tests for pixel conventions and projection, followed by real-data checks.
- Document random seeds, environment, release hashes, configurations, runtime and peak memory.
- Do not claim metric accuracy or industrial readiness before independent physical measurement.
- NBV needs subset-only poses, tracks and depth bounds; the current full-sequence preprocessing is not NBV-safe.
- Preserve existing releases; a future relocation requires an explicitly migrated, separately verified release, not a silent edit.

## Working with the package

From the root in PowerShell:

```powershell
python -B -m unittest discover -s tests -p test_workspace.py
$env:PYTHONPATH = "$PWD\src"
python -B -c "import mechanical3d; print(mechanical3d.__version__)"
```

No model training or package installation is performed by the workspace preparation script.
