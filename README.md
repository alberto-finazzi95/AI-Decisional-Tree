# AI Decisional Tree

Python project for loading and checking the CPAISD (Core-Penumbra Acute
Ischemic Stroke Dataset). The current code downloads the dataset, reads its
study summary, separates studies by split, and checks that the corresponding
study folders are present. This repository is a portfolio/demo project and is
not intended for unrestricted reuse.

## License

This project is distributed under a proprietary license. All rights are
reserved by the copyright holder.

No permission is granted to use, copy, modify, distribute, sublicense, sell,
or otherwise exploit this repository or any of its contents without prior
written authorization from the copyright holder.

The repository is public for demonstration and review purposes only. Public
visibility does not imply permission for reuse.

## Dataset

CPAISD contains 112 anonymized non-contrast CT studies of hyperacute ischemic
stroke. The scans include expert annotations of the ischemic core and penumbra.
Kaggle reports the following study and slice counts:

| Split | Studies | Slices |
| --- | ---: | ---: |
| Training (`train`) | 92 | 8,376 |
| Validation (`val`) | 10 | 980 |
| Test (`test`) | 10 | 809 |

The dataset provides raw anonymized DICOM slices, NumPy image and mask files,
and metadata. Study-level metadata includes scanner manufacturer and model,
age, sex, NIHSS, time, and lethality; DICOM demographic/scanner fields are
retained for research. The Kaggle download is approximately 8.6 GB.

- [Dataset on Kaggle](https://www.kaggle.com/datasets/orvile/cpaisd-acute-ischemic-stroke-dataset/data)
- [Dataset DOI](https://doi.org/10.5281/zenodo.10892316)
- Dataset license: [MIT](https://opensource.org/licenses/MIT)

## Recent updates

The project has recently been updated to improve the volume-processing pipeline and make the export path more robust:

- Added the missing Parquet backend dependency (`pyarrow`) so pandas can serialize tabular volume data to `.parquet` files.
- Refactored the volume build pipeline to work with a DataFrame-based representation instead of per-voxel Python objects.
- Optimized valid-voxel extraction with a vectorized NumPy/Numba mask-based approach that keeps only non-empty voxels and adjacent background boundary voxels.
- Vectorized the 3x3x3 neighborhood extraction for the final tabular dataset, reducing Python-level overhead in the hot path.
- Added integer voxel-index columns (`metadata_x`, `metadata_y`, `metadata_z`) to each Parquet record so predictions can be mapped back to voxel positions. These are array indices, not physical coordinates; DICOM spacing/orientation must be applied separately for physical measurements.
- Volume exports are now stored in the project output folders as parquet files, ready for downstream analysis and model training.

## Requirements and setup

Use Python 3.11 or later. From the repository root, install the pinned
dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Documentation

The API documentation is generated with Doxygen from the Python source
docstrings. The documentation workflow builds it on pull requests and publishes
it to [GitHub Pages](https://alberto-finazzi95.github.io/AI-Decisional-Tree/)
when changes are pushed to `main`.

The project uses `kagglehub` to download the dataset. Configure Kaggle access
using the [KaggleHub authentication instructions](https://github.com/Kaggle/kagglehub#authenticate)
before the first download; the download may require network access and Kaggle
credentials. Do not commit credentials to the repository.

## Run

Run the application entry point from the repository root:

```powershell
python .\ai-decisional-tree\__main__.py
```

The entry point initializes the loader, plotter, and analyzer. The data manager
validates the summary and split folders; its loader uses KaggleHub to download
the configured dataset when needed. The pipeline now also creates tabular volume
exports in parquet format for each patient and stores them under the configured
volume folders.

Voxel-segmenter training and GitHub Release publishing can be run locally with
the PowerShell script below. First authenticate the GitHub CLI once with
`gh auth login`. If the Parquet exports have not been generated yet, set
`import data = True`; after their first generation, set it to `False` so later
training runs reuse them. In both cases set `train voxel segmenter = True`.

```powershell
.\.github\scripts\train_and_publish_voxel_segmenter.ps1
```

The script runs the application, verifies that training produced the model and
validation metrics under `file/models/`, then creates a uniquely tagged GitHub
Release and uploads both files. The regular CI workflow continues to run tests
on pushes without retraining. A Release stores versioned files; it does not host
a running prediction service. This classifier predicts labels only for
candidate voxels exported by `VolumeManager`; it does not fill omitted
background voxels or produce physical measurements.

To start training remotely from GitHub Actions without uploading the large
dataset, use the **Train voxel segmenter** workflow. It requires a Windows
self-hosted runner labelled `voxel-data` with Python 3.14. The runner does not
need GitHub CLI; the workflow uses its GitHub token to publish. Register the
runner under **Settings → Actions → Runners** and add the `voxel-data` label.
Under **Settings → Secrets and variables → Actions → Secrets**, add
`VOXEL_PYTHON_PATH` with the full path to the venv's `python.exe` (for this
checkout: `C:\git\AI-Decisional-Tree\.venv\Scripts\python.exe`) and
`VOXEL_DATA_PATH` with the full path to a persistent folder containing
`dataset/summary.csv` and the `train/volumes`, `val/volumes`, and
`test/volumes` Parquets. The runner service account needs read access to the
data and execute access to both the venv and its base Python installation. For
a venv under a user profile, run the runner service under that user account or
install Python for all users and create a service-accessible venv. The workflow
links the input folders into the checkout, reuses the
Parquets and existing venv, then saves the model and metrics in the workspace
and publishes them as a Release.

Training starts when a pull request is merged into `main` or when an operator
selects **Run workflow** in Actions; closing an unmerged pull request does not
train or publish. Both triggers run the full training and Release publishing
pipeline on the self-hosted runner. Keep `import data = False` and
`train voxel segmenter = True` in `config.ini`. The runner must be online and
its service account must be able to read the persistent data folder. Only the
model and metrics leave that machine. Do not publish the Release publicly
unless sharing the trained model is permitted for this dataset.

## Configuration and expected files

The dataset settings are in
[`ai-decisional-tree/config/config.ini`](ai-decisional-tree/config/config.ini).
The default Kaggle dataset identifier is
`orvile/cpaisd-acute-ischemic-stroke-dataset`, and the configured output
directory is `file/`, relative to the application directory.

The loader expects to find `summary.csv` and the split folders under
`<output_path>/dataset/`, with study directories named as listed in the
summary. The summary must include `name` and `part` columns; split values are
`train`, `val`, and `test`. The loader partitions the summary by `part`, checks
each listed study folder, and records its path and immediate subfolders. It
also materializes per-patient tabular volume exports as parquet files when the
volume-building step is executed.

## Citation

If you use CPAISD, cite the dataset:

> Umerenkov, D., Kudin, S., Peksheva, M., & Pavlov, D. (2024). *CPAISD:
> Core-Penumbra Acute Ischemic Stroke Dataset* [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.10892316

The dataset's license applies to the dataset; this repository is separately
under a proprietary license. See [`LICENSE`](LICENSE).

## Disclaimer

This project and dataset are intended for research and educational use. They
are not a clinical diagnostic tool and must not be used as a substitute for
professional medical judgment.
