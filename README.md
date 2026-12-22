# CryoSphere

**A computational tool for sequence-based antifreeze protein and peptide activity prediction.**

CryoSphere is a research-oriented application for screening protein and peptide sequences for predicted antifreeze activity. It provides two prediction pathways: a descriptor-based QSAR model and a read-across-based RASAR model.

> **Research-use notice:** CryoSphere generates computational predictions; these predictions are not experimental confirmation of antifreeze activity. Interpret results in the context of the model's applicability domain, validation design, and the biological evidence available for each sequence.

## Features

- Predict the activity of an individual peptide or protein sequence.
- Screen multiple sequences using FASTA or Excel input.
- Choose between QSAR-SVC and RASAR-CatBoost prediction pathways.
- Export batch predictions and calculated descriptors to an Excel report.
- Validate sequence input using the 20 standard amino-acid one-letter codes.

## Prediction pathways

### QSAR-SVC

The QSAR pathway calculates 22 sequence-derived descriptors and applies the bundled Support Vector Classifier (SVC) model.

### RASAR-CatBoost

The RASAR pathway calculates the same 22 base descriptors, derives 12 read-across descriptors using the bundled reference set and the Laplacian Kernel, and applies the bundled CatBoost classifier. The supplied configuration uses `ctc = 10` and `gamma = 1`.

The RASAR reference set is fixed for this model release. Query sequences are compared with the bundled reference set; they are not added to it. Do not modify the reference data, feature order, scaler, or model files independently, as this can invalidate predictions.

## Repository contents

| File or directory | Purpose |
|---|---|
| `app.py` | Streamlit application and prediction workflows |
| `descriptor_engine.py` | Sequence validation and calculation of 22 base descriptors |
| `descriptor_tables.json` | Descriptor lookup tables used by the descriptor engine |
| `qsar_svc_model.joblib` | Bundled QSAR-SVC model and scaler bundle |
| `rasar_catboost.cbm` | Bundled RASAR CatBoost classifier |
| `rasar_reference.pkl` | Fixed reference data for RASAR calculations |
| `rasar_scaler.joblib` | RASAR feature-scaling information |
| `rasar/` | RASAR descriptor and prediction modules |
| `model_validation.json` | QSAR model validation metadata supplied with this release |
| `rasar_validation.json` | RASAR model validation metadata supplied with this release |
| `requirements.txt` | Python dependencies |
| `CryoSphere_AFP_Banner.png`, `CryoSphere_AFP_Sidebar.png` | Application graphics |

## Requirements

- Python 3.10 or 3.11 recommended
- pip

## Installation

Clone the repository:

```bash
git clone https://github.com/sandipmaity5678-afk/CryoSphere.git
cd CryoSphere
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Input formats

### Individual sequence

Paste a peptide or protein sequence using the standard one-letter amino-acid alphabet.

### Batch screening

Supported input formats:

- FASTA files: `.fasta`, `.fa`, `.faa`, or `.txt`
- Excel workbooks: `.xlsx` with a column named `Sequence`

An optional identifier column can be included in an Excel workbook to retain sequence IDs in the output. The application also reads FASTA record identifiers.

The sequence validator accepts the 20 standard amino-acid one-letter codes:

`ACDEFGHIKLMNPQRSTVWY`

Remove ambiguous residues, gaps, stop symbols, and other unsupported characters before submission. Invalid sequences are flagged during validation.

## Prediction labels and output

The model's encoded classes are:

- `1` — antifreeze-active
- `0` — non-antifreeze

The application displays the predicted activity category. For batch screening, the downloadable Excel report includes the predictions and calculated descriptor information.

## Validation and interpretation

The repository includes `model_validation.json` and `rasar_validation.json`, which record the validation information associated with the bundled models. Consult these files and the corresponding research documentation when reporting model performance. Reported metrics describe the supplied evaluation and should not be treated as a guarantee of performance on unrelated datasets or newly collected sequences.

Predictions should be interpreted cautiously, particularly for sequences that differ substantially from the model's training and reference data. Independent experimental validation is recommended before drawing biological conclusions.

## Reproducibility

For reproducible use, retain the supplied model files, descriptor tables, RASAR reference data, scaler, and software dependencies together. Do not reorder or replace model features or reference data without retraining and revalidating the corresponding model.

## Citation

If you use CryoSphere in a publication, please cite the associated research article or project description when available and report the repository version or commit used. A formal citation can be added here once the associated publication details are finalized.

## License

No project-wide open-source license has currently been selected for CryoSphere. Public availability of this repository does not by itself grant permission to redistribute, modify, or commercially use the software. Please contact the repository owner for permission until a project-level license is added.

The `rasar/LICENSE` file applies to the included RASAR component as stated in that file; it should not be interpreted as a license for the entire CryoSphere repository.

## Contact

For questions about the software, model implementation, or research use, please open a GitHub issue or contact the repository owner through the GitHub profile.

