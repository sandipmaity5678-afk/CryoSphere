# CryoSphere

**A computational tool for antifreeze protein and peptide activity prediction.**

CryoSphere provides two sequence-based classification pathways for predicting antifreeze activity:

1. **QSAR-SVC** — calculates 22 sequence-derived descriptors and applies the supplied support vector classifier.
2. **RASAR-CatBoost** — calculates the same 22 base descriptors, derives Laplacian-kernel read-across descriptors against the fixed reference set, and applies the supplied CatBoost classifier.

> **Research-use note:** CryoSphere provides computational predictions. Predictions are not experimental confirmation of antifreeze activity and should be interpreted within the model's applicability and validation context.

## Repository contents

- `app.py` — Streamlit user interface and prediction workflows.
- `descriptor_engine.py` and `descriptor_tables.json` — sequence validation and calculation of the 22 base descriptors.
- `qsar_svc_model.joblib` — QSAR-SVC model bundle.
- `rasar_catboost.cbm` — RASAR CatBoost classifier.
- `rasar_reference.pkl` — fixed training reference data used by the RASAR pathway.
- `rasar_scaler.joblib` — RASAR feature scaling information.
- `rasar/` — RASAR calculation modules included with this tool.
- `model_validation.json` and `rasar_validation.json` — validation metadata supplied with the project.
- `CryoSphere_AFP_Banner.png` and `CryoSphere_AFP_Sidebar.png` — interface images.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run CryoSphere

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal, usually `http://localhost:8501`.

## Input sequences

- A single amino-acid sequence can be entered in the application.
- Batch prediction accepts FASTA or Excel input (with a `Sequence` column; a compound identifier column may also be provided).
- The sequence validator accepts the 20 standard amino-acid one-letter codes: `ACDEFGHIKLMNPQRSTVWY`.
- Remove FASTA header text, ambiguous residues, gaps, and stop symbols from sequence fields.

## RASAR reference-set note

The RASAR pathway uses the fixed reference set bundled in `rasar_reference.pkl`. Query sequences are compared against this reference set; they are not appended to it. Do not replace, reorder, or modify the reference data without retraining and revalidating the RASAR model.

The supplied RASAR configuration uses the Laplacian Kernel with `ctc=10` and `gamma=1`. The model feature order and calculation workflow are implemented in `app.py` and the `rasar/` modules.

## Reproducibility and validation

The accompanying validation JSON files document validation information supplied with this release. Refer to those files and the associated research documentation when reporting performance. Do not interpret reported validation metrics as a guarantee of performance on new datasets.

## Citation and licensing

If you use CryoSphere in research, please cite the associated publication or project description when available, and acknowledge the software version used. A project-level open-source license has not been selected in this repository; therefore, public visibility should not be interpreted as an unrestricted license to redistribute or modify the software. Please contact the repository owner for permission until a license is added.
