# Detecting Voice-Cloned Scam Calls

Group 30's COSC 4337 project combines audio-spoof detection with transcript-based scam classification in an offline call-triage prototype. It is a research prototype, not a real-time service.

## Results

The final report and the DSI showcase poster are in [`docs/`](docs/): [final report (PDF)](docs/COSC_4337_Group_30_Final_Report.pdf) and [poster (PDF)](docs/poster/DSI_Showcase_Poster.pdf).

[![Showcase poster](docs/poster/poster_preview.png)](docs/poster/DSI_Showcase_Poster.pdf)

| Track | Evaluation data | Model | Result |
|---|---|---|---|
| Audio | ASVspoof 2019 LA eval (71,237 clips) | MFCC + logistic regression | ROC-AUC 0.720, EER 35.0% |
| Audio | ASVspoof 2019 LA eval | wav2vec 2.0 mean + LR | ROC-AUC 0.937, EER 12.9% |
| Audio | ASVspoof 2019 LA eval | wav2vec 2.0 layer 5 mean+SD + LR | ROC-AUC 0.971, EER 8.6% |
| Audio, external | In-the-Wild (31,779 clips, no tuning) | layer 5 / MFCC | EER 25.8% / 50.3% |
| Audio, noise | ASVspoof eval at 20, 10, 5, 0 dB SNR | layer 5 | EER 16.9%, 27.1%, 35.2%, 40.9% |
| Text | 192 synthetic validation dialogues | TF-IDF LR and frozen MiniLM | F1 1.00 for both; MiniLM 0.939 with only the first 25% of turns |
| Fusion | 384 constructed validation pairs | fixed product rule | ROC-AUC 0.998 (95% CI 0.994–1.000), PR-AUC 0.993 |

The audio and text come from separate datasets, so the fusion numbers come from built pairs and not from real calls. The held-out text test and the challenge set are still unfinished. The report covers these limits in detail.

## Setup

Install [uv](https://docs.astral.sh/uv/) and Python 3.12. From the repository root, create the environment outside any cloud-synced folder, then install the exact versions in `uv.lock`.

Linux and WSL:

```bash
mkdir -p "$HOME/.venvs"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/data-science-2-group-project"
export HF_HOME="$HOME/.cache/huggingface"
uv sync --locked
```

Windows x64 PowerShell:

```powershell
New-Item -ItemType Directory -Force "$HOME\.venvs" | Out-Null
$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\data-science-2-group-project"
$env:HF_HOME = "$env:LOCALAPPDATA\huggingface"
uv sync --locked
```

Set `UV_PROJECT_ENVIRONMENT` and `HF_HOME` again in each new terminal session. The project-local `pyproject.toml` and `uv.lock` define the same dependencies for every teammate; each machine keeps its environment and downloaded model cache locally.

Copy `.env.example` to `.env` in the repository root and set paths to datasets available on that machine. `.env` and dataset contents are ignored by Git. Do not commit local paths, dataset files, credentials, or model caches.

Start Jupyter from the repository root with `uv run jupyter lab`, then open `notebooks/project_setup.ipynb` to check the local dataset paths and the device (CUDA GPU or CPU).

Notebooks also run on Google Colab, including a VS Code Colab kernel. Clone the repo in the runtime and `%cd` into it, then set dataset paths with `os.environ` (for example, a mounted Drive folder) instead of `.env`. Audio embeddings use CUDA when it is available and the CPU otherwise. The frozen MiniLM text run needs a CUDA GPU, either local or on Colab.

## Team ownership

Each person works on their own branch and changes files in their assigned area. Create a pull request into `main` when a track is ready to integrate.

| Owner | Owns | Work |
| --- | --- | --- |
| Justin Kondratenko | `src/audio/`, `notebooks/audio/`, shared setup files | Audio preprocessing and embeddings, MFCC and wav2vec 2.0 spoof baselines, audio benchmarks, shared environment |
| Joshua Eworo | `src/text/`, `notebooks/text/`, `outputs/text/` | Text audit and splits, TF-IDF and frozen MiniLM baselines, diagnostics, challenge set, shared text score exports |
| Hugo Santos | `src/fusion/`, `notebooks/fusion/`, `src/metrics.py` | Pair construction and leakage checks, fusion models, robustness, shared evaluation and failure analysis |

Keep shared setup changes in Justin's branch and coordinate any changes that cross track folders before editing. `src/datasets.py` is the shared `.env` path helper.

## Integration contract

- Audio and text tracks each export a score table with a stable sample ID, `split`, `label`, and model `score`.
- Use `train`, `validation`, and `test` as the shared split names. Map ASVspoof 2019 LA's official train/dev/evaluation splits without changing their membership. Preserve the scam-dialogue 1,280/320 train/test split; draw validation data only from its training split.
- Pairing tables identify both source IDs and their split. Split source pools before pairing; no audio clip or dialogue may appear in multiple splits.
- Train the learned fusion model on out-of-fold component scores. Keep external datasets for evaluation only; do not tune models or thresholds on them.
- Keep downloaded data and generated artifacts out of Git. Record preprocessing, seeds, metrics, model settings, and limitations with the experiment results.

## Datasets and experiment sequence

- **ASVspoof 2019 LA**: official train/dev/evaluation splits and labels; use its evaluation split for final in-domain audio evaluation.
- **BothBosu/scam-dialogue**: 1,600 labeled synthetic English phone dialogues; preserve its provided train/test split.
- **In-the-Wild**: external audio test only; do not train or tune on it.
- **ASVspoof 2021 LA**: optional external test for telephony/channel effects.

Obtain datasets from approved sources and follow each dataset's license and access rules. See `src/datasets.py` for path configuration.

1. Confirm dataset access, directory layouts, and labels.
2. Establish separate audio-spoof and scam-text baselines.
3. Evaluate both tracks separately before score-level fusion.
4. Compare clean and degraded audio, including the untrimmed-audio ablation.
5. Run robustness and external tests without retraining or tuning on external data.

Keep experiments flat and readable. Do not infer caller identity or treat either output as proof of fraud; report spoof authenticity and scam intent as separate tasks.
