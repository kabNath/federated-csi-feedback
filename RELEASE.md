# Release dossier — federated-csi-feedback v0.1.0

> Historical release dossier: records the planning state of v0.1.0, not current validation or publication instructions. Do not rerun the tag/publish commands below. See [README.md](README.md), [the technical guide](docs/TECHNICAL_GUIDE.md) and the repository's Releases page for the current state.

**Status: code ready; the headline comparison is marked exploratory.**

| | |
|---|---|
| Version | v0.1.0 |
| Branch | `main` |
| Commit | `b8ffa3f` |
| License | MIT (`LICENSE`) |
| Tests | **31 passed** |

## 1. What is being released

CsiNet autoencoder for CSI feedback compression, trained with FedAvg across
heterogeneous clients. This release adds the IID control the original comparison lacked,
and diagnoses an anomaly in which FedAvg appeared to beat centralised training.

## 2. Code and tests

`fedcsi/` (channel, dataset incl. the pooled IID partition, csinet, federated, cli), `benchmarks/`.

```bash
pip install -r requirements.txt && pytest -q
```

## 3. Results shipped

`docs/comparison.png`, `docs/learning_curves.png`, `results/oracle_diagnosis.json`.

## 4. Documentation

`README.md`, with the confound correction and the oracle diagnosis both stated inline.

## 5. Demonstration

None yet. A reproducible notebook is the next deliverable.

## 6. Installation

```bash
pip install -r requirements.txt
```

## 7. Reproduction

```bash
python -m benchmarks.compare
python -m benchmarks.oracle_diagnosis --seeds 3
```

## 8. Limitations, stated up front

- **The main table is a single seed (42).**
- **The oracle diagnosis is exploratory**: three seeds, and the centralised learning rate
  was selected on the test set, so -3.355 dB is optimistic by an unknown amount. FedAvg
  was not tuned at all, so the comparison is unfair in the other direction.
- Synthetic channel, not 3GPP TDL or a measurement campaign; small model, short training.

## 9. Publication procedure

```bash
git checkout main && pytest -q
git tag -a v0.1.0 -m "federated-csi-feedback v0.1.0"
git push origin main --tags
gh release create v0.1.0 --title "federated-csi-feedback v0.1.0" --notes-file RELEASE.md
```

**Requires explicit authorisation:** PyPI, public Hugging Face assets,
repository visibility changes, paid deployment.

## Release acceptance criteria — language

English is the default language of every public-facing and technical artifact
in this repository: source and comments, docstrings, README, technical
documentation, research reports, experimental protocols, benchmark reports,
tables, figures, notebooks, model cards, interfaces, Hugging Face assets,
commit messages, pull requests, changelogs, release notes, and installation
and deployment guides.

**Gate, run before tagging:**

```bash
python scripts/check_english.py --commits     # must print PASS
```

Audited 2026-12-15: **no French prose found** in any tracked file or in this
branch's commit messages. Git history is not rewritten to change its language.

## 10. Blockers

| item | blocks? |
|---|---|
| Fair hyperparameter selection on an independent validation split | **no** for the tag; yes for any ranking claim |
| Push access | **yes, mechanically** |
