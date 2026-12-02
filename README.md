# EEG Sleep Staging

Automatic sleep-stage classification (Wake, N1, N2, N3, REM) from a **single EEG channel**, evaluated on people the model has never seen.

Data: the [PhysioNet Sleep-EDF Expanded](https://www.physionet.org/content/sleep-edfx/1.0.0/) sleep-telemetry (ST) study. That is 22 adults, 2 nights each (one after temazepam, one after placebo), 44 nights and 42,691 expert-scored 30-second epochs from the Fpz-Cz channel.

## Results

Leave-one-**person**-out cross-validation: 22 folds, both nights of the test person held out, fixed hyperparameters, no tuning on test data.

| Task | Accuracy | Cohen's κ | Macro-F1 | Majority-class baseline |
|---|---|---|---|---|
| 5-stage sleep staging | **72.8%** | **0.62** (per person 0.61 ± 0.12) | 0.68 | 46.5% |
| REM vs. non-REM | **90.9%** | **0.71** | 0.86 | 80.4% |

Model: LightGBM on 4 spectral bandpowers (δ, θ, α, β) plus engineered features. No deep learning and no extra channels.

![Feature ablation](results/ablation_kappa.png)

**What moved the needle.** Context from neighbouring epochs was the largest single gain (+9 points accuracy, +0.12 κ). Human scorers do the same thing: they read a 30-second page in light of the pages around it. Per-night normalisation helps because absolute EEG power differs a lot between people.

![Hypnogram: expert vs model](results/hypnogram.png)

The model gets the overall shape of the night right on a person it never trained on. It flickers between stages where an expert's scoring is smooth, which is the clearest next improvement (see roadmap).

![Confusion matrix](results/confusion_matrix.png)

N1 is the hardest stage (45% recall). It is also where human scorers agree least.

## Evaluation audit

An earlier version of this project reported higher, single-subject numbers. Re-auditing the pipeline turned up five problems, all fixed in `scripts/evaluate_loso.py`:

1. **Same person in train and test.** IDs like `7011` and `7012` are two nights of *one* person. "Leave-one-subject-out" was really leave-one-night-out. Folds are now grouped by person.
2. **A feature derived from the labels.** `cycle` (sleep-cycle index) was computed from the expert hypnogram. It is kept only as a labelled ablation (grey bar above) to show its effect, which was about +1 point for tree models.
3. **Tuning on the test person (LSTM path).** The LSTM's Optuna objective and its REM decision threshold were optimised on the held-out subject. Its inputs were also unscaled raw power (~1e-12), so the LSTM most likely learned from the time and `cycle` columns rather than the EEG. Its REM scores sat near the majority-class baseline. The LightGBM path tuned on training data only. Hyperparameters are now fixed.
4. **One fold.** Most logged results came from a single held-out recording. All 22 people are now evaluated.
5. **Zero-power epochs blanked four whole nights.** 14 Wake epochs (nights 7051, 7052, 7151, 7172) have exactly zero power in every band. `log10(0) = -inf` made the per-night standard deviation NaN, so every normalised and context feature was missing for those four nights; LightGBM ran without complaint. These epochs are now treated as missing values (they stay in the evaluation with their labels), and the script checks for infinite or mostly-missing features. This raised 5-stage κ from 0.59 to 0.62 and REM κ from 0.67 to 0.71; person 705's κ went from 0.51 to 0.79.

The historical logs in `logs/`, `tuned_params/` and `sleep_wave/reports/` predate this audit and use the old protocol.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/evaluate_loso.py      # a few minutes on a laptop CPU, writes results/
```

`data/eeg_hypno.csv` holds the per-epoch bandpowers (Welch PSD, Fpz-Cz) and the expert labels. Raw EDFs are not included: download them from PhysioNet into `data/sleep_waves/`. The EDF-to-features extraction currently lives in `Tutorials/wave_analysis.ipynb`.

## Repository

```
scripts/evaluate_loso.py     honest evaluation + figures (start here)
sleep_wave/features/         feature registry and builders
sleep_wave/experiments/      feature-by-feature LOSO experiment runner (CLI)
sleep_wave/stream/           real-time simulator: streams an EDF epoch by epoch into a live predictor
src/models/                  bidirectional LSTM (seq2seq), LOSO training loop
src/tune.py                  Optuna search over LSTM / tree hyperparameters
Tutorials/                   exploratory notebooks: EDF processing, cycle segmentation, HMM smoothing
results/                     outputs of evaluate_loso.py
```

## Roadmap

- **More signal:** sigma band (11–16 Hz, spindles → N2) and the EOG channel (eye movements → REM). Both are already in the EDFs.
- **Sequence smoothing:** HMM / Viterbi over class probabilities, or a sequence model on per-night-normalised features, to remove the stage flicker.
- **Drug-condition generalisation:** does a model trained on placebo nights hold up on temazepam nights, and what does the drug change in sleep architecture?
- **Scale up:** the Sleep-EDF cassette study (78 subjects) and a comparison with published deep-learning baselines.

## Data and citation

Sleep-EDF Expanded is distributed under the Open Data Commons Attribution License v1.0. `data/eeg_hypno.csv` is a derived feature table.

- B. Kemp, A.H. Zwinderman, B. Tuk, H.A.C. Kamphuisen, J.J.L. Oberyé. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE-BME 47(9):1185–1194 (2000).
- Sleep-EDF Database Expanded, PhysioNet. doi:[10.13026/C2X676](https://doi.org/10.13026/C2X676)

Code: MIT, see [LICENSE](LICENSE).
