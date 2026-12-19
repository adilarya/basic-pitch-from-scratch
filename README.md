aa6110 Adil Arya  
e4040-2026fall-Project-AAAA-aa6110

# E4040 2026 Fall Project AAAA: Reimplementing Basic Pitch (Polyphonic Note Transcription)

A TensorFlow/Keras reimplementation of **Basic Pitch** ("A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation", Bittner et al., ICASSP 2022, [arXiv:2203.09893](https://arxiv.org/abs/2203.09893)), trained and evaluated on GuitarSet, MAESTRO and Slakh2100.

- **Author:** Adil Arya (aa6110@columbia.edu), group AAAA (solo)
- **Main notebook:** [`main.ipynb`](main.ipynb)
- **Report:** [`E4040.2026Fall.AAAA.report.aa6110.pdf`](E4040.2026Fall.AAAA.report.aa6110.pdf) (repository root)

Everything is written from scratch: the constant-Q transform, harmonic stacking, the model, the data pipeline, note post-processing and evaluation. The reference implementation ([spotify/basic-pitch](https://github.com/spotify/basic-pitch)) was used only as a source of settings and procedure details, and is cited wherever it was followed.

## Key findings

- **Onset loss weighting:** the paper's class-balanced onset loss (0.95 positive / 0.05 negative) makes the onset head over-fire: precision drops in every dataset while recall barely changes. Training with the plain onset loss (the reference repository's default) raises test Fno by +0.20 (GuitarSet), +0.32 (MAESTRO) and +0.26 (Slakh).
- **Ablations reproduce the paper's ordering:** removing harmonic stacking (NMP−H) hurts every metric on every dataset; removing Y_p supervision (NMP−P) stays close to NMP.
- **Released architecture:** the 16-filter contour convolution shown in the paper's Fig. 1, but omitted from the released model, improves results, most clearly on MAESTRO.
- **Extension (temporal self-attention):** a transformer encoder block on the note branch (60,058 parameters vs 27,518) gives no consistent gain: slightly better on Slakh, slightly worse on GuitarSet.

## How to run

1. Use **Python 3.11** and a machine with an NVIDIA GPU (TensorFlow 2.22 with CUDA).
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open **`main.ipynb`** from the repository root and run it top to bottom. It calls every step in order: download → splits → targets → models → training → evaluation → results.

**Long-running steps.** Downloads total about 200 GB; building the Slakh targets takes about 3.5 h; each training run takes about 25–35 min and each evaluation about 70 min (RTX 4070 Laptop GPU). These steps were run as scripts in `tmux`; the notebook cells call the same scripts.

**Committed results.** The six finished runs are committed in `runs/`. The training and evaluation scripts **skip** any run that already exists, so the results cells work immediately from the committed files, without the datasets. To retrain a run, delete its folder in `runs/`.

## Datasets

All three datasets are public and are downloaded with [mirdata](https://github.com/mir-dataset-loaders/mirdata) 1.0.0 into `data/<dataset>/` (ignored by git) by `data_prep/download.py`:

| Dataset | Version | Remotes | Use |
|---|---|---|---|
| GuitarSet | 1.1.0 | `annotations`, `audio_mic` | mic audio, `notes_all`, `multif0` contours |
| MAESTRO | 2.0.0 | all | piano audio + MIDI notes (tracks ≥ 15 min excluded) |
| Slakh2100-redux | 2100-redux | `2100-redux` | individual stems, not mixes (drum stems excluded) |

- **Splits** (`splits/`): GuitarSet is split by player (player 05 = test; 5% of the remaining tracks = validation, seed 42). MAESTRO and Slakh use their official splits (Slakh's `omitted` tracks are dropped). Evaluation on Slakh uses seeded 120-stem subsets (`splits/slakh/eval_validation.txt`, `eval_test.txt`).
- **Targets** (`targets/`, ignored by git): sparse onset (Y_o), note (Y_n) and contour (Y_p) matrices per track, built once by `data_prep/targets.py` on the exact 256-sample hop grid.

## Experiments (`runs/`)

| Run | Variant | Command flags | Trainable params |
|---|---|---|---|
| `nmp_baseline` | NMP with the paper's weighted onset loss | `--weighted_onset_loss` | 27,518 |
| `nmp_unweighted` | **NMP, main model** (plain onset loss) | (none) | 27,518 |
| `nmp_no_contour` | NMP−P (no Y_p supervision) | `--no-supervise_contour` | 38,277 |
| `nmp_no_harmonic` | NMP−H (no harmonic stacking) | `--no-harmonic_stacking` | 19,118 |
| `nmp_released` | released architecture (no 16-filter contour conv) | `--no-contour_conv` | 16,782 (= paper) |
| `nmp_attention` | NMP + temporal self-attention (extension) | `--attention` | 60,058 |

Each run folder contains `config.json` (settings), `history.csv` (per-epoch losses), `results.json` (epochs, best epoch, training time), `best.weights.h5` (weights) and `eval_results.json` (validation τ_n sweep and per-track test scores).

Note: `nmp_baseline` was trained before the `weighted_onset_loss` flag existed, so its `config.json` has no such key; it was trained with the weighted onset loss.

## Directory organization

```
.
├── main.ipynb                  # main notebook: runs every step and shows all results
├── README.md
├── requirements.txt
├── E4040.2026Fall.AAAA.report.aa6110.pdf
├── configs/
│   ├── constants.py            # dataset versions, paths, audio/grid/CQT constants
│   └── train_constants.py      # training, loss, data-sampling, callback and evaluation parameters
├── data_prep/
│   ├── download.py             # download_dataset: mirdata download of the chosen remotes
│   ├── splits.py               # build_split, split_guitarset, carve_validation, check_split, save_split, load_split
│   ├── parse_guitarset.py      # parse_track: GuitarSet audio/notes/contours + checks
│   ├── parse_maestro.py        # parse_track: MAESTRO checks (15-min filter, missing MIDI)
│   ├── parse_slakh.py          # parse_track: Slakh checks (missing files, drums, undecodable audio)
│   └── targets.py              # build_targets, to_dense, save_targets, load_targets, cache_targets
├── pipeline/
│   ├── audio.py                # load_audio_window: read + resample one 2-s window
│   └── tf_dataset.py           # build_track_list, train/val generators, build_train_dataset, build_validation_dataset
├── model/
│   ├── cqt.py                  # build_cqt_kernels, CQT layer, NormalizedLog layer
│   ├── harmonic_stack.py       # HarmonicStacking layer
│   ├── basic_pitch.py          # build_model: NMP and all variants (toggles)
│   ├── attention.py            # PositionalEmbedding, EncoderBlock (extension)
│   └── losses.py               # transcription_bce, weighted_onset_bce, build_losses
├── postprocess/
│   └── notes.py                # infer_onsets, find_onset_peaks, track_note, output_to_notes, notes_to_intervals
├── training/
│   └── train.py                # train: build data/model, fit with callbacks, save run files
├── evaluation/
│   ├── metrics.py              # notes_score (F, Fno), notes_to_frames, frame_accuracy, evaluate_track
│   └── eval_checkpoint.py      # load_checkpoint, predict_track, evaluate_split, tune_frame_threshold, main
├── splits/                     # committed split files (train/validation/test, Slakh eval subsets)
├── runs/                       # committed results and weights of the six runs
└── figures/                    # target visualizations
```

`data/` and `targets/` are created locally and are not in the repository.

## Results (test set, frame threshold tuned on validation)

| Model | GuitarSet Acc / Fno / F | MAESTRO Acc / Fno / F | Slakh Acc / Fno / F |
|---|---|---|---|
| NMP (`nmp_unweighted`) | .718 / .696 / .491 | .390 / .603 / .134 | .473 / .454 / .204 |
| Paper NMP (Table 2) | .70 / .79 / .56 | .38 / .71 / .11 | .44 / .42 / .21 |

All runs, training times and curves are in `main.ipynb` and the report.

## Software

TensorFlow 2.22 (Keras 3.16), mirdata 1.0.0, mir_eval 0.8.2, librosa, soundfile, scipy, numpy, pandas, matplotlib, tqdm. Full versions are in `requirements.txt`.