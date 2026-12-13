# When Is Calibration Measurable? — code and results

Code, result tables and manuscript generators for *"When Is Calibration
Measurable? A Sample-Size–Controlled Study of Confidence Reliability in 3D
Skeleton Action Recognition"* (Naishadh Vytla, Kiran Kumar Eepuri, R. Sekhar, Pardhu Thottempudi and Avishek Chakraborty).

The study asks when the expected calibration error (ECE) of a skeleton
action-recognition model can be told apart from estimator bias. It tests every
experiment against consistency resampling with the predictions held fixed (a
null model matched to the experiment's own confidences), extends that null to
experiments that share test clips and subjects, measures the power of the
test under controlled miscalibration, runs a fixed-test-set training-size
ladder on NTU RGB+D 60, compares three graph-layer variants (ST-GCN, 2s-AGCN,
CTR-GCN) on one shared trunk with seeds as the units and a pre-specified
replication, locates the source of the 2s-AGCN gap with graph ablations, and compares calibration methods on binning-free proper scores
and against each method's own floor.

Release `v1.0.0` is the version that corresponds to the published article
(IEEE Access, manuscript Access-2026-61842). Its final revision added a
subject-dependent null with exactly calibrated marginals (a Gaussian copula),
the estimation of the within-subject dependence with subject-bootstrap
intervals, the level of the complete procedure under five dependence
structures, a calibration-set-size analysis of post-hoc scaling and the
saved small-dataset predictions (Stages 9j and 9k).

## Layout

| Path | What it is |
|---|---|
| `notebook/har3d_final_v9.ipynb` | the whole pipeline as one resumable Colab notebook, as run for the final version (the only file that is executed; modules are written by `%%writefile` cells). Stages 5b, 8c and 9d-9h were added in the first round of the revision; Stages 0p, 8d and 9i (pinned software environment, graph ablations of 2s-AGCN, original seeds retrained in the pinned environment) in the second; Stages 9j and 9k (copula null, dependence estimates, size of the complete procedure, calibration-set size, saved predictions) after acceptance. These two stages train nothing and run on a CPU |
| `notebook/har3d_final_v8.ipynb`, `notebook/har3d_final_v7.ipynb` | the previous versions of the notebook, kept for reference |
| `src/` | the same modules as plain files, for reading: preprocessing and topology gate (`har3d_v2.py`, dataset readers), graph-layer variants and the two graph ablations of 2s-AGCN (`har3d_backbones.py`), ladder and replication training (`har3d_scale.py`), null model and calibration methods (`har3d_calib.py`), dependence-aware nulls, power analysis, estimator sensitivity and seed-level tests (`har3d_review.py`), the subject-dependent copula null with its moment estimator and bootstrap (`har3d_copula.py`), unit-level inference (`har3d_stats.py`), logit store (`store.py`), the test suite of 137 checks (`test_har3d.py`), and the manuscript generators `make_numbers.py`, `make_figures.py`, `make_revision.py` and `make_v9.py` |
| `results/` | everything the paper is computed from: one row per test cell (`metrics.json`), the result tables, the data filter, the ladder protocol, the registered replication and ablation protocols, training logs and the software stack of every session; see `results/README.md` |

## Regenerate every number, table and figure of the paper

```
pip install numpy scipy matplotlib
python src/make_numbers.py  results paper/generated
python src/make_figures.py  results paper/generated paper
python src/make_revision.py results/tables paper/generated paper
python src/make_v9.py       results/tables paper/generated
```

`paper/generated/` then holds `numbers.tex` and the `tab_*.tex` tables that the
manuscript `\input`s, and `paper/` the eight figures. No GPU and no stored
predictions are needed.

## Re-run the pipeline

Open `notebook/har3d_final_v9.ipynb` in Google Colab, put the raw datasets in
`MyDrive/har3d/` (layout in the notebook's first cell) and *Run all*; every
stage writes a sentinel and is skipped once complete. To run the pipeline from
scratch set `REQUIRE_EXISTING_RUN = False` in Stage 0 (the default continues a
finished run and refuses to start an empty one). Training needs a GPU
(the reported runs used one NVIDIA RTX PRO 6000 Blackwell GPU; the revision
runs share the pinned software stack in `results/replication_env.json`, which
Stage 0p restores if Colab has changed it); evaluation,
statistics and figures run on a CPU runtime. Stage 10 writes the manuscript's
numbers, tables and figures to `results/paper/`.

## Data

The four datasets are public and are not redistributed here: MSR-Action3D and
MSR-DailyActivity3D (Wanqing Li, University of Wollongong), UTKinect-Action3D
(Xia, Chen and Aggarwal, CVPRW 2012) and NTU RGB+D 60 (ROSE Lab, Nanyang
Technological University; access on request). The predictions (logits) of
every small-dataset ST-GCN cell, with the validation sets the post-hoc methods
were fitted on and the label and subject of every clip, are in
`results/predictions_small_stgcn.npz` (format in
`results/predictions_small_stgcn_README.txt`); the NTU RGB+D 60 logits are too
large for the repository and are available from the authors on request.

## Citation

See `CITATION.cff`.
