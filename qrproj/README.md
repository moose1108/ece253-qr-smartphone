# ECE 253 — Improving QR Code Recognition under Three Smartphone Camera Artifacts

Yun-Chen Tsai (droplet / spatial blur) · Meng-Chi Tsai (motion blur) · Ting-Yu Yu (low illumination)

Status: **final (Dec 2026)**. Synthetic, stress-test, real-photo (60 iPad photos) and BoofCV experiments are complete.
Final report: `report/final_report.tex` (PDF in `../docs/`).

## Layout
```
qr253/data.py          QR scene synthesis + artifact models S(.), k_{L,θ}, ℓ(u,v), sensor noise/JPEG
qr253/methods.py       6 baselines + 3 modifications + joint pipelines P1/P2 (all on luminance Y)
qr253/evaluate.py      fixed OpenCV QRCodeDetector, outcome labels, PSNR/SSIM, timing
scripts/make_scenes.py       12 clean scenes on BSDS500 backgrounds (S01–S04 dev, S05–S12 test)
scripts/make_degraded.py     all degraded inputs + data/synthetic/manifest.csv (params + seeds)
scripts/run_experiments.py   grid-search on dev -> results/params.json; test -> results/test_runs.csv
scripts/summarize.py         results/summary.csv (accuracy, detection, fixed/broken, PSNR, SSIM, time)
scripts/joint_diagnose.py    which step breaks the joint pipeline
scripts/joint_retune.py      re-tune strengths on joint dev images, evaluate on joint test
scripts/make_figures.py      figures/*.png used in the slides
scripts/make_qr_sheet.py     kit/qr_labels_R01-R12.pdf + kit/real_metadata_template.csv
scripts/evaluate_real.py     run everything on the real photos (data/real/) with frozen params
scripts/joint_retune_modified.py  re-tune our modified joint chain on joint dev images (like joint_retune.py)
kit/CAPTURE_PROTOCOL.md      how to shoot the 60 real photos
kit/CAPTURE_GUIDE_zh.md      detailed capture guide (Chinese)
kit/FROZEN_SETTINGS.md       capture settings frozen after the dev pilot (use for the 8 test scenes)
scripts/evaluate_boofcv.py   external real photos: BoofCV QR benchmark V3 (data/boofcv/), frozen params
scripts/summarize_real.py    real-photo summary + paired bootstrap differences
scripts/make_final_figures.py     figures/final_*.png used in the final report and slides
qr253/jitter.py              8 imperceptible re-scans per output (re-scan accuracy)
scripts/noise_floor.py       decoder instability of unprocessed images (synthetic / BoofCV)
scripts/evaluate_jitter_synthetic.py  re-scan accuracy on the synthetic test set
scripts/make_mixed.py        mixed-severity synthetic set (data/synthetic_mixed)
scripts/make_stress.py       stress-test synthetic set (data/synthetic_stress)
scripts/run_mixed.py         tune on dev, evaluate on test for the mixed / stress sets
scripts/make_report_extras.py     figures/final_artifact_closeups.png, figures/final_stress.png
data/real/                   60 iPad photos (R01-R12 x 5 conditions) + metadata.csv
data/real_unused/            extra shots excluded by the capture rule
report/                      final report (ICASSP template, spconf.sty)
```

## External real photos (BoofCV QR benchmark V3)
`data/boofcv/` holds four categories copied from `qrcodes_v3.zip`
(https://boofcv.org/notwiki/regression/fiducial/qrcodes_v3.zip, see
https://boofcv.org/index.php?title=Performance:QrCode): nominal (65 images), blurred (45),
brightness (28), shadows (14). Cite: P. Abeles, "Study of QR Code Scanning Performance in
Different Environments. V3". The dataset licence is not stated on that page.

Labels are four corners per QR code only (no decoded text). `evaluate_boofcv.py` therefore reports
detection (overlap > 10 % of the labelled area, BoofCV's rule) and non-empty decodes. To get exact
decode accuracy, run with `--make-template`, check each QR's text by hand, and save
`data/boofcv/messages.csv` with `verified=1`.
```bash
python scripts/evaluate_boofcv.py --make-template            # -> results/boofcv_summary.csv
python scripts/evaluate_boofcv.py --categories blurred --motion-psf 9,0   # adds Wiener/RL with one fixed PSF
```

## Reproduce
Use the pinned environment: the synthetic results were produced with OpenCV **5.0.0**, and OpenCV 5.1.0
already changes one of the 752 fast-method test decodes.
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # opencv-python==5.0.0.93
source .venv/bin/activate
git clone --depth 1 https://github.com/BIDS/BSDS500.git /tmp/BSDS500
python scripts/make_scenes.py /tmp/BSDS500/BSDS500/data/images/test
python scripts/make_degraded.py
python scripts/run_experiments.py      # ~8 min on a laptop CPU
python scripts/summarize.py
python scripts/joint_diagnose.py
python scripts/joint_retune.py
python scripts/joint_retune_modified.py   # same re-tuning for our modified chain
python scripts/make_figures.py
python scripts/evaluate_jitter_synthetic.py   # re-scan accuracy on the synthetic test set
python scripts/noise_floor.py synthetic

# stress tests (mixed severity + targeted stress), each tuned on its own dev scenes
python scripts/make_mixed.py && python scripts/make_stress.py
python scripts/run_mixed.py --data synthetic_mixed  --out mixed_cv5
python scripts/run_mixed.py --data synthetic_stress --out stress_cv5 --wide-grid

# real photos (data/real/, included in the repo); frozen synthetic params, kernel bank from dev photos
python scripts/evaluate_real.py               # -> results/real_runs.csv, results/real_outputs/
python scripts/summarize_real.py              # -> results/real_summary.csv, results/real_paired.csv
python scripts/make_final_figures.py
python scripts/make_report_extras.py

# report (ICASSP template); any LaTeX engine, e.g. Tectonic
cd report && tectonic final_report.tex
```

## Synthetic test results (8 held-out scenes, parameters chosen on 4 dev scenes)
| Artifact (test images) | Unprocessed | Baseline 1 | Baseline 2 | Ours |
|---|---|---|---|---|
| Droplet blur (64) | 41 (64%) | USM 57 (89%) | Laplacian 58 (91%) | Local USM 58 (91%) |
| Motion, true PSF (48) | 7 (15%) | Wiener 43 (90%) | RL 48 (100%) | Smoothed RL 46 (96%) |
| Motion, PSF +20 % / +10° (48) | 7 (15%) | Wiener 7 (15%) | RL 5 (10%) | Smoothed RL 5 (10%) |
| Low light (64) | 20 (31%) | Gamma 47 (73%) | CLAHE 62 (97%) | CLAHE blend 62 (97%) |

Joint (48): unprocessed 25 (52%); P1/P2 with per-artifact parameters 5/5 (10%);
P1/P2 with strengths re-tuned on joint dev images 42 (88%) / 39 (81%).
Our modified chain (Local USM -> Smoothed RL -> CLAHE blend), re-tuned the same way (45-setting grid,
chosen alpha_max 0.5, n_iter 10, clip 2): 40 (83%) / 41 (85%).

Notes: OpenCV 5.0.0 `cv2.QRCodeDetector` with default settings; full image passed (no crop).
QR version 2, ECC level M, 5 px/module. One BSDS background failed the clean-decode acceptance check
and was replaced; two people photos were excluded for presentation reasons.
