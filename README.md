# Improving QR Code Recognition under Three Smartphone Camera Artifacts

ECE 253 Digital Image Processing, UC San Diego, Fall 2026, Team Smartphone:
Yun-Chen Tsai (water droplets), Meng-Chi Tsai (motion blur), Ting-Yu Yu (low illumination).

We test whether classical image processing in front of a fixed OpenCV QR decoder makes a phone read
QR codes degraded by water droplets, motion blur or low light, alone and all together. Methods per
artifact: no processing, two classical baselines, and one modification of our own:

| Artifact | Baseline 1 | Baseline 2 | Ours |
|---|---|---|---|
| Water droplets on the code's sleeve | Unsharp masking | Laplacian sharpening | Local-strength USM |
| Motion blur | Wiener | Richardson–Lucy | Smoothed Richardson–Lucy |
| Low illumination | Gamma | CLAHE | Brightness-aware CLAHE blend |
| All three | chain P1 = L(M(S(y))) | chain P2 = M(S(L(y))) | decode first, restore only on failure |

## Repository layout
```
docs/      final report, final presentation + speaker notes + Q&A, project update, proposal (PDF)
qrproj/    code, data, results and figures (see qrproj/README.md for details)
  qr253/     artifact models, methods, decoder evaluation, re-scan jitter
  scripts/   every experiment, summary and figure script
  data/real/ our 60 iPad photos (12 scenes x 5 conditions) + metadata.csv
  results/   all result tables (CSV / JSON)
  figures/   all figures used in the report and slides
  report/    LaTeX source of the final report (ICASSP template)
  kit/       capture protocol, frozen settings, printable QR labels
```

## Data
* **Real photos (ours):** `qrproj/data/real/`: R01, R02, R05, R09 are development scenes; the other
  eight are blind test scenes. `metadata.csv` records device, settings and every protocol deviation.
* **Synthetic sets:** not stored; `scripts/make_scenes.py`, `make_degraded.py`, `make_mixed.py` and
  `make_stress.py` regenerate them from BSDS500 with fixed seeds (see `qrproj/README.md`).
* **BoofCV QR benchmark V3:** not redistributed (licence not stated). Download `qrcodes_v3.zip` from
  https://boofcv.org/index.php?title=Performance:QrCode and copy the `nominal`, `blurred`,
  `brightness` and `shadows` folders to `qrproj/data/boofcv/`.

## Reproduce
```bash
cd qrproj
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # pins opencv-python 5.0.0.93
source .venv/bin/activate
# then follow the "Reproduce" section of qrproj/README.md
```
OpenCV's QR decoder changes between versions (5.1.0 already flips one decode), so use the pinned
environment to reproduce the exact numbers.
