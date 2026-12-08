# Real-photo capture protocol (12 scenes × 5 conditions = 60 photos)

Each member photographs **4 scenes** (labels in `qr_labels_R01-R12.pdf`, one page per member).
Every scene is shot under all **5 conditions** in the same session, same printed code, same background.

| Condition  | Setup |
|------------|-------|
| `clean`    | Dry transparent sheet in front of the lens, phone steady, normal room light |
| `spatial`  | 2–4 water drops on the transparent sheet (never on the phone). Steady phone, normal light. Vary drop position: over the code centre / over a corner finder / beside the code |
| `motion`   | Dry sheet, normal light, small deliberate hand movement while pressing the shutter |
| `lowlight` | Dry sheet, steady phone (lean on a book), room lights dimmed / one lamp far away |
| `joint`    | Wet sheet + dim light + small hand movement together |

## Before you start (pilot, dev scenes R01, R02, R05, R09 only)
1. Print the labels at **100 % scale**. Each code is 6 cm wide including the white margin.
2. Distance: the code should fill roughly **1/4–1/3 of the frame width**. Keep this the same for all five photos of a scene.
3. Check that the `clean` photo scans with `python scripts/evaluate_real.py --check-clean`.
4. Tune the strength of each artifact on the dev scenes so that **some, but not all** raw photos fail. Then freeze the procedure.
5. For the 8 test scenes, use the frozen procedure and **do not look at decode results** before all photos are taken.

## Camera settings
* Same camera app for everyone if possible. Turn off HDR / "scene optimizer" / auto macro if the phone allows it.
* Record in the CSV which settings could be locked (exposure, focus, ISO) and which could not.
* Do **not** crop. Save the original JPEG (or HEIC → convert to JPEG).

## Files
* Name each photo `R##_<condition>.jpg` (e.g. `R07_motion.jpg`) and put all 60 in `data/real/`.
* Fill in `real_metadata_template.csv` → save as `data/real/metadata.csv`.
* Only retake a photo for an unrelated capture error (code out of frame, wrong label). Never retake because an algorithm failed; write the reason in `notes`.
