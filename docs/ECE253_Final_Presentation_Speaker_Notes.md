# ECE 253 Final Presentation — Speaker Notes

**Improving QR Code Recognition under Three Smartphone Camera Artifacts** · Team Smartphone

Target length: 8 minutes (±15 s). Times below are estimates for each slide.

| # | Slide | Speaker | Time |
|---|---|---|---|
| 1 | Improving QR Code Recognition under Three Smartphone Camera Artifacts | Yun-Chen | ~20 s |
| 2 | Can classical filters make a degraded QR photo scan correctly? | Yun-Chen | ~50 s |
| 3 | 336 synthetic images, 60 real photos | Yun-Chen | ~50 s |
| 4 | Droplets: sharpening helps synthetic, not real | Yun-Chen | ~60 s |
| 5 | Motion: deconvolution needs the right PSF | Meng-Chi | ~70 s |
| 6 | Low light: the phone already handles it | Ting-Yu | ~60 s |
| 7 | All three: decode first, restore only on failure | Meng-Chi | ~70 s |
| 8 | Why the synthetic gains did not transfer | Ting-Yu | ~40 s |
| 9 | Restore only what the model really describes | Ting-Yu | ~40 s |
| | **Total** | | **~7 min 40 s** |

Per speaker: Yun-Chen ~180 s · Meng-Chi ~140 s · Ting-Yu ~140 s

---

## Slide 1 — Improving QR Code Recognition under Three Smartphone Camera Artifacts

**Speaker:** Yun-Chen · **Time:** ~20 s

Hi, we are Team Smartphone. Our project asks whether classical image processing can make a degraded QR photo scan correctly. These are real photos we took of one test scene: clean, water droplets on the plastic sleeve, motion blur, low light, and all three at once. I will cover droplets, Meng-Chi motion blur, and Ting-Yu low light.

## Slide 2 — Can classical filters make a degraded QR photo scan correctly?

**Speaker:** Yun-Chen · **Time:** ~50 s

Our pipeline has four steps: take a photo with a known QR message, optionally restore it, decode it with one fixed OpenCV detector, and check whether the text is exactly right. We study three smartphone artifacts: water droplets on the QR’s plastic sleeve, like rain on a menu; motion blur from hand shake; and low light. For each artifact we compare no processing, two classical baselines, and our own modification. The main metric is exact decode accuracy. Because the OpenCV decoder is unstable near its limit, we scan every output eight times with tiny changes and average. We also report failure types, how many codes a method fixes or breaks, and 95% confidence intervals. All parameters were tuned on dev scenes and frozen before testing.

## Slide 3 — 336 synthetic images, 60 real photos

**Speaker:** Yun-Chen · **Time:** ~50 s

We use two datasets. The synthetic one pastes a printed-style QR card on 12 BSDS500 photos and applies each artifact with known parameters: 336 images, 4 dev and 8 test scenes. The real one we collected ourselves: 12 printed QR labels in a transparent sleeve, each photographed with an iPad under five conditions, 60 photos. We used the 4 dev scenes to fix the capture settings and to choose the motion kernels. Then we shot the 8 test scenes blind: one photo per condition on varied backgrounds, and nobody decoded anything until all 40 test photos were taken. One change from our proposal: we could not hold water in front of the lens, so the droplet artifact became water on the QR’s plastic sleeve.

## Slide 4 — Droplets: sharpening helps synthetic, not real

**Speaker:** Yun-Chen · **Time:** ~60 s

Droplets. Our baselines are unsharp masking and Laplacian sharpening; our modification sharpens more where the image is locally blurrier. On synthetic droplet blur, all three sharpeners lift accuracy from 64 to about 92 percent. On our real photos the picture flips: the unprocessed photo already reads 6 of 8 codes. Laplacian keeps that level, but USM and our local USM break codes that the raw photo could read, for example R06 at the bottom, which goes from 8 of 8 re-scans to 1 of 8. Ours is 20 points worse than Laplacian here. The reason is that a real drop acts like a small lens: it bends and displaces modules rather than blurring them, and sharpening cannot move modules back. It only amplifies paper texture and the drop’s edges.

## Slide 5 — Motion: deconvolution needs the right PSF

**Speaker:** Meng-Chi · **Time:** ~70 s

Motion blur. Baselines are Wiener and Richardson–Lucy deconvolution; ours adds a light Gaussian smoothing after every RL iteration to damp ringing. On synthetic data with the true blur kernel, deconvolution is dramatic: 11 percent to 89 for Wiener and about 99 for RL and ours. But the middle panel shows the catch: if the kernel is off by just 20 percent in length and 10 degrees, nothing helps. On real photos we do not know the kernel, so we picked a small bank of line kernels on the dev photos, mainly 13 pixels vertical, and shared it across all methods. The result looks like the middle panel: Wiener rescues R12, shown below, but breaks another, so it ties with no processing. RL and ours over-deconvolve. Our smoothing does help over plain RL, by 11 points with a confidence interval above zero, but it is still below doing nothing. RL is also slow, about 11 seconds per photo.

## Slide 6 — Low light: the phone already handles it

**Speaker:** Ting-Yu · **Time:** ~60 s

Low light. Baselines are gamma correction and CLAHE; ours blends CLAHE in strongly only where the image is dark, so lit areas stay natural. On synthetic darkness, accuracy goes from 32 percent to 77 with gamma and 95 with CLAHE and ours. On our real photos, every low-light photo decoded even without processing, although the white of the QR code was only 12 to 18 gray levels out of 255. This is the darkest one, brightened here only so you can see it. Most likely the phone’s own processing keeps noise low, and OpenCV binarizes relative to local contrast, so darkness alone is not the problem. All methods kept 97 to 100 percent, so none hurts, but this test set could not separate them. The synthetic case, with only 4 to 7 gray levels plus sensor noise, is where they differ.

## Slide 7 — All three: decode first, restore only on failure

**Speaker:** Meng-Chi · **Time:** ~70 s

With all three artifacts, we chain the three steps in two orders, P1 and P2. Using each method’s single-artifact settings, the chain collapses, because sharpening and deconvolution stack halos and noise. Re-tuning the strengths together on joint dev images fixes this on synthetic data: 85 percent for the baselines and up to 89 for our modified chain. On real photos, though, no chain beats the unprocessed photo, which reads 52 percent. So what is the best method when all artifacts are present? On real photos: decode the photo first, and only if the decoder fails, run the re-tuned P2 chain. Because no method ever produced a wrong message, this fallback can only add decodes: it reads R04, shown below, taking us from 4 to 5 of 8. The same rule with Wiener lifts real motion blur from 5 to 6 of 8. We worked out this fallback after the test run, so treat it as an analysis rather than a pre-registered result.

## Slide 8 — Why the synthetic gains did not transfer

**Speaker:** Ting-Yu · **Time:** ~40 s

Why did the large synthetic gains not carry over? For droplets, our model was local blur, but a real drop is a tiny lens that displaces modules, which sharpening cannot undo. For motion, the true kernel is unknown; our kernel came from the one recoverable dev photo, and most test blur was milder, so deconvolution over-corrects, exactly what our wrong-PSF test predicted. For low light, the phone’s own processing already does most of the work. We also checked 152 public photos from the BoofCV QR benchmark: the same filters lowered decoding there too, and only our CLAHE blend left it about unchanged, because it hardly changes well-exposed regions.

## Slide 9 — Restore only what the model really describes

**Speaker:** Ting-Yu · **Time:** ~40 s

To conclude. One: when the degradation model matches, classical filters work very well. Two: on real phone photos, OpenCV already reads most of our artifacts, and filters tuned on synthetic models rarely help and often hurt. Three: of our modifications, smoothed RL beats plain RL on real photos, and the CLAHE blend never hurt our photos and was the only filter that stayed neutral on the public BoofCV photos, while local USM gave no gain. Four: the practical system is to decode first and use restoration only as a fallback, which can never hurt. Future work is to estimate the blur kernel from the photo itself, model droplet refraction, and test more phones. Thank you.
