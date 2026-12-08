# Speaker script — ECE 253 project update (target 8:00 ± 0:15)

Total ≈ 1,100 words ≈ 7:50 at 140 words/min. Rehearse with a timer.

## Slide 1. Improving QR Code Recognition under Three Smartphone Camera Artifacts

[Yun-Chen · about 15 seconds]
Hi everyone, we’re Team [Team name]. I’m Yun-Chen, and together with Meng-Chi and Ting-Yu we’re working on improving QR code recognition when a smartphone photo has one of three common problems: water droplets on the lens cover, motion blur from a shaky hand, and low light.

## Slide 2. Can classical filters make a degraded QR photo scan correctly?

[Yun-Chen · about 50 seconds]
Our question is practical: can simple, classical image processing make a degraded QR photo scan correctly?
Every experiment uses the same pipeline. We start from an image whose QR message we know, apply nothing, one of two classical baselines, or our own modification, and pass the full image — no cropping — to one fixed OpenCV detector with default settings.
Our main metric is exact decode accuracy: a scan only counts if the text matches exactly. To understand failures, we also record whether the code was detected, the type of failure, and how many codes each method fixed or broke. On synthetic images we add PSNR, SSIM and CPU time. Parameters are tuned on development scenes and frozen before testing.

## Slide 3. Water droplets blur only part of the code

[Yun-Chen · about 40 seconds]
The first artifact is a water droplet on a clear cover in front of the lens. Unlike normal blur, it affects only part of the image — the mask on the right shows where. Modules inside the droplet merge, and if it sits on a corner finder pattern, the detector may not find the code at all.
We compare unsharp masking and Laplacian sharpening. Our modification lets the USM strength vary across the image, based on local detail versus local contrast, so blurred regions are sharpened more.
The risks are halos and false edges, and modules that are completely hidden can’t be recovered.

## Slide 4. Camera shake smears every module in one direction

[Meng-Chi · about 40 seconds]
I’m Meng-Chi, and I work on motion blur. When the phone moves during exposure, every module is smeared in one direction. We model this as convolution with a line-shaped PSF of 9 or 12 pixels — about two module widths.
We compare Wiener deconvolution and Richardson–Lucy. Our modification adds mild Gaussian smoothing between RL iterations to reduce ringing.
The big issue is that deconvolution needs the PSF. In synthetic data we know it, but for real handheld photos we must estimate it, and a wrong kernel can make things worse — as our results will show.

## Slide 5. Dim light leaves only a few gray levels for the pattern

[Ting-Yu · about 40 seconds]
I’m Ting-Yu, and I work on low illumination. We multiply the scene by an illumination mask, then add sensor noise, 8-bit quantization and JPEG compression. At our darkest settings a white module is only about four to seven gray levels above black. We use four masks: global darkness, a gradient, a lamp somewhere else in the frame, and a half shadow across the code, like the one shown here.
The issues are that noise grows when we brighten, and one global curve can over-expose parts that are already lit.
We compare gamma correction and CLAHE. Our change blends CLAHE with the input, weighted by local brightness, so dark regions are enhanced more than bright ones.

## Slide 6. Synthetic scenes now, 60 real phone photos next

[Meng-Chi · about 40 seconds]
For now, all results come from synthetic scenes. We placed a printed-style QR card with a known message on twelve BSDS500 photos: four scenes for development, eight for testing. Every degraded image is saved with its parameters and random seed, so the set can be regenerated exactly — 336 images in total; the table shows the test counts.
Next, we collect the real dataset from our proposal: twelve printed scenes, four per member, each photographed clean, with droplets, with motion, in low light, and with all three — 60 photos. Labels, capture protocol and metadata sheet are ready.

## Slide 7. Sharpening rescues most droplet-blurred codes

[Yun-Chen · about 50 seconds]
Here are the droplet results on 64 test images. Without processing, 64 percent decode. All three sharpening methods bring this to about 90 percent: each fixes 18 or 19 codes and breaks at most three. In the example, plain USM over-sharpens and loses the code, while Laplacian and our local USM read it.
Overall, our method ties with the Laplacian at 58 out of 64, so no gain yet — tuning chose very strong sharpening, which already handles most cases. A strong droplet on a finder pattern still fails three times out of eight.
Also, PSNR drops from 27 to about 15 dB: better decoding doesn’t mean a better-looking image.

## Slide 8. Deconvolution works only when the PSF is right

[Meng-Chi · about 45 seconds]
For motion blur, only 15 percent decode without processing. With the true PSF, Wiener reaches 90 percent, RL 100, and our smoothed RL 96.
On the right, we deliberately gave every method a kernel 20 percent too long and 10 degrees off. Every method drops to 10 to 15 percent — no better than doing nothing. The example shows this: with the wrong PSF, neither version is even detected.
Our smoothing raised SSIM but not decoding, and RL is about 15 times slower than Wiener. So for real photos, estimating the PSF matters more than the choice of algorithm.

## Slide 9. Local contrast beats one global curve in the dark

[Ting-Yu · about 45 seconds]
In low light, only 31 percent of the test images decode without processing. Gamma correction helps, up to 73 percent, but it struggles with half shadows and the darkest global lighting, because one curve can’t fit lit and dark regions at the same time.
CLAHE reaches 97 percent, 62 out of 64. Our blend decodes exactly the same images as CLAHE, so there’s no accuracy gain yet. But as the example shows, it leaves the lit part of the image natural instead of amplifying noise there, and its SSIM is slightly higher.
The two remaining failures are one fully dark scene and one where the only lamp lights another part of the frame.

## Slide 10. Chained filters must be tuned together

[Ting-Yu · about 55 seconds]
Finally, images with all three artifacts at once. We first chained the three single-artifact methods, with their tuned settings, in the two orders from our proposal. Surprisingly, both pipelines dropped accuracy from 52 percent to about 10 percent.
The left chart shows why. Each step alone helps — sharpening alone goes from 25 to 37 out of 48 — but sharpening plus deblurring stack their halos and noise, and fall to about 10. So settings tuned for one artifact don’t transfer to the joint case.
When we re-tuned the three strengths together on the joint development images, using the same settings for both orders, P1 reached 88 percent and P2 81 percent. The difference between the two orders is only three images, so we can’t claim one order is better yet.

## Slide 11. From synthetic results to real phone photos

[Meng-Chi · about 30 seconds]
Next steps. First, we all capture the 60 real photos, starting with a pilot on the four development scenes, then freezing the setup. Second, I’ll pick a small kernel bank on the dev photos and try a simple estimate of blur length and angle. Third, Yun-Chen and Ting-Yu will improve our modifications, which so far match but don’t beat the best baseline. Finally, we evaluate everything on real photos and write the report. Thank you — happy to take questions.
