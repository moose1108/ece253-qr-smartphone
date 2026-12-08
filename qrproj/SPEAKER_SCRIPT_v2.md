# Speaker script v2 — ECE 253 project update (target 8:00 ± 0:15)

For `ECE253_Project_Update_Team_Smartphone_v2.pdf`. Slides 2 and 7–10 changed; the other slides keep their content. Total ≈ 1,135 words ≈ 8:05 at 140 words/min. Rehearse with a timer.

What changed since v1: every result is now the average of 8 re-scans per image with a 95 % interval over test scenes, ours is compared with each baseline on the same images, and the chained "ours" result (0–2 %) that v1 left out is now on slide 10\.

## Slide 1\. Improving QR Code Recognition under Three Smartphone Camera Artifacts

\[J\] Hi everyone, we're Team Smartphone. we're working on improving QR code recognition when a smartphone photo has one of three common problems: water droplets on lens, motion blur from hands, and low light.

## Slide 2\. Can classical filters make a degraded QR photo scan correctly?

\[J\] Our question is practical: can simple image processing make a degraded QR code scan correctly? Every experiment uses the same pipeline. We start from an image whose QR message we know, apply nothing, one of two classical baselines, or our own modification, and pass the full image to one fixed OpenCV detector with default settings.&nbsp;

Our main metric is exact decode accuracy: a scan only counts if the text matches exactly. One thing we learned is that the detector is unstable near its limit. Shrinking an image by 2% can flip the result. So we now scan every output 8 times, the original plus 7 changes you can't see. And we compare our method with each baseline on the same images, with a 95 %  interval over test scenes, so we can tell a real difference from noise.

## Slide 3\. Water droplets blur only part of the code

The first artifact is a water droplet. Unlike normal blur, it affects only part of the image. Modules inside the droplet merge, and if it sits on a corner finder pattern, the detector may not find the code at all. We compare unsharp masking and Laplacian sharpening. Our modification lets the USM strength vary across the image, based on local detail versus local contrast, so blurred regions are sharpened more. The risks are halos and false edges, and modules that are completely hidden can't be recovered.

## Slide 4\. Camera shake smears every module in one direction

The next one is motion blur. When the phone moves during exposure, every module is smeared in one direction. We model this as convolution with a line-shaped PSF of 9 or 12 pixels — about two module widths. We compare Wiener deconvolution and Richardson–Lucy. Our modification adds mild Gaussian smoothing between RL iterations to reduce ringing. The big issue is that deconvolution needs the PSF. In synthetic data we know it, but for real handheld photos we must estimate it, and a wrong kernel can make things worse — as our results will show.

## Slide 5\. Dim light leaves only a few gray levels for the pattern

\[J\] Next is low illumination. We multiply the scene by an illumination mask, then add sensor noise, 8-bit quantization and JPEG compression. At our darkest settings a white module is only about 4 to 7 gray levels above black. We use four masks: global darkness, a gradient, a lamp somewhere else in the frame, and a half shadow across the code, like the one shown here. The issues are that noise grows when we brighten, and one global curve can over-expose parts that are already lit. We compare gamma correction and CLAHE. Our change blends CLAHE with the input, weighted by local brightness, so dark regions are enhanced more than bright ones.

## Slide 6\. Synthetic scenes now, 60 real phone photos next

For now, all results come from synthetic scenes. We placed a printed-style QR code with a known message on twelve BSDS500 photos: 4 scenes for development, 8 for testing. Every degraded image is saved with its parameters and random seed, so the set can be regenerated exactly — 336 images in total. Next, we collect the real dataset from our proposal: 12 printed scenes, 4 per member, each photographed clean, with droplets, with motion, in low light, and with all three — 60 photos. Labels, capture protocol and metadata sheet are ready.

## Slide 7\. Sharpening rescues most droplet-blurred codes

Here are the droplet results on 64 test images. Without processing, 64 percent decode. All three sharpening methods bring this to 91 or 92 percent, and the error bars show that gain is clearly real. Between the methods, though, the differences are tiny. Our local USM is 1.2 points above plain USM and 0.2 below Laplacian, and both intervals include zero. So on this data there is no significant difference yet. The hardest case is a drop on a finder pattern, which still fails about one re-scan in five. And PSNR drops from 27 to about 15: better decoding doesn't mean a better-looking image.

## Slide 8\. Deconvolution works only when the PSF is right

For motion blur, only 11 percent decode without processing. With the true PSF, Wiener reaches 89 percent, and RL and our smoothed RL reach 98 to 99\. In version one, our method looked two images worse than RL. With averaged re-scans the gap is 0.3 points and the interval includes zero, so that was scanner noise, not a real loss. Compared with Wiener, our method is 9 points better, and that difference is significant. On the right, we gave every method a kernel 20 percent too long and 10 degrees off. Everything drops to 11 to 14 percent — no better than doing nothing. So for real photos, estimating the PSF matters more than the choice of algorithm. RL is also about 15 times slower than Wiener.

## Slide 9\. Local contrast beats one global curve in the dark

In low light, 32 percent of the test images decode without processing. Gamma correction reaches 77 percent. CLAHE and our blend both reach 95\. Our method is 18 points better than gamma, a significant difference: one global curve can't fit dark and lit regions at once, and gamma struggles most in the darkest global light. Compared with CLAHE, the difference is 0.2 points — essentially the same codes decode. What our blend changes is the lit part of the image: it stays natural instead of amplifying noise, and SSIM is slightly higher.

## Slide 10\. Chained filters must be tuned together

Finally, images with all 3 artifacts at once. On the left, we chained the baseline methods with their single-artifact settings. Each step alone helps — sharpening alone goes from 54 to 78 percent — but sharpening plus deblurring stack halos and noise, and both full orders fall to about 16 percent. On the right is the full picture. Chaining our three modifications with their single-artifact settings is even worse: 0 to 2 percent, because each one was tuned to be strong on its own. We haven't re-tuned them in the chain yet. When we re-tuned the baseline strengths together on joint development images, both orders reach 85 percent. The difference is half a point, with an interval from minus 5 to plus 6, so the order does not matter here.

## Slide 11\. From synthetic results to real phone photos

Next steps. First, we all capture the 60 real photos, starting with a pilot on the four development scenes, then freezing the setup. Second, I'll pick a small kernel bank on the dev photos and try a simple estimate of blur length and angle. Third, we will improve our modifications, which so far match but don't beat the best baseline, and we'll re-tune them inside the joint chain. Finally, we evaluate everything on real photos and write the report. Thank you