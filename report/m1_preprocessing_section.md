# Milestone 1 — Preprocessing (report text)

Fill in every [__] from results/preprocessing/table_1_1_preprocessing.csv.

## Method

All preprocessing steps were implemented from scratch in NumPy (src/preprocessing.py):
- **Filtering:** mean (3x3, 5x5), Gaussian (sigma = 1, 7x7 kernel) and median (3x3, 5x5) filters. They use our own reflect-padded convolution / sliding-window median.
- **Contrast:** histogram equalisation of the V channel in HSV, so hues are unchanged. Contrast stretching maps the 2nd–98th percentile to 0–255. Both use our own histogram and cumulative-histogram code.
- **Normalisation:** per-image z-score, computed either over all channels together or per channel. The values are clipped to ±2.5 standard deviations and mapped back to 0–255.
- **Resizing:** bilinear resizing to 128x128, 96x96 or 64x64.

The pipeline order is resize → filter → contrast → normalise.

To isolate the effect of each step, the descriptor and the classifier were kept fixed (src/probe.py):
- The descriptor combines an RGB histogram (8 bins per channel), a hue histogram (16 bins) and gradient-orientation histograms on 16x16-pixel cells.
- The classifier is 1-NN with Euclidean distance on features standardised with TRAIN statistics.

Each step was changed one at a time, starting from the baseline (128x128, no other processing). Every stage kept the best setting found so far. All choices were made on VAL accuracy, and TEST was not used.

## Table 1.1 interpretation

The baseline (128x128, resize only) reached a 1-NN VAL accuracy of 8.2% on 37 breeds, where chance is 2.7%. The final configuration is 64x64 + Gaussian filter (sigma = 1) + contrast stretching + per-image z-score. It reached 11.6%, a relative gain of about 42% over the baseline.

- **Resizing.** This had the largest single effect. Accuracy went from 8.2% at 128x128 to [__]% at 96x96 and [__]% at 64x64. A smaller image also means fewer gradient cells: the descriptor fell from 616 to 184 features, and the time per image dropped from [__] to [__] ms. With fewer, coarser features, 1-NN is less affected by small pixel-level differences such as fur texture, pose and background clutter. These differences change a lot between images of the same breed.
- **Filtering.** The Gaussian filter gave the best result in this stage ([__]%, compared with [__]% without a filter). It removes high-frequency noise and JPEG artefacts, which makes the gradient orientations more stable. The mean filter ([__]%) blurs edges more strongly. The median filter ([__]%) keeps edges, but it was slower ([__] ms per image) and did not improve accuracy further.
- **Contrast.** Contrast stretching improved accuracy to [__]%, while histogram equalisation gave [__]%. Stretching corrects global brightness and contrast differences but keeps the shape of the histogram. Equalisation forces a flat histogram, which [lowered / changed] the colour information and amplified background noise.
- **Normalisation.** The per-image z-score over all channels gave the final [11.6]%. It removes the remaining brightness differences between photos. The per-channel version scored [__]%. It also equalises the three colour channels, which removes part of the breed's coat colour.

**Sanity check.** 1-NN was repeated with randomly shuffled TRAIN labels. VAL accuracy fell from 11.5% to 2.9%, close to the 2.7% chance level. This confirms that the features carry breed information and that there is no leakage between TRAIN and VAL.

The chosen configuration (results/preprocessing/final_preprocessing_config.json) is used for all handcrafted descriptors. The absolute accuracy is low because Oxford-IIIT Pet is a fine-grained dataset and the probe descriptor is very simple. The purpose of Table 1.1 is to compare the preprocessing settings with each other, not to reach a high score.
