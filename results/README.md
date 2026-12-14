# What the measurements cover

[Back to the write-up](../README.md) · [Run the notebook](../inference.ipynb) · [Feature definitions](../FEATURES.md)

## How the pattern was found

The first phase search examined 500,001 nonconstant positions, keeping one representative of each conjugate pair. It used JPEG luminance and a separate 3 × 3 median residual. Five-fold selection favoured nine positions under a one-standard-error rule. Four of those nine belonged to the tilted family. The five consecutive tilted sites in the write-up were a follow-up subset from the broader rankings. The blind search did not select five as a universal optimum.

The repeating tile was estimated over all multiples of 14 from −504 to +504 cycles along each axis. The constant term was excluded. Each real channel has 2,664 distinct conjugate pairs. For the illustration, Fourier magnitudes were capped at the 75th percentile within group, channel and frequency. The difference of the two group means was shrunk towards zero where its variance was high. Each displayed channel has its own contrast scale.

## What changed with the coordinates

The two phase maps use the same 441 files, including the same previously size-matched photo controls. The crop map measures a 640 × 640 top-left window. The whole-frame map measures the native grid of each file and displays the central 640 × 640 frequencies. Pixel centres define phase. A single photographic control has no usable colour residual. Display cutoffs are simulated maxima for each group size. They are descriptive. In particular, Stable Diffusion and Meta AI have just 29 and 12 examples.

- [Phase directions and agreement](phase.csv) reports the seven sites in all three Lab channels, including values below the display cutoffs.
- [Crop measurements](spacing.csv) gives the mean of 21 agreement lengths. `top_left_fixed` uses the original cycle counts per crop. `top_left` uses the original spacing. `random` uses that spacing at an unknown origin. All spacing corrections in this illustration use known parent dimensions. These plots were made after Fourteen was frozen.
- [JPEG comparison](jpeg.csv) uses 100 Pro images and a reference from 150 other positives. It measures mean cosine agreement with a fixed reference, which can be negative. The JPEG versions were resized to 1,000 square first. These numbers include both the resizing and encoding steps.

## Fourteen

The filter development sets contained 250 pairs of Pro and FLUX PNGs matched by prompt and 250 pairs of Pro and real-labelled JPEGs. The second filter learned from randomly located crops at two JPEG qualities. During inference both filters propose alignments using the first 11 frequencies. The detector considers one full frame, two centred candidates and six freely located candidates. Further frequencies at ranks 12–120 add supporting or contradictory evidence. Their contributions can be correlated.

Fourteen uses a fixed scoring rule for the whole frame and the two centred candidates. A fitted linear adjustment with 18 inputs changes the scores of the six free candidates. Calibration used 300 separate real-labelled controls. The combined rule flagged three calibration sources. No original dimensions or crop coordinates are supplied to Fourteen. The operating threshold applies after the search, and each image receives one decision.

## The 18 adjustments

The [frequency list](frequencies.csv) gives all 120 coordinates in fitted order. The first 11 propose the crop. Both filters also score the other 109 at that same alignment. The [engine](../detector/_engine.py) combines a fixed filter with a filter that depends on scale and JPEG quality. It normalises for the picture’s background response before adding the evidence from ranks 12–120 in four groups.

For a freely positioned crop only, the engine centres and scales each measurement below, clips it to the range −2.5 to +2.5, multiplies it by its fitted coefficient and adds the result to the score. These inputs overlap. The sign of an individual coefficient can depend on the other inputs.

| Input in the code | What it measures | Coefficient |
|---|---|---:|
| `phase` | Change in agreement after a shared shift of the phase origin. | +0.03089 |
| `scale` | Estimated gain from a small change to the crop dimensions. | +0.03775 |
| `anchor` | Support from (14, +14) and (14, 0) relative to the first 11 waves. | +0.04043 |
| `noise` | Energy just outside the tested peaks, two frequency bins away. | -0.08553 |
| `competing` | Strength of the second peak relative to the average search response. | -0.00459 |
| `variance` | Standard deviation of the search response divided by its mean. | -0.02751 |
| `offpeak` | Expected spread of scores at 64 trial scales chosen independently of the fitted crop. | +0.04526 |
| `colour` | Colour contribution at the first 17 sites excluding the two anchors. | -0.05109 |
| `spread` | Sum of absolute components perpendicular to the expected phase at the first 17 sites. | +0.02330 |
| `regional` | Root mean square of the summed response at nearby frequencies. | +0.01236 |
| `consensus` | Support after scaling each site by its background variation, relative to the first 11. | -0.02229 |
| `transverse` | Signed support at (14, +112), (14, +126) and (14, −112). | -0.05073 |
| `other` | Combined support from ranks 18–32. | +0.02968 |
| `late` | Residual contribution from ranks 33–120. | +0.03559 |
| `axis` | Support at five vertical frequencies with zero cycles across, relative to the first 11. | -0.02703 |
| `tail` | Combined confirmation from all 109 additional frequencies. | +0.01249 |
| `peak` | Magnitude of the strongest of the first 17 responses relative to the first 11. | +0.00711 |
| `negative` | Total size of opposing contributions at the first 17 sites. | +0.06630 |

Each branch has its own calibration. The free-crop margin is put on the same scale as the whole and centred scores before taking the maximum. The notebook prints the common threshold rounded to three decimal places. The decision uses the unrounded value in the [fitted model](../detector/fourteen.npz).

## Reading the notebook

The [notebook](../inference.ipynb) applies the file’s orientation and stretches the entire visible image to 1,000 × 1,000. Fourteen encodes it in memory at JPEG Q85 with 4:2:0 colour sampling. The search uses only those pixels. The winning alignment describes the strongest fit. It cannot establish that someone actually cropped the image.

The first cell scores the original, blurred and regenerated roses. The recorded Google results come from [the case records](case_checks.csv) and are attached only after matching the three file hashes. The second cell accepts a file or a folder.

The [feature guide](../FEATURES.md#reading-the-notebook) explains the spectrum, phase plot, reconstructed repeat and score breakdown. The [coloured map](../FEATURES.md#where-the-score-comes-from) splits the signed frequency response across 100 regions at the selected fit. You can inspect the full sum or a single wave. The crop adjustment and calibration offset are separate from the map.

The [packaging check](verification.json) compared the inference package with stored Q85 outputs for 362 whole-frame inputs and 13 additional Gemini downloads. All 375 scores, decisions and selected routes matched exactly. Two of those 13 downloads appear among the four sample images. This checks the implementation and adds no test pairs.

## Which numbers to compare

The [summary](summary.csv) and [counts by quality](by_quality.csv) use the same frozen Fourteen model in three non-overlapping sets of source files. Each pair contains one Nano Banana Pro image and one negative control. These labels describe provenance. There was no paired experiment where an official watermark alone was switched on and off.

| CSV group | Pairs | Positive and control sources | Whole Q85 / Q60 | Crop Q85 / Q60 |
|---|---:|---|---:|---:|
| primary | 181 | [Nano Banana Pro dataset](https://huggingface.co/datasets/julienlucas/nanobanana-pro-dataset), Pro and real-labelled JPEGs | 0.870 / 0.836 | 0.841 / 0.740 |
| camera | 103 | 60 WebPs, 37 PNGs and 6 JPEGs paired with Canon camera JPEGs | 0.816 / 0.728 | 0.549 / 0.325 |
| low | 53 | Separate smaller Pro and real-labelled JPEGs from the same dataset as the first row | 0.822 / 0.773 | 0.738 / 0.548 |

For the camera pairs the full control was resized to its partner’s dimensions before applying the same crop box. The other sets retained native source sizes until the test transformation. Real-labelled files in the first set were generally smaller than the positives. Encoding history, dimensions and collection can all influence the score.

| CSV view | What was kept before resizing | Tested on |
|---|---|---|
| square | Entire field of view, including rectangular originals | All three sets |
| rectangle | Random position, independent fractions from 50% to 95% of each edge | All three sets |
| centre | Largest centred square | First set only |
| offset | Randomly positioned square with side 82% of the shorter edge | First set only |

Every view was resized to 1,000 × 1,000 and encoded separately at JPEG Q85 and Q60 with 4:2:0 colour sampling. The evaluation scored those bytes directly. Passing an already prepared test JPEG through the notebook would add another encode.

F1 = 2 TP / (2 TP + FP + FN), with Pro as the positive class. Within each set and view, average the two quality-specific F1 values. The overall mean uses just the two views shared by all three sets. Each of the 12 scores has weight 1/12. In the counts below the same original contributes once at each quality in each view. Pooling those counts to compute F1 gives a different statistic.

| View | True positives | False negatives | False positives | True negatives | Mean F1 |
|---|---:|---:|---:|---:|---:|
| Whole | 471 | 203 | 2 | 672 | 0.808 |
| Random rectangle | 349 | 325 | 2 | 672 | 0.624 |

The [181 JPEG pairs](primary_intervals.csv) have F1 estimates and 95% bootstrap intervals for all four views. The [103 camera-matched pairs](transfer.csv) have them for whole frames and random rectangles. The [whole-frame table](whole_frames.csv) gives counts and F1 at each JPEG quality for all three sets.

The [phone check](camera.csv) is a separate negative-only experiment. Eight of 592 files triggered, representing seven of 148 phone photos. It has no positives from which to estimate recall. Fourteen additional unpaired Canon controls are also outside the three paired sets.

## The rose, the portrait and the five dots

[Five case readings](case_checks.csv) pair new local Fourteen scores with previously recorded Google checks. The local model uses the notebook’s preparation. Google’s results refer to the supplied files. The service-processed portrait is linked to a screenshot by the researcher, without a file hash in the screenshot. The remaining Google results come from the researcher’s notes. The hashes identify the local files measured here. These selected examples cannot estimate how often the two systems disagree.

The rose’s blur sequence included earlier edits, median and surface filtering and Gaussian blur. Regeneration started separately from the original. The two versions differed slightly in dimensions, so the image comparisons matched sizes. Pixel RMS error was 12.12 for the blurred copy and 9.79 for the regenerated one. Fine-detail correlation for the regenerated copy went from 0.114 to 0.140 after geometric alignment. The portrait service copy went from 0.230 to 0.895, one reason to avoid assuming both services did the same thing.

[Google’s SynthID-Image paper, Table 1](https://arxiv.org/html/2510.09263v1) reports 99.72% detection for SynthID-O in the aggregate worst-case transformation test at 512 × 512. The researchers calibrated the detection threshold to a 0.1% false positive rate averaged over the worst transformations. That benchmark measures watermark detection under its own test conditions. The Fourteen tables measure F1 against source labels.

The [48 local scores](peak_checks.csv) cover 12 sources saved in four ways. For each saved PNG, take the square root of the sum of squared Fourier magnitudes across the five sites and all three RGB channels. Divide that amplitude by the value for the unchanged PNG from the same source. The write-up gives the median of those 12 ratios. A separate analysis measured agreement of brightness phase across 108 sources after resizing and Q85 encoding, averaging the [five values of *R*](zigzag_check.csv). The two statistics answer different questions.

| Condition | Median amplitude at five sites, 12 sources | Mean phase agreement R, 108 sources | Fourteen matches, 12 sources |
|---|---:|---:|---:|
| Unchanged | 100.00% | 0.611 | 12 |
| Five sites | 0.94% | 0.075 | 12 |
| Wider selection | 1.07% | 0.095 | 10 |
| Random control | 100.05% | 0.611 | 12 |

The archive reports Google detections in all four conditions. Individual Google verdict fields were blank. We cannot calculate a Google detection rate or identify paired disagreements from that summary. None of these variants contributed to the F1 results.
