# Fourteen · What goes into a score?

[Run the notebook](inference.ipynb) · [Fitted model](detector/fourteen.npz) · [Test results](results/README.md) · [Read the story](README.md)

The ladybird scores **34.12**. The cup of coffee scores **2.04**. Both pictures give you stripes when you reconstruct one repeat. Where does the difference come from?

Fourteen measures how closely a set of waves in one picture lines up with a pattern learnt from other pictures. It tries several positions and scales. Each guess has to account for the brightness and colour observations together. The best score wins.

| What we count | How many | What they do |
|---|---:|---|
| [Measurements of the image](#eleven-ways-to-measure-the-image) | 11 | Give different views of brightness and colour. Each view is a two-dimensional array. |
| [Frequency positions](#the-120-frequencies) | 120 | Specify which waves to measure in each view. The first 11 help locate the pattern. All 120 help score it. |
| [Candidate alignments](#finding-a-common-alignment) | 9 | One whole frame, two centred crops and six freely placed crops. |
| [Crop adjustments](#the-18-crop-features) | 18 | Correct the scores of the six freely placed candidates. |
| [Decision](#the-final-score) | 1 | Compare the best calibrated score with **3.66856565**. |

The two elevens count quite different things. We can measure the wave at (210, −14) in all eleven views. We can also take just one view, such as fine brightness, and measure all 120 waves in it.

## Reading the notebook

The table gives the numbers for the winning alignment in **displayed score units**. Add the four middle columns to get the last one, allowing for rounding. The offset and crop adjustment are explained [below](#the-final-score).

| Picture | Best fit | First 11 waves | Other 109 | Crop adjustment | Calibration offset | Score |
|---|---|---:|---:|---:|---:|---:|
| [Ladybird](samples/ladybird.jpg) | Free | +46.69 | +5.85 | −1.27 | −17.15 | **34.12** |
| [Coffee](samples/coffee.png) | Free | +19.54 | −0.42 | +0.06 | −17.15 | **2.04** |
| [Retriever](samples/retriever.jpg) | Free | +29.31 | +3.29 | −0.15 | −17.15 | **15.30** |
| [Chelsea](samples/chelsea.png) | Whole | +0.63 | +0.23 | 0.00 | +0.02 | **0.88** |
| [Blurred rose](figures/rose_blurred.jpg) | Free | +22.56 | +0.70 | +0.15 | −17.15 | **6.26** |
| [Original rose](figures/rose_original.jpeg) | Free | +61.61 | +11.59 | −1.59 | −17.15 | **54.46** |
| [Regenerated rose](figures/rose_regenerated.png) | Centred | +11.40 | +0.64 | 0.00 | −5.35 | **6.68** |

The first eleven waves line up reasonably well even in the coffee photo. On the remaining 109 waves the coffee loses a little, while the ladybird gains nearly six points. Searching many positions can produce a convincing fit by chance. The free search has a larger calibration offset for that reason.

**Possible Gemini pipeline** means the score exceeded the threshold. The test measures resemblance to the Google image pipelines in the study. A low score can occur on a genuine Gemini output. A high score is neither a probability nor a reading from Google’s SynthID checker.

| What you see | What went into it |
|---|---|
| Original | The supplied picture with its stored orientation applied. |
| Coloured squares | The signed part of the frequency score coming from each of 100 regions, with the selected alignment and normalisation held fixed. Teal adds and orange subtracts. |
| One repeat | The measured amplitudes and phases of the first eleven waves in the fine brightness residual. Undo the fitted shift, divide both frequency coordinates by 14 and add the waves and their mirror partners. Each picture has its own contrast stretch. |
| Spectrum | All 120 positions in the fitted full-frame coordinates. A larger dot means a larger complex response. Its colour gives the sign of the real part. |
| Phase | Each line is a weighted response to one of the eleven search waves. Right means agreement with the fitted direction. Left means opposition. A vertical line contributes almost nothing to the signed sum, however long it is. Lengths share a scale within the panel. |
| Largest contributions | The seven biggest signed terms by absolute value out of 120. Each label gives cycles down, then across. |
| Score breakdown | Two groups of wave contributions, the adjustment for a freely placed crop and the route’s fixed offset. All four use the same units as the final score. |

A bright square on a petal can come from ordinary texture. A decision about a whole picture cannot identify which petal was generated. The [spatial calculation](#where-the-score-comes-from) explains exactly what the squares add up to.

## Eleven ways to measure the image

Fourteen applies the orientation, converts to RGB and resizes the entire field of view to 1,000 × 1,000 with Lanczos resampling. It makes a JPEG at quality 85 in memory. Brightness Y has 1,000 × 1,000 samples. With 4:2:0 sampling, each colour difference, Cb and Cr, has 500 × 500. The original file stays untouched. The study also evaluated Q60. The notebook always uses Q85.

JPEG divides a plane into blocks of 8 × 8 samples. The discrete cosine transform represents each block by one coefficient proportional to its average (DC) and 63 coefficients describing variation within it (AC). Fourteen reads the quantised coefficients and their step sizes from the prepared JPEG.

| Field | Plane | Measurement | How to obtain it |
|---:|---|---|---|
| 1 | Y | Within-block detail | Weight the AC coefficients, remove the regional mean at each coefficient position and invert the cosine transform. |
| 2 | Y | Contrast-weighted detail | Take field 1 and reduce the weight of blocks with high local detail energy. |
| 3 | Y | Between-block variation | Compare each block’s DC coefficient with the average of its four neighbours, then weight the difference. |
| 4 | Cb | Within-block detail | Apply the field 1 calculation to Cb. |
| 5 | Cb | Between-block variation | Apply the field 3 calculation to Cb. |
| 6 | Cr | Within-block detail | Apply the field 1 calculation to Cr. |
| 7 | Cr | Between-block variation | Apply the field 3 calculation to Cr. |
| 8 | Y | Fine brightness residual | Remove a 3 × 3 local mean. Normalise over 7 × 7 with a floor term of 0.30. |
| 9 | Y | Broader brightness residual | Remove a 13 × 13 mean. Normalise over 27 × 27 with a floor term of 0.85. |
| 10 | Cb | Colour residual | Remove a 9 × 9 mean. Normalise over 19 × 19 with a floor term of 0.48. |
| 11 | Cr | Colour residual | Apply the field 10 calculation to Cr. |

The first seven fields use complete JPEG blocks. The last four use the visible extent of the decoded planes. The article’s Lab channels, 3 × 3 median residual and phase agreement across many images were exploratory measurements. Single-picture inference uses the Y, Cb and Cr fields listed here. The file name, prompt, camera model, metadata about authorship and Google verdict never enter the score.

### Weighting the JPEG coefficients

The same function converts a coefficient or a local difference into a signed response. Let *k* be its value in quantisation steps, *s* its estimated spread, *q* the JPEG step size, *l* = *k* − ½ and *r* = *k* + ½.

$$
D(k,s,q)=\frac{2ks}{(s^2+l^2)(s^2+r^2)\,q\,\operatorname{atan2}(s,s^2+lr)}.
$$

- **AC fields.** Split the grid of complete blocks into four quadrants. Set DC to zero. Within each quadrant and coefficient position, estimate the non-zero rate as *p* = (non-zero count + 0.5) / (block count + 1). Use *s* = 0.5 tan(π*p* / 2). Apply *D*, subtract the quadrant mean at that position and invert each block with an orthonormal inverse cosine transform. Reassemble the blocks.
- **Contrast weighting.** For each Y block sum the squared, dequantised AC values. Divide by 64, add one and take the natural logarithm. Average this over 3 × 3 blocks to get *E*. Multiply field 1 by exp(−0.32 × (*E* − median *E*)), limited to 0.1 through 4.
- **DC fields.** Take the centre DC value minus the mean of the four adjacent DC values above, below, left and right. For *s* use the median-filtered absolute difference over the surrounding 5 × 5 window, omitting the centre and imposing a minimum of 0.5. Use the upper middle of the 24 sorted values. Apply *D* with the DC step. Leave the outermost block border at zero.
- **Pixel residuals.** Dequantise the coefficients and invert each block. Subtract the local mean to obtain *e*. Divide *e* by the larger-window mean of |*e*| plus 0.35|*e*| plus the floor term in the table. Spatial filters reflect at the edges.

## The 120 frequencies

A position (*y*, *x*) counts cycles down and across the full frame. At rank 3, (210, −14) becomes (147, −11.2) if the visible picture retains 70% of the height and 80% of the width. Fourteen checks all the other waves at those same fractions. Every position is a multiple of 14 along both axes.

| Ranks | How they are used |
|---|---|
| 1–11 | Propose alignments and give the initial score. The notebook reconstructs these eleven brightness waves. |
| 12–17 | First checks outside the search. Includes (266, −14) at rank 17. Neighbourhood and colour checks use ranks 1–17. |
| 18–32 | Further confirmation. Phase refinement measures the change over ranks 1–32. |
| 33–64 | Additional confirmation at lower group weight. |
| 65–120 | Remaining confirmation at the lowest group weight. |

The table gives the actual fitted order. Read down each column. [Download the same coordinates as a CSV](results/frequencies.csv).

| Ranks 1–24 | Ranks 25–48 | Ranks 49–72 | Ranks 73–96 | Ranks 97–120 |
|---|---|---|---|---|
| 1 · (14, 14) | 25 · (42, −14) | 49 · (126, −28) | 73 · (42, −42) | 97 · (28, −14) |
| 2 · (126, 14) | 26 · (126, 28) | 50 · (182, 28) | 74 · (112, 14) | 98 · (462, −14) |
| 3 · (210, −14) | 27 · (238, −14) | 51 · (14, 70) | 75 · (98, −112) | 99 · (126, −70) |
| 4 · (98, −14) | 28 · (126, −42) | 52 · (238, −42) | 76 · (14, −238) | 100 · (0, 126) |
| 5 · (14, 0) | 29 · (126, 0) | 53 · (14, −210) | 77 · (182, −28) | 101 · (14, 98) |
| 6 · (238, 14) | 30 · (42, 14) | 54 · (14, 42) | 78 · (14, −56) | 102 · (322, −14) |
| 7 · (182, 14) | 31 · (210, 28) | 55 · (112, −14) | 79 · (14, −224) | 103 · (294, 280) |
| 8 · (154, −14) | 32 · (70, −14) | 56 · (238, −28) | 80 · (98, −28) | 104 · (28, 28) |
| 9 · (210, 0) | 33 · (154, 14) | 57 · (294, 14) | 81 · (14, −154) | 105 · (126, 126) |
| 10 · (98, 0) | 34 · (14, −42) | 58 · (14, −98) | 82 · (224, −14) | 106 · (0, 28) |
| 11 · (182, 0) | 35 · (210, −28) | 59 · (252, 0) | 83 · (42, 0) | 107 · (14, 84) |
| 12 · (14, 112) | 36 · (70, 14) | 60 · (196, −14) | 84 · (126, −98) | 108 · (126, 84) |
| 13 · (14, 126) | 37 · (210, 42) | 61 · (14, −140) | 85 · (14, −196) | 109 · (56, 14) |
| 14 · (154, 0) | 38 · (98, 42) | 62 · (42, −28) | 86 · (42, −56) | 110 · (56, 28) |
| 15 · (238, 0) | 39 · (42, 28) | 63 · (14, 182) | 87 · (112, 0) | 111 · (420, 14) |
| 16 · (14, −112) | 40 · (266, 0) | 64 · (154, 42) | 88 · (490, 14) | 112 · (14, 196) |
| 17 · (266, −14) | 41 · (14, −70) | 65 · (14, 238) | 89 · (224, 14) | 113 · (42, −98) |
| 18 · (126, −14) | 42 · (14, 140) | 66 · (98, 28) | 90 · (210, 98) | 114 · (70, −126) |
| 19 · (98, 14) | 43 · (70, 0) | 67 · (14, −168) | 91 · (28, 0) | 115 · (196, 0) |
| 20 · (210, 14) | 44 · (14, −84) | 68 · (84, −14) | 92 · (126, 70) | 116 · (210, −70) |
| 21 · (28, 14) | 45 · (238, 28) | 69 · (154, 28) | 93 · (70, −42) | 117 · (252, 14) |
| 22 · (14, −14) | 46 · (14, 168) | 70 · (154, −28) | 94 · (28, −28) | 118 · (378, 84) |
| 23 · (14, −28) | 47 · (0, 252) | 71 · (294, 0) | 95 · (56, −98) | 119 · (196, 84) |
| 24 · (14, 28) | 48 · (140, 14) | 72 · (140, 0) | 96 · (266, 14) | 120 · (378, 0) |

## Measuring a wave

Taper each field towards its edges with a separable Tukey window of shape 0.18. Compute a two-dimensional Fourier transform. Pad each dimension to the next fast transform length at or above the intended extent. The DC field’s extent is expressed in blocks, so 500 colour samples correspond to 62.5 blocks even though only 62 complete blocks contribute.

At the requested frequency, let *F* be the complex Fourier value referenced to the image centre. Estimate background power *P* by averaging the 112 bins in an 11 × 11 neighbourhood after removing the middle 3 × 3. Use periodic boundaries and a minimum power of 10⁻¹².

$$
Z = \frac{F}{\sqrt{P+|F|^2/16}}.
$$

This limits the magnitude to 4 while preserving phase. A frequency at or beyond half the sampling rate on either axis gives zero in that field. This matters for colour and block averages. A wave can be measurable in Y and too fine for Cb or Cr.

For a fractional coordinate *f* on an axis of extent *L* and transform length *N*, the target bin is *u* = *fN* / *L*. Use the ten bins from floor(*u*) − 4 to floor(*u*) + 5, wrapping indices. For bin *k* the interpolation weight is

$$
\operatorname{sinc}(u-k)\,\operatorname{sinc}((u-k)/5)\,
\exp\!\left[i\pi\big((1-1/N)k+f-u\big)\right].
$$

Here sinc(*t*) = sin(π*t*) / (π*t*), with value 1 at zero. Multiply the two axis weights. At exact integer frequencies without padding, the final probe can read the centred Fourier bin directly. The search interpolates background power bilinearly. At the shortlisted candidates it uses the nearest background bin.

## Finding a common alignment

One guess consists of retained height and width fractions and two shifts, measured in repeats of the pattern. The whole frame has fractions (1, 1) and shifts (0, 0). The same four numbers must work for every frequency and colour plane.

The [model file](detector/fourteen.npz) contains a **fixed filter** over fields 1–7 and an **adaptive filter** over all 11. Both give a complex weight to each field at each frequency. Multiply each response by its weight and add over fields. The phase of a weight encodes the reference direction. For the adaptive weights, interpolate linearly in retained height between 0.44, 0.64, 0.84 and 0.99. Use the nearest endpoint outside that range. The engine selects the heavier compression bank if the Y DC quantisation step is at least 9.

Each search uses the first 11 sites. The height grid runs from 210/600 to 600/600 in steps of 1/600. Width runs from 20/56 to 56/56 in steps of 1/56. Each freely placed guess tries 64 vertical shifts over one repeat.

At a given vertical shift, split the weighted waves by their horizontal frequencies of +14, −14 and 0. Call their sums *U*, *V* and *W*. The best possible response over all horizontal shifts is the real part of *W* plus the magnitude of *U* + conjugate(*V*). Its horizontal shift is the angle of that last complex sum divided by 2π. The zero-frequency group stays fixed during a horizontal shift.

| Fit | Candidates | How they are chosen |
|---|---:|---|
| Whole | 1 | Use the complete frame with zero shift. |
| Centred | 2 | Each filter chooses its best zero-shift fit with one dimension fixed at 1. |
| Free | 6 | Keep the best free fit of the fixed filter. The adaptive filter contributes the five strongest local maxima using an 11 × 7 neighbourhood on the scale grid. |

If the adaptive search finds fewer than five peaks, it repeats the last available one. Refine each free candidate by a parabolic fit to adjacent values along height, width and vertical shift separately, limited to half a grid step. Scale endpoints stay fixed, and phase wraps. Recompute the horizontal shift at the refined vertical phase.

Let *M* be the mean of the adaptive search surface after choosing the best shifts at each scale, *S* its population standard deviation and *M₂* the second shortlisted peak before refinement. These three numbers are shared by all guesses for the same picture. An image with no usable contrast cannot be scored.

## Combining the 120 waves

For a candidate with retained fractions (*sᵧ*, *sₓ*), sample each site at (*ysᵧ*, *xsₓ*). Express the site in repeats as (*m*, *n*) = (*y*/14, *x*/14). Undo the candidate shift (*tᵧ*, *tₓ*) by rotating each complex measurement through −2π(*mtᵧ* + *ntₓ*) radians.

Divide the fixed and adaptive weighted sums by their respective units to get *F* and *A* at each position. These are complex numbers. Let *D* be *M* divided by 2.7 times the adaptive unit, limited to the interval 0.67–1.50. This reduces the influence of an unusually high background search response.

| JPEG branch | Fixed unit | Adaptive unit |
|---|---:|---:|
| Q85 | 3.81 | 5.10 |
| Q60 | 3.57 | 3.59 |

For each rank *j*, the table gives the combined response *zⱼ*. Positive real parts support the match. Negative real parts oppose it. The imaginary part measures the component at right angles to the fitted direction.

| Ranks | Complex response per site |
|---|---|
| 1–11 | (0.20 *F* + 0.80 *A*) / *D* |
| 12–17 | 0.55 × (0.35 × 0.95 *F* + 0.65 × 0.90 *A*) |
| 18–32 | 0.55 × (0.35 × 0.90 *F* + 0.65 × 0.80 *A*) |
| 33–64 | 0.55 × (0.35 × 0.65 *F* + 0.65 × 0.60 *A*) |
| 65–120 | 0.55 × (0.35 × 0.40 *F* + 0.65 × 0.35 *A*) |

Write *rⱼ* for the real part of *zⱼ*. **C** is the sum of *rⱼ* over ranks 1–11. **T** is the sum over all 120.

## The 18 crop features

These measurements apply to each **freely placed** candidate. The other three candidates go straight to calibration. Some short names come from the original experiment, so the table spells out what each actually measures.

**How to read the table.** For each row, subtract the centre from the measured value and divide by the divisor. Limit this result to −2.5 through +2.5. Multiply by the fitted weight. Add the 18 products to obtain the adjustment *J*. The fitted weights below are rounded to six decimal places. Several measurements share waves and their weights describe the joint fit.

Most rows use the first 17 ranks. *Pⱼ* is the average response power for site *j* over 64 independently chosen scales. *L* is one of four frequency offsets two bins from the proposed position. *uⱼ(L)* is the combined response at that offset. The [extra probes](#extra-probes) below define these precisely.

| Name | Measurement before centring | Centre | Divisor | Weight |
|---|---|---:|---:|---:|
| **phase** | Change in signed agreement over ranks 1–32 after fitting a shared phase correction. | 0 | 0.12 | +0.030891 |
| **scale** | Predicted gain from refining both scale fractions, capped at 0.75. | 0.05 | 0.08 | +0.037748 |
| **anchor** | Sum of *r* at ranks 1 and 5, minus 0.26 C. These are (14, 14) and (14, 0). | 0 | 0.58 | +0.040431 |
| **noise** | Square root of the mean over the four outer offsets of the sum of squared magnitudes of *u* over ranks 1–17. | 1.43 | 0.14 | −0.085532 |
| **competing** | Second adaptive peak divided by the mean of the search surface, *M₂* / *M*. | 1.8 | 0.075 | −0.004590 |
| **variance** | Relative spread of that surface, *S* / *M*. | 0.19 | 0.008 | −0.027509 |
| **offpeak** | Square root of half the sum of *Pⱼ* over ranks 1–17. | 1 | 0.025 | +0.045261 |
| **colour** | Sum of signed Cb and Cr terms at ranks 1–17 except ranks 1 and 5. Use fields 4–7 and 10–11 only. | 0.05 | 0.1 | −0.051087 |
| **spread** | Sum of absolute imaginary parts of *z* over ranks 1–17. | 2.4 | 0.58 | +0.023304 |
| **regional** | Sum the real parts of *u* over ranks 1–17 separately at each outer offset. Take the root mean square of the four sums. | 1.14 | 0.43 | +0.012358 |
| **consensus** | Divide each *rⱼ* by (√max(*Pⱼ*, 10⁻⁸) + 0.04). Average the 17 ratios and subtract 0.126 C. | 0 | 0.065 | −0.022292 |
| **transverse** | Sum of *r* at ranks 12, 13 and 16, the three waves at (14, 112), (14, 126) and (14, −112). | 0.04 | 0.1 | −0.050725 |
| **other** | Sum of *r* over ranks 18–32. | 0.05 | 0.12 | +0.029678 |
| **late** | Contribution remaining after subtracting ranks 1–32 from T, equivalent to the sum at ranks 33–120. | 0.01 | 0.06 | +0.035591 |
| **axis** | Sum of *r* at ranks 9, 10, 11, 14 and 15, minus 0.14 C. All five have zero cycles across. | 0 | 0.36 | −0.027032 |
| **tail** | Total contribution of ranks 12–120, T − C. | 0.16 | 0.2 | +0.012487 |
| **peak** | Largest magnitude of *z* among ranks 1–17, minus 0.26 C. | 0 | 0.35 | +0.007114 |
| **negative** | Sum the absolute values of the negative *r* terms among ranks 1–17. | 0.17 | 0.13 | +0.066303 |

For example, if the second peak is 1.95 times the mean search response, *competing* becomes (1.95 − 1.80) / 0.075 = 2. Its contribution to *J* is about −0.00918. The same measurement is shared by all six free candidates in that picture.

The names *variance* and *regional* are particularly easy to misread. The first uses the standard deviation divided by the mean. The second uses nearby frequencies. The coloured squares in the notebook are a separate calculation.

### Extra probes

**Background at each site.** Use 64 points from a two-dimensional scrambled Sobol sequence, seed 1313. Map each dimension from the unit interval into 0.35–1.00. The same points are used for every picture. At each point, measure the first 17 waves at the trial height and width fractions. Use the adaptive filter for that trial height and the same rank factors as above. Sum the fields before taking the squared magnitude. Average those 64 powers separately at each site to get *Pⱼ*.

**Neighbouring frequencies.** At the selected scale, displace each of the first 17 wave positions by ±0.42 bins down or across, then by ±2 bins down or across. Move one axis at a time. Keep the fitted filter weights and shift correction for the original site. Each displaced probe uses its local power estimate. The four outer probes give *uⱼ(L)*. For *noise*, square the magnitudes before summing over sites. For *regional*, sum the signed real parts before squaring. This is why the two can differ even for the same four probes.

**Phase correction.** From the first 17 ranks take the 14 whose horizontal repeat number is 0 or ±1. Try 128 more vertical shifts within one repeat. For each, solve the horizontal shift by the same complex sum used during the search. Choose the best shared shift on those 14 sites. Apply that phase rotation to ranks 1–32. The *phase* feature is the new sum of their real parts minus the old one. The proposed crop stays where it was.

**Scale correction.** For each axis use the two inner probes at ±0.42 and the central response. Call their real parts *r⁻*, *r⁺* and *r*. Use *a* = *y*/126 for the vertical test and *a* = *x*/14 for the horizontal one. Sum across the first 17 sites.

$$
G=\sum_j a_j (r_j^+ - r_j^-)/0.84
$$

$$
H=\max\left(\sum_j a_j^2(2r_j-r_j^+-r_j^-)/0.42^2,\;0.6\sum_j a_j^2|z_j|+0.1\right)
$$

Limit *d* = *G* / *H* to ±0.23. The estimated gain for that axis is *Gd* − ½*Hd*². Add the gains for the two axes and cap the total at 0.75. This supplies the *scale* feature.

## The final score

Each candidate has a scale and an offset that put its score on the same decision scale as the others. Constants are shown to eight decimal places. The fitted model retains the full precision.

| Alignment | Score before comparison |
|---|---|
| Whole frame | (T + 0.01901574) / 1.04657525 |
| Centred crop | (T − 2.70860275) / 0.50593455 |
| Free crop | (T + J − 6.32244381) / 0.30366141 + 3.66856565 |

Take the largest of the nine scores. A score **strictly above 3.66856565** gives *Possible Gemini pipeline*. The free-crop rule tests T + J against 6.32244381 internally. Exact ties between a free fit and a whole or centred fit go to the latter. The winning route describes the best alignment the model found. It cannot establish that somebody actually cropped the picture.

For the ladybird, the first 11 waves contribute 14.17932 before calibration. The other waves add 1.77549. The six free candidates compete after adjustment, and the winner’s adjustment is −0.38503. Its score is approximately

$$
(14.17932+1.77549-0.38503-6.32244381)/0.30366141+3.66856565=34.12.
$$

The notebook divides each group of terms by the winning route’s divisor first. It collects the remaining constants into the calibration offset. That puts the wave contributions, the adjustment and the offset into units you can add directly.

## Where the score comes from

One stripe crosses many squares of the picture. We want to know how much each square contributed to the match at the alignment Fourteen selected.

1. Hold the alignment, filter weights, normalisation factors and winning route fixed. Include the route’s divisor so the contributions use the units printed in the notebook.
2. For each field, collect the complex weights of the selected waves at the Fourier bins they sampled. Include the centring phase, fractional interpolation, fitted translation and the local power normalisation.
3. Expand that weighted sum back over the samples of the tapered residual. Multiply each sample by the real part of its corresponding weighted sum of complex sinusoids. This distributes the signed response over the picture.
4. Group sample centres into ten rows and ten columns in normalised image coordinates. A block-average measurement goes to the cell containing its block centre. Sum across fields.

An equivalent way to calculate a cell is to keep only that cell of each **already prepared residual**, with the rest set to zero, and evaluate the same fixed linear sum. Adding all 100 cells recovers the contribution from the selected frequencies. For the default map this is the sum of the first two numbers in the notebook’s score breakdown. If one wave is selected, the cells add up to that wave’s signed contribution alone.

For example, the wave at **(210, −14)** adds **6.84** points to the ladybird’s score. Select that wave and the map covers just those 6.84 points. The full score remains **34.12**. The ring on the spectrum shows which frequency you selected.

The three rose maps share a colour scale. The single-file view uses its own maximum absolute cell value. The overlay excludes the crop adjustment and calibration offset. Changing the actual picture and running Fourteen again can change the filters, the normalisers and even which alignment wins. The map cannot predict the effect of removing a patch.

## What is in the model file?

[Fourteen’s fitted weights](detector/fourteen.npz) travel with the notebook and the local inference routines. The file contains the 120 ordered coordinate pairs, a 120 × 7 array of fixed complex weights, four height knots, adaptive complex weights of size 2 × 4 × 120 × 11 and the fitted configuration. The first two dimensions of the adaptive weights select JPEG branch and height knot. A zero weight suppresses that particular field at that position.

The configuration also retains earlier search thresholds and some intermediate diagnostics. The original eight-wave search score, initial match flag, candidate window summaries and unused diagnostics have no separate vote in the final decision. The table of 18 adjustments above covers every fitted correction used in the released rule.

**Model SHA-256**  
bd59b0665bed0482beb7b9030850104dd81019a8b5f33f2718abdc1533e4506e

[Frequency coordinates](results/frequencies.csv) · [Evaluation details](results/README.md) · [Open the notebook](inference.ipynb)
