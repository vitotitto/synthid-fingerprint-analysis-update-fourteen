# Fourteen · Looking for a repeating pattern in Gemini images

[Open the browser app](https://vitotitto.github.io/synthid-fingerprint-analysis-update-fourteen/) · [Run Fourteen](#try-it) · [Results](#results) · [Features](#what-does-fourteen-measure) · [What about SynthID?](#does-fourteen-detect-synthid) · [Inference notebook](inference.ipynb)

So this repo is a long-overdue update for the SynthID analysis [link](https://github.com/vitotitto/synthid-fingerprint-analysis) I made a while ago. In that work I used 129[^count] images for both classes and let’s be honest that it is quite ridiculous quantity of the data. While I tried to keep the methodology and show the way of thinking there, the estimate was drawn from a small sample, and just like I feared, the feature set captured that sample-specific structure rather than the watermark signal alone. When I had a chance to evaluate this on the bigger dataset in a few months, the performance dropped. Still had the performance above chance, but I wanted to do something slightly more robust, as I enjoy this sort of analysis.

You can read about the [biological side of things](https://github.com/vitotitto/synthid-fingerprint-analysis#human-vision-or-a-little-bit-of-biology).

So I went back to the original feature bank I made, and looked to see if I missed any good ideas using more data I was able to get.

Rather than diving into feature explanations, I will start from another end, in the hope that it may be a fun tutorial if anyone stumbling upon the page is curious about images.

So we have several groups of images, and you are on the hunt for what differentiates these groups.

What a bunch of images have in common, what distribution they follow if every picture has a different scene? Some are seascapes, forests, portraits. You can look at some stats, like histograms, or remove per-image differences, convert these to log luminance and normalise each image to zero mean and unit variance, and see what's there.

In case you are looking for signatures, one way of exploratory analysis is :

![A 3 × 3 median filter moving over an image to obtain its residual](figures/median.gif)

Crop images, so they align in pixel space, and for each channel (L, a\* and b\*) apply the rank order filter (3 by 3) to get the residual version.

This removes the content of the image (faces, objects) and leaves the very fine pixel-level layer. The next step is to take the 2-D Fourier power spectrum of each residual and average it over images for each group. That will give you an idea about patterns that repeats at regular intervals.

If frequency in a picture sounds like abracadabra, we can take the intuition from sound. The low frequency is a slow low hum, and the high frequency a faster sharp hiss.

For a 2D image, frequency can be expressed as how quickly brightness changes as you move through pixels.

Water or sky changes slowly, a treeline with leaves faster, and a grass part changes between light and dark every few pixels.

Any image, any channel, can be split into slow, medium and fast frequencies that assemble the original image.

![Sky, mountains and grass separated into slow, medium and fast brightness changes](figures/frequencies.png)

![Average residual power spectra for six groups of images in three Lab channels](figures/power.jpg)

Gemini groups (image synthesis from scratch and regular images processed by Gemini) show the same pair of sharp dots on the horizontal axis of the a and b colour channels.

They also share the bright patches at the top and bottom of the L channel. The matched real photos, resized the same way, don't show this. Neither do images generated with Stable Diffusion or Meta AI, which each have different structure.

![Two peaks in the a* residual and the corresponding four-pixel wave](figures/four_pixels.png)

Any time you get an observation, the question is what else can produce it, and is there a boring and simple explanation for it?

In this case the Gemini peak repeats every 4 pixels, which is a frequency of 1/4 cycle per pixel. A pronounced peak at period 4 is quite typical for image generators that upsample images in stages ([citation](https://distill.pub/2016/deconv-checkerboard/)), but it is usually bi-directional.

JPEG compression cuts every image into an 8x8 grid and compresses each square, a size chosen historically as the balance between file size, computing cost and visible errors. The squares are compressed independently, and some faint seams can form along their edges that are not observable by the human eye but nevertheless would be picked up by a frequency power spectrum (1/4 is the second harmonic of 1/8).

But it is stronger than codec compression by a large margin. Faint colour stripes that repeat every 4 pixels along each row in one direction only, and about 4,000 times the background in images saved as PNG, and compressing those images weakens it rather than creating it.

So can this be a hint that this is related to SynthID or at least a specific Gemini pipeline? Reducing the image size by just 5%, or saving it as a medium-quality JPEG that keeps colour at half resolution, decreases the pattern substantially, until it is barely stronger than in photos.

SynthID is one of the most robust watermarks, so this easily destroyed stripe pattern is more likely a proxy.

However, a lot of information is discarded when calculating the power spectrum. It shows how strong each frequency is and discards away where it starts. Phase is a very important part of the picture (pun intended).

If you move a wave a quarter of a cycle, its phase turns by 90°, half a cycle and light and dark swap.

![Quarter-cycle shifts of the same wave and the corresponding phase arrows](figures/quarter_turn.png)

![Two signals whose shapes differ](figures/signals.png)

Two signals can contain the same amount of every frequency and still look totally different. The amplitudes of Signals A and B correlate at 0.99, but the signals themselves at −0.17.

![The two sets of amplitudes agree closely while the phase angles differ](figures/amplitude.png)

Now why does this matter for a watermark, or rather its statistical fingerprint?

In natural photos the signal starts where the content puts it, it’s random. Across many images the phases at any given frequency point in random directions and cancel out.

But a pattern added by a pipeline may start in the same place, if there is a deterministic part to a signature.

So the next question was to check if the images agree on where it starts.

Pick one frequency and look for it in 100 different images. For each image, draw a little arrow. Its length tells us how strong that frequency is. Its direction tells us where in the cycle the wave starts.

Now suppose one of the photos has a very pronounced fence in it. And by sheer coincidence the spacing of the fence posts matches our frequency. The wave in that photo could be stronger than in the other 99 images put together.

We need to divide each arrow by its own length. This way we’re left with an arrow of length 1 pointing in the same direction. Roughly we can say this is a way of **normalising** the arrows here. A strong wave and a faint wave now have the same weight in where the wave starts.

Now let’s average the arrows. If they all point the same way, the length of the average arrow is 1. If half point one way and half point exactly the other way, it is 0. We’ll call that length *R*.

But how do we know we're looking at the same wave in all 100 pictures?

The colour stripes we saw earlier repeated every four pixels. What if another pattern stretched with the picture, like stripes printed on a sheet of rubber?

Print some stripes across the sheet and stretch it to twice its width. The stripes are twice as far apart, but there are still the same number of these.

If the picture is 1,024 pixels wide and I give you a 640-pixel-wide version of it, how many repetitions should we see?

![A resize squeezes all 14 repetitions into 640 pixels. A crop of the same width contains 8.75.](figures/resize_or_crop.svg)

If we resize it, all 14 waves are still there, squished together. If we cut out the first 640 pixels, we get 14 × 640 / 1,024 = **8.75**. And if I cut a piece of the same width a little further to the right, we still get 8.75, but the wave starts somewhere else.

At the beginning I’d been very careful to take a 640 × 640 crop from the top left of every image. In a 1,024-pixel-wide picture that crop contains 8.75 repetitions. In a 2,048-pixel-wide picture it contains only **4.375**. I’d managed to put the very same pattern in two different places in the Fourier spectrum.

But let’s go back to full images: 

I counted how many times a wave repeated across the **full width** and down the **full height** of each one. That’s all I mean by *normalised image coordinates*. I could leave every picture at its own resolution.


On the following image each dot represents one wave. The darker the dot, the more closely the images agree on where that wave starts. 

Let’s look at the top row, particularly Gemini and Imagen 4. Can you see the two narrow columns of dots just either side of the centre?

![Whole-frame phase agreement. In the brightness row, Gemini and Imagen 4 have two narrow columns near the middle. FLUX.2-pro has a much wider grid.](figures/frame_phase.png)

Let’s pick one dot in the top left panel. Its "address", measured from the centre of that square, is **210 down and 14 to the left**. I’ll write that as **(210, −14)**.

What would that dot look like if we drew just its wave?

![A dot in the spectrum gives the number and tilt of the stripes in the picture.](figures/1_wave_address.gif)

Imagine a sheet of very fine, almost horizontal stripes. Run your finger from the top of the picture to the bottom, and you’ll cross 210 bright stripes. Run it from left to right and you’ll cross 14.

How can you cross the stripes by moving sideways? They’re slightly tilted. Follow one bright stripe all the way to the right, and it ends up a fifteenth of the picture lower down. Change −14 to +14 and it slopes the other way.

Now we know the spacing and the tilt. We can still slide the whole sheet up or down. **Where do the stripes start?**

![Sliding the same stripes turns the phase arrow. One full cycle brings the arrow back to its starting point.](figures/2_where_it_starts.gif)

![The phase of the same brightness wave in 100 images per group. The average arrows for Gemini and Imagen 4 both point almost directly right.](figures/phase_agreement.svg)

Each little dot on the rim is one image. The green line is the average arrow. Two groups could agree beautifully amongst themselves and point in completely different directions. Here the [average directions](results/phase.csv) for Gemini and Imagen 4 are only about 4° apart.

## The dots form a zigzag

I asked GPT Agent to search 500,001 positions in the Fourier spectrum.

Among the strongest results for brightness were five dots that are much easier to see if we take everything else away.

![Five waves at 126, 154, 182, 210 and 238 cycles down alternate between +14 and −14 across.](figures/3_zigzag.gif)

Every step down adds 28 and takes us to the other side. See if you can put one more dot at each end.

We get **(98, −14)** and **(266, −14)**. Both were there.

Now divide the numbers down the side by 14. Including the two new ones, we get **7, 9, 11, 13, 15, 17, 19**.

Now put back one of the dots I left out, right in the middle at **(210, 0)**. Picture the same 210 stripes again, only this time they’re perfectly horizontal. What could this wave have in common with all seven tilted ones?

## What does one repeat look like and why does it matter here? 

Imagine drawing a grid over our sheet of tilted stripes, 14 columns across and 14 rows down. Put your finger on the middle of a bright stripe. Now move it exactly one box to the right. Where do you land?

For **(210, −14)** there are 14 cycles across the whole picture. So in the width of one box you go from bright to dark and back to bright. You’ve landed in the middle of the next bright stripe.

Move one box down instead. There are 210 cycles down the picture, so you’ve gone through **210 ÷ 14 = 15** complete cycles. Bright again.

Now try **(210, 0)**. Moving down still takes you through 15 cycles. Moving sideways is even easier. You stay on the very same stripe.

![A point moves one box along and down the grid. The start and end of each move have the same shade and phase.](figures/4_one_repeat.gif)

**You could have put your finger anywhere.** Start halfway from bright to dark, and you’ll land halfway from bright to dark again. Same shade of grey, still getting darker. That’s what it means to come back to the same phase.

As long as both numbers are multiples of 14, each step takes you through a whole number of cycles of that wave. So when we add all those waves together, every point in one box has the same value as the corresponding point in the next. We only need to draw one little patch to fill all 196 boxes.

By choosing those frequencies we’ve guaranteed that the patch will repeat, even in a photograph of my breakfast. But **do we get the same patch in different pictures?**

Imagine stacking one patch from each picture and averaging them. If a bright stripe lands in a different place every time, it’ll blur away. If it keeps landing in the same place, we should still see it.

GPT Agent was instructed to reconstruct one repeat in all three channels and see what survived compression, resizing and cropping. It worked out how to estimate the patch and ran the experiments overnight.

For this comparison we used 250 pairs of PNGs from [Qwen-Image-Bench](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench). Each pair came from the same prompt, one image from Nano Banana Pro and one from FLUX.2-pro.

We kept the waves on that grid, including their phases, and limited the influence of very strong waves. We averaged them separately for each group, subtracted the FLUX average from the Pro average and turned the difference back into a picture.

![One estimated repeat in brightness and the two colour components, with contrast increased separately in each panel.](figures/tile.svg)

I’ve turned up the contrast separately in each panel. What we’re looking at is the repeating part of the **difference between two collections**. Anything else the two pipelines do differently can get into it. 


However, to tell how much of this is SynthID, I’d love to have the very same images before and after the watermark was applied.

For the earlier illustrations I used Lab. Here I’ve switched to the components I can measure in a colour JPEG. Y carries brightness, and Cb and Cr carry colour differences. I wrote a little about [why we can throw away so much fine colour detail without noticing it](https://github.com/vitotitto/synthid-fingerprint-analysis#human-vision-or-a-little-bit-of-biology) in the original 2025 post.

## Which bits survive JPEG compression?

I took 100 of the Pro PNGs and used the other 150 to work out a reference direction for each phase arrow. Then I resized the 100 images to 1,000 × 1,000 and saved them as JPEGs at quality 85 and again at quality 60. The second setting compresses the image more heavily. In both cases the colour channels had half the resolution in each direction.

This time I’m asking how closely each arrow points towards the reference. An arrow pointing the same way scores 1, one at right angles scores 0 and one pointing the opposite way scores −1. The bars show the averages.

![At (210, −14) fine colour agreement drops sharply after JPEG conversion. Brightness at the same frequency and coarser colour at (14, +14) survive better.](figures/compression.svg)

Look at (210, −14). In the originals, colour is the part I would have bet on. After saving as JPEG, I’d take the brightness. Further down the table, at (14, +14), colour is still doing rather well.

So I used both.

## Finding the pattern in one image

Out of curiosity, I went back to the 640 × 640 crops. I knew how big each picture had been, so I could do the 8.75 calculation for each of the seven waves.

Looking for all 210 cycles inside the crop, and doing the same for the other six waves, gave me an [average *R*](results/spacing.csv) of **0.082** across the three Lab channels. Using the spacing predicted from the original dimensions gave me **0.696** on exactly the same Gemini pixels. The photographs stayed around 0.10.

Then I moved the crop to a random position in each image. Back down to **0.111** for Gemini. I had the spacing right, but I’d lost the starting point.

A collection of 100 images makes a lovely plot. Somebody running a detector generally has one.

Suppose you give me a picture and I find 147 stripes down it. Could they be the 210 stripes we were looking at earlier? If so, I’ve got 147 / 210 = **70% of the original height**.

That gives me a prediction I can check. The 126-cycle wave should now repeat **88.2** times, and the 98-cycle one **68.6** times. All three have to fit the same crop. If I slide one wave into place, the same shift has to work for the others too.

That’s the idea behind **Fourteen**, named after the number of times the patch repeats across the original picture.

I ranked the waves by how consistently they survived JPEG compression in two collections of images. Here are the ones I used to find the crop.

![The detector uses the eleven filled positions to look for a common scale and shift. The open circle at (266, −14) helps check the result.](figures/eleven.svg)

Six of our seven tilted waves made it into the first 11. The two dots at the top and the three down the middle make up the rest. They all have either −14, 0 or +14 cycles across the picture. That makes it possible to calculate the best sideways shift directly for each vertical shift I try.

Fourteen tries the whole frame, a centred crop and crops that can start anywhere. It keeps nine possible alignments and checks them against a larger set of 120 frequencies in total. Remember the dot we predicted at (266, −14)? It ranks 17th. It gets to check a prediction it had no part in making.

Try enough positions on an ordinary photo and one of them will look quite convincing. The detector checks how much else is going on around each peak, whether another position fits almost as well and how consistently the phases line up. To set the threshold I ran the same search on 300 separate real-labelled images and looked at the **best** matches it could find in them.

### What does Fourteen measure?

| Feature | What Fourteen does with it |
|---|---|
| Brightness and colour | Reads brightness (Y) and two colour differences (Cb and Cr). It looks at the average of each JPEG block, the detail inside it and what’s left after subtracting nearby pixels. |
| Spacing and starting point | Uses 11 waves to look for one scale and shift that work for all of them. It keeps one whole-frame guess, two centred guesses and six that can start anywhere. |
| Agreement at the other 109 frequencies | Checks each guess against waves that didn’t get to choose its position. A wave pointing the wrong way can count against it. |
| Local contrast and nearby frequencies | Measures how much a peak stands out from its surroundings. A busy texture can give a good score at lots of slightly different positions. |
| Consistency of the fit | Checks what happens if we nudge the spacing or the phase, how much the two colour channels contribute and whether one strong wave is doing most of the work. |
| Competing matches | Looks at how well other positions fit the same picture. Eighteen [measurements](results/README.md#the-18-adjustments) adjust the six freely placed guesses. |

The notebook says **Possible Gemini pipeline** if the best score exceeds the threshold of 3.669 (rounded). The score isn’t a probability.

## Try it

Download the repository and run these commands from its top-level folder.

```bash
conda env create -f environment.yml
conda activate synthid-phase
jupyter lab inference.ipynb
```

The [notebook](inference.ipynb) runs locally. It includes [four examples](samples/README.md) and a cell for your own file or folder. Give it the image as you have it. There’s no need to cut it into a square.

Start with the ladybird. Can you pick out the stripes on its wing? Neither can I. The notebook draws one repeat from the waves it actually measures in the picture.

![The ladybird scores 34.12. In the middle is one repeat of its eleven brightness waves. On the right all eleven waves support the match.](figures/fourteen_ladybird.png)

Now try the cup of coffee. You’ll get a patch there too. Remember my breakfast?

The [detector folder](detector/) contains the fitted weights and the code needed to run Fourteen. I’ve left out the training data, model fitting and exploratory searches.

## Results

337 pairs, each with one Nano Banana Pro image and one camera photo or real-labelled image. All views resized to 1,000 × 1,000 and saved at JPEG Q85 and Q60 with 4:2:0 colour sampling. The notebook uses Q85.

### Whole frames

| Test set | Pairs | F1 at Q85 | F1 at Q60 | Mean F1 |
|---|---:|---:|---:|---:|
| [Pro and real-labelled JPEGs](https://huggingface.co/datasets/julienlucas/nanobanana-pro-dataset) | 181 | 0.870 | 0.836 | 0.853 |
| Pro images and size-matched Canon photos | 103 | 0.816 | 0.728 | 0.772 |
| Smaller Pro and real-labelled JPEGs | 53 | 0.822 | 0.773 | 0.797 |
| **Mean across sets** | | **0.836** | **0.779** | **0.808** |

![Whole-frame confusion matrices at both qualities. Fourteen flagged 270 of 362, 130 of 206 and 71 of 106 Pro files. It flagged two of the 674 controls.](figures/confusion_whole.png)

### Random crops

Random position. Width and height sampled independently between 50% and 95% of the original dimensions. Original dimensions and crop position withheld from Fourteen.

| Test set | Pairs | F1 at Q85 | F1 at Q60 | Mean F1 |
|---|---:|---:|---:|---:|
| Pro and real-labelled JPEGs | 181 | 0.841 | 0.740 | 0.791 |
| Pro images and size-matched Canon photos | 103 | 0.549 | 0.325 | 0.437 |
| Smaller Pro and real-labelled JPEGs | 53 | 0.738 | 0.548 | 0.643 |
| **Mean across sets** | | **0.709** | **0.538** | **0.624** |

![Random-crop confusion matrices at both qualities. Fourteen flagged 239 of 362, 59 of 206 and 51 of 106 Pro files. It flagged two of the 674 controls.](figures/confusion_crop.png)

**Mean F1 across both views, all three sets and both qualities · 0.716.** Each of the 12 F1 scores has equal weight. The matrices count files, with two versions of each source per view.

### Additional checks

| Square crops of the first 181 pairs | F1 at Q85 | F1 at Q60 | Mean F1 |
|---|---:|---:|---:|
| Largest centred square | 0.863 | 0.817 | 0.840 |
| Random position, side 82% of the shorter edge | 0.830 | 0.684 | 0.757 |

Phone photos only · 8 of 592 files flagged, covering 7 of 148 distinct photos.

[Counts by quality](results/by_quality.csv) · [Whole-frame scores](results/whole_frames.csv) · [Test sets and scoring](results/README.md#which-numbers-to-compare)

## Full-image results on a separate collection 

**Every detector received the full image (so no crops were taken for this which is harder).** Each detector used its standard preprocessing, including internal resizing.

Agentic summary of the run: 

Each eligible file contributes one result per detector at its existing cutoff.

The positive labels come from the recorded image source. These scores measure how well the patterns distinguish those files from the controls. They cannot establish whether an individual image carries SynthID.

| Detector | Positive set | Matches / positives | False positives / controls | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Fourteen | Gemini | 4,986 / 5,058 | 51 / 5,398 | 98.99% | 98.58% | **98.78%** |
| Fourteen | Gemini + Imagen | 6,032 / 6,223 | 51 / 5,398 | 99.16% | 96.93% | **98.03%** |
| Ring + Multichannel + Diamond | OpenAI | 707 / 796 | 1 / 5,392 | 99.86% | 88.82% | **94.02%** |
| Ring + Multichannel + Diamond | OpenAI after announcement | 697 / 705 | 1 / 5,392 | 99.86% | 98.87% | **99.36%** |

Gemini includes Nano Banana. The last row uses 705 of the 796 OpenAI files with an embedded C2PA creation date after [OpenAI’s 19 May 2026 announcement](https://openai.com/index/advancing-content-provenance/) and a recorded watermarking action. 
The metadata signatures were not independently verified.

The combined OpenAI check counts a file once if any of the three detectors matches. Pixel grid is a separate diagnostic. Of 4,500 photographs, 500 paintings and 400 rasterised vectors, two blank photos were excluded throughout. Six vectors were outside Ring’s coverage, including three too small for Multichannel and Diamond. A combined negative requires a valid result from all three.

**Fourteen flagged 18 of 4,498 photos (0.40%), 2 of 500 paintings (0.40%) and 31 of 400 vectors (7.75%).** The combined OpenAI check flagged one vector and no photos or paintings.

<details>
<summary>F1 by detector and control group</summary>

Each column uses the same positives for that row and changes the negative controls. The pooled column uses all eligible controls together. F1 depends on the balance of positives and negatives, so direct comparisons with the 337-pair benchmark above can be misleading.

| Detector | Positive set | Photos | Vectors | Paintings | Pooled |
|---|---|---:|---:|---:|---:|
| Fourteen | Gemini | 99.11% | 98.98% | 99.26% | 98.78% |
| Fourteen | Imagen | 93.85% | 93.31% | 94.53% | 92.48% |
| Fourteen | Gemini + Imagen | 98.30% | 98.19% | 98.43% | 98.03% |
| Ring | OpenAI | 85.88% | 85.88% | 85.88% | 85.88% |
| Multichannel | OpenAI | 93.51% | 93.45% | 93.51% | 93.45% |
| Diamond | OpenAI | 4.66% | 4.66% | 4.66% | 4.66% |
| Pixel grid | OpenAI | 83.71% | 83.71% | 83.71% | 83.71% |
| Ring + Multichannel + Diamond | OpenAI | 94.08% | 94.02% | 94.08% | 94.02% |
| Ring | OpenAI after announcement | 91.79% | 91.79% | 91.79% | 91.79% |
| Multichannel | OpenAI after announcement | 99.00% | 98.93% | 99.00% | 98.93% |
| Diamond | OpenAI after announcement | 4.44% | 4.44% | 4.44% | 4.44% |
| Pixel grid | OpenAI after announcement | 89.41% | 89.41% | 89.41% | 89.41% |
| Ring + Multichannel + Diamond | OpenAI after announcement | 99.43% | 99.36% | 99.43% | 99.36% |

Pixel grid accepts sides from 480 to 2,400 pixels. It scored 2,997 photos, 242 vectors and 317 paintings.

</details>

<details>
<summary>Breakdown of image sources</summary>

The full-frame collection contains **12,419 images**. The counts below include all selected files before detector-specific exclusions.

### Photographic controls — 4,500 images

| Source | Images | Description |
|---|---:|---|
| Private collection | 900 | Personal photographs of various scenes taken with a Canon EOS R6, a Canon EOS 5D Mark II and a Google Pixel 2, 7A, 8A, 9A |
| Unsplash Dataset Lite | 1,200 | 1,000 general photographs, 200 portraits |
| Pexels | 1,400 | 900 general photographs, 500 portraits |
| EasyPortrait | 500 | Portrait photographs |
| LSDIR | 400 | High-resolution Flickr photographs |
| DIV2K | 100 | High-resolution photographic dataset |
| **Total** | **4,500** | |

### Additional non-photographic controls — 900 images

| Source | Images | Description |
|---|---:|---|
| National Gallery of Art | 400 | Open-access paintings |
| WikiArt | 100 | Paintings |
| StarVector SVG-Stack | 400 | Rasterised vector graphics |
| **Total** | **900** | |

### AI-generated collection — 7,019 images

| Source | Images |
|---|---:|
| Gemini, including Nano Banana variants | 5,058 |
| Google Imagen | 1,165 |
| OpenAI, including GPT Image and DALL·E | 796 |
| **Total** | **7,019** |

</details>

## Does Fourteen detect SynthID?

When I was going on about the fence posts and the little arrows, I’d already written down a problem with the way I went looking for a watermark.

Suppose I wanted to hide one bit in our wave at **(210, −14)**. I’ll start with exactly the same sheet of stripes for every picture. For a zero I’ll leave the stripes where they are. For a one I’ll swap light and dark. Remember what happens to the arrow when we do that? It turns round and points the other way.

Give me 50 pictures with a zero and 50 with a one. Every single picture carries my bit. I haven’t weakened the wave in any of them.

Now do exactly what I did at the beginning of this post. Add up the arrows and divide by 100.

Fifty arrows one way, fifty the other. *R* = 0. **I’ve just made my own watermark disappear from my plot.**

If I’d put a zero in all 100 pictures, I’d have had a lovely black dot.

I made up this way of hiding a bit. But look at what I asked of those 100 pictures. Show me what a seascape, a forest and a portrait have in common. If some part of the mark varies with the picture, or with the message, I’ve given it every opportunity to cancel out. And [Google does say](https://arxiv.org/html/2510.09263v1#S6.SS2) that the picture itself influences the mark.

So what happens if we take those five dots away?

![At 210 cycles down and 14 to the left, average phase agreement is 0.818 in the originals, 0.037 after weakening the five sites and 0.813 in the random control.](figures/zigzag_check.png)

There’s our zigzag again, this time in 108 pictures. In the middle we’ve deliberately weakened the five waves. On the right we’ve done the same sort of thing elsewhere in the spectrum. Follow the **210** row across. Our loudest dot has all but disappeared in the middle.

That could still be my trick with the arrows. The waves might be perfectly strong and simply start in different places. So for the 12 pictures we put through Google’s checker we went back to the saved PNGs and [measured the strength of the waves themselves](results/README.md#the-rose-the-portrait-and-the-five-dots). The median combined amplitude left at those five positions was **0.94%** of what we started with.

Google still reported SynthID. I have the Google results by type of edit, so I can’t give you a count for individual pictures. Fourteen, which has another 115 places to look, flagged all 12.

Since I first spotted the pattern in 2025, SynthID SD scrapers have sprung up like mushrooms after rain. Unfortunately for provenance, if some are very determined to cheat and remove the mark, they will generally find the way to do so. 

After all, we are always in the arms race. 

However, I also wanted to show the beauty of SynthID, its robustness to standard modifications. 

I was curious if I could also get the opposite result. Could I have my stripes and lose the positive SynthID check, a a proof that this is a gemini pipeline rather than watermark itself. 

I have two versions of the same rose. One went through several filters and a fairly brutal blur to represent the classic modifications. The other was regenerated from the original.

| [Original](figures/rose_original.jpeg) | [After filtering and blur](figures/rose_blurred.jpg) | [Regenerated](figures/rose_regenerated.png) |
|:---:|:---:|:---:|
| ![A pink rosebud covered in fine droplets, lit from behind.](figures/rose_original.jpeg) | ![The blurred rosebud. Individual droplets are hard to make out.](figures/rose_blurred.jpg) | ![The regenerated rosebud with larger, distinct droplets on the right petal.](figures/rose_regenerated.png) |

Open the first and last pictures at full size and have a look at the petal on the right. Where did those big droplets come from?

Even if you compared the pictures pixel by pixel, the regenerated rose was closer to the original.

When I went back to the [recorded SynthID checks](results/case_checks.csv), Google had recognised the blurred one. It hadn’t recognised the regenerated one.

I ran both through Fourteen. The blurred rose scored **6.26** and the regenerated one **6.68**. Both passed. Try putting the threshold anywhere you like between those two numbers. You’ll keep the wrong one.

**But what’s interesting about this for me is that you can put a droplet back on a petal without putting back the particular arrangement of pixels that made up that droplet.** 
The regenerated rose had 87.5% of the original fine-detail contrast. When we lined up the two pictures and compared that detail point by point, the correlation was only 0.14.

In the little flower below, we put in a mark of our own to illustrate it. 

![An illustration of a flower with a simulated mark. Blurring preserves some of the mark. Redrawing the flower from the same description recreates the petals without the mark.](figures/blur_vs_regeneration.gif)

*The percentages are for the mark in this drawing. We have no way of measuring how much SynthID was left in the rose.*

I got much the same result with a portrait. The JPEG returned by a scraping service scored **8.52** with Fourteen and got a negative SynthID check. 
For comparison, I could make quite a mess of a forest scene with ordinary edits and Google still picked up SynthID in all five versions. It’s remarkably robust to [everyday changes such as cropping and compression](https://deepmind.google/models/synthid/). You can see just how far Google pushed this in [their own tests](results/README.md#the-rose-the-portrait-and-the-five-dots).

Perhaps **the zigzag is a trace of the way the watermark gets put into the picture**. The loudest part of the pattern could be the part that changes least when the message changes. What I can show so far is that it helps me recognise pictures from the Google pipelines we tested.

---
A few other repos I want to mention.

In November 2025 I was building my first SynthID classifier. Editing images in Photoshop revealed faint banding, so I looked at the colour channels. Testing a few methodologies, I tried to pull it out with ICA, unmixing the a* and b* channels to see if the banding behaved like a separate source. One component came out with the bands running cleanly across the backdrop, apart from the picture itself. I tested a few more things, but since I disagreed with removal, this stayed private. A few months later, coming back to this, I added the wide phase search based on the hint from my ICA analysis.

Recently, when checking which works had appeared in relation to this, I found Alosh Denny's reverse-SynthID, started in December 2025. That's very close to my original project, so he seems to have arrived at the phase results before me, and from a different angle. He was checking them on pure black and pure white outputs. [reverse-SynthID](https://github.com/aloshdenny/reverse-SynthID) 

Finding similar fingerprints from a few independent starting points probably isn't surprising, given that Fourier transforms, phase, wavelets, averaging, and independent component analysis (ICA) are textbook signal processing.

Nevertheless, I want to mention this.

I was also pretty curious how the detector would do on my test set, so I tested it on the same images as Fourteen (images it wasn't tuned for!). It reached an F1 of about 0.2, against about 0.9 for Fourteen. His codebook expects the waves at fixed positions for a few known image sizes, so after resizing, cropping or recompression, they are no longer at expected positions, and it flagged control images about as often as Gemini ones (Fourteen first estimates each image's scale and shift, then compares the phases)

Another work I found is wiltodelta's remove-ai-watermarks.
[remove-ai-watermarks](https://github.com/wiltodelta/remove-ai-watermarks)

It uses frozen models and fresh test sets, checks against Google's official check, and writes up what didn't work. You can learn a lot from how it tests things, and it's extremely well documented.

Both projects aim to remove the mark, and that's where my views are different.

When I cut the five strongest waves to under 1% of their strength, Google still detected SynthID. This pattern is perhaps a fingerprint of how Gemini produces its images, and it can be used as an alternative detector (although still much more fragile than the original check). But these waves aren't the watermark itself, and scrubbing them doesn't scrub SynthID. 

**My personal goal is understanding better ways for provenance to survive.**

---

I ran this analysis with the help of models from OpenAI and Anthropic, as well as shortened/titghtened up my description of the analysis. 
[^count]: The [original analysis](https://github.com/vitotitto/synthid-fingerprint-analysis) reports roughly 60 images per class.
