# Methods

The tool answers one question: given the surgical plan and a set of short recordings, where can the probe be? This page
describes each step and lists the constants in the code. For the accuracy see [validation_ibl.md](validation_ibl.md).

1. [The reference atlas](#1-the-reference-atlas)
2. [Features of the recording](#2-features-of-the-recording)
3. [Geometry and coordinates](#3-geometry-and-coordinates)
4. [Prior: the surgical plan](#4-prior-the-surgical-plan)
5. [Likelihood: comparison with the atlas](#5-likelihood-comparison-with-the-atlas)
6. [Temperature](#6-temperature)
7. [Posterior sampling](#7-posterior-sampling)
8. [Area probability per site](#8-area-probability-per-site)
9. [Choice of the channels](#9-choice-of-the-channels)
10. [Known weaknesses of the method](#10-known-weaknesses-of-the-method)

## 1. The reference atlas

Code: `probe_loc/ephys_atlas/reference.py`, `grid.py`, `build.py`, `build_cli.py`. The atlas file is not included
([README](../README.md#the-reference-atlas)).

### Source data

The source is the electrophysiological atlas of the International Brain Laboratory (IBL),
[doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144), release `2026_W50`. It has one row per
recording channel, with the features of the signal and the position from histology.

| Step | Channels | Insertions |
|---|---|---|
| All rows of the release | 402,816 | 1,049 |
| On the IBL list of rejected insertions (level L3) | -35,712 | -93 |
| Dead channels | -4,891 | |
| Noisy channels | -527 | |
| **Used** | **361,686** | **956** |

Channels that IBL labelled as "outside the brain" stay in the table (2,815). 8,328 of the used channels lie outside the
brain according to histology ("void").

The list of rejected insertions is older (`2026_W42`) than the tables (`2026_W50`). Insertions that were added in between
were not screened.

The brain area of a channel can be looked up in the Allen CCF at its position. This gives exactly the area in the
IBL table for 88.7 % of all used channels, and for 95.9 % of the 37,042 channels in the atlas region. If a distance of one
voxel is allowed, the shares are 92.2 % and 98.4 %.

### Features and region

The atlas has 57 features. Extreme values are limited to the 0.5 % and 99.5 % quantiles. Amplitudes are stored as
decibels and rates as logarithms, so that their distribution is closer to a bell curve.

The grid `frontal_v1` covers AP +0.5 to +3.3 mm from bregma and up to 2 mm from the midline, from 0.5 mm above the brain
down to its lowest point. A voxel is 100 µm wide; the grid has 29 x 73 x 21 = 44,457 voxels. Channels up to 1 mm outside
this region also contribute. This gives 68,811 channels from 209 insertions. Left and right hemisphere are folded onto
each other.

### Mean and spread per voxel

The expected value in a voxel is a weighted mean of the channels around it. Three rules set the weights.

1. **Distance.** A Gaussian with a width of $h$ = 300 µm, cut at $3h$.
2. **Area.** Channels in another brain area than the voxel count with the factor $\lambda$ = 0.3.
3. **One probe is not many probes.** Channels of one insertion are similar. If $S$ is the sum of weights 1 and 2 over the
   channels of one insertion, the whole insertion gets the weight

```math
u = 1 - e^{-S/s_0}, \qquad s_0 = 0.1\,\sqrt{2\pi}\,h\,e^{-0.5} = 45.6 \quad (h\ \text{in µm})
```

$U=\sum u$ is then the effective number of insertions at the voxel. Where $U$ is small, the estimate is drawn towards the
mean of the brain area:

```math
\mu = \frac{U\,m + \kappa\,\mu_\text{area}}{U+\kappa}, \qquad
v = \frac{\nu\,v_\text{local} + \kappa\,v_\text{area}}{\nu+\kappa}, \qquad
\nu = U - \frac{\sum u^2}{U}, \qquad \kappa = 0.5
```

Here $m$ and $v_\text{local}$ are the weighted mean and variance around the voxel. The area mean is drawn in the same
way to the mean of the larger division (for example, the isocortex) and that one to the global mean, with the strength 3. The
SD used for the comparison with a recording also contains the uncertainty of the mean and a lower limit:

```math
\sigma = \sqrt{v\left(1+\frac{1}{U+\kappa}\right) + (0.15\,\sigma_\text{global})^2}
```

Voxels outside the brain get one common distribution, estimated from 1,969 void channels of 48 insertions.

### Choice of the constants, and how well the atlas predicts

$h$, $\lambda$ and $\kappa$ were chosen by leaving out one insertion at a time and predicting it from the others, for 118
insertions. The search covered $h$ = 100, 150, 200, 300 µm; $\lambda$ = 1, 0.3, 0.1; $\kappa$ = 0.5, 2, 8. The chosen
$h$ is the largest value that was tried, so an even smoother atlas might be better. The best setting is only slightly better
than others (mean score 0.2135; best score with $h$ = 200 µm: 0.211).

The table shows how much of the variation of a feature the atlas explains in insertions that it has not seen (R², 1 =
perfect, 0 = no better than the global mean). "Shape" compares only the profile along the track, after the mean of each
insertion is removed.

| Feature | R² | R² of the shape |
|---|---|---|
| Mean of all 57 features | 0.242 | 0.185 |
| Same, if only the mean of the brain area is used | 0.177 | 0.098 |
| LF-band signal strength | 0.625 | 0.447 |
| AP-band signal strength (default) | 0.270 | 0.246 |
| Spike rate (default) | 0.119 | 0.099 |
| Spike polarity (default) | 0.145 | 0.165 |
| Similarity to neighbouring channels | 0.290 | 0.361 |

The predicted SDs are slightly too narrow for insertions that the atlas has not seen: the mean squared error in units of the
predicted SD is 1.14 (median over the features; ideal: 1).

The default features carry a modest amount of information. The best one, the LF-band signal strength, cannot be used at
present ([section 2](#which-features-are-comparable)).

## 2. Features of the recording

Code: `probe_loc/ephys_atlas/features.py`, `dsp.py`, `feature_spec.py`. Many functions are ported from IBL code
([THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).

From each file the tool takes 5 snippets of 5 s, spread over the recording without the first and last 10 s. All steps are
done for each shank separately. The value of a channel is the median over the snippets (for the spike rate, the mean).

**AP band** (spikes):

1. High-pass filter at 300 Hz (Butterworth, 3rd order, forward and backward).
2. Dead channels, noisy channels and channels outside the brain are detected.
3. The small time differences between channels, caused by the converter on the probe, are removed.
4. Dead and noisy channels are filled in from their neighbours.
5. The median over the channels of the shank is subtracted at each time point.

**LF band** (slow signals): low-pass filter at 1 kHz, reduction to 2.5 kHz, band-pass 0.5 to 300 Hz, median subtracted.

| Default feature | Name in the atlas | Definition |
|---|---|---|
| Signal strength | `rms_ap_db` | Root mean square of the AP band in decibels relative to 1 V |
| Spike rate | `spike_rate_log10` | log10(rate + 0.1), rate in spikes per second. A spike is a peak of at least 4 times the root mean square that is the largest within 11 samples and 150 µm |
| Spike polarity | `polarity` | Mean sign of the spikes, -1 = all negative, +1 = all positive |

A fourth feature, `cor_ratio`, describes how similar a channel is to channels within 80 µm. It is computed, but not used
by default.

### Which features are comparable

A feature can only be used if it means the same in the recording and in the atlas. The IBL probes (Neuropixels 1.0)
have one shank, and 3.84 mm of it were recorded at once. A depth sweep with a four-shank probe and the "All Shanks" presets
records only 0.72 mm per shank at once. The subtracted median of such a short block contains much of the slow signal itself. LF
features therefore differ for technical reasons, and they are left out by default.

**How the default features were chosen.** A small number of unpublished Neuropixels 2.0 recordings was compared with the
IBL channels in the medial frontal cortex. Fixed rules judged the level, the spread and the shape of the depth profile of
each feature. The position of these recordings in the brain was itself only an estimate.

- **Signal strength:** the level in Neuropixels 2.0 recordings differs clearly from the IBL data. The feature is usable only
  with an offset per probe, which the model fits ([section 5](#5-likelihood-comparison-with-the-atlas)).
- **Spike rate:** level and spread agree. The depth profile could not be judged, because it varies too much between the IBL
  probes themselves.
- **Spike polarity:** level, spread and profile agree well enough.
- **Similarity (`cor_ratio`):** the depth profile narrowly failed the rule. The feature is therefore optional.

These rules are a starting point and not a validation.

The file `feature_spec.py` lists 63 quantities of the IBL tables. One is computed with the same definition (`rms_ap_db`),
31 are computed with known differences that are described there, and 31 are not computed, among them the spike-shape
features. The feature code was never compared with the original IBL code on
the same raw data.

## 3. Geometry and coordinates

Code: `probe_loc/atlas.py`, `trajectory.py`, `geometry.py`.

**Brain coordinates.** The Allen CCF at 10 µm (`allen_mouse_10um` of BrainGlobe) has the axes AP, DV, ML, counted from the
front, top and right corner of the volume. A larger ML index is further to the left. Bregma is placed at AP 5400, DV 332,
ML 5739 µm, the value used by the IBL.

**The midline.** The middle of the volume is at ML 5695 µm, so bregma lies 44 µm to the left of it. The tool does not
correct this difference. The IBL counts ML in the other direction (CCF ML = 5739 + x, with x positive to the right). The
reference atlas was built, and the accuracy test was made, with the IBL convention. The two conventions place the same plan
at different distances from the middle. Example for a planned ML of 1200 µm:

| Hemisphere | This tool | IBL convention | Difference |
|---|---|---|---|
| right | 1156 µm from the middle | 1244 µm | the tool is 88 µm more medial |
| left | 1244 µm from the middle | 1156 µm | the tool is 88 µm more lateral |

This matters for medial targets such as PL and ACAd. If your ML was measured from the midline of the brain, the tool places
the probe 44 µm too medial in the right hemisphere and 44 µm too lateral in the left hemisphere. The output file
`placement_posterior.json` states the distance for each run.

**Probe.** The four shanks are one rigid body, 250 µm apart. The tip is 217 µm below the lowest site. Three angles turn
the probe in the order yaw, pitch, roll:

- yaw turns the row of shanks around the vertical axis (0 = row of shanks in medio-lateral direction);
- a positive pitch moves the tip to the front;
- a positive roll moves the tip towards a larger ML index, which is towards the midline for a probe in the right
  hemisphere.

**Entry point.** The planned AP and ML are applied at the top of the atlas volume (DV 0), and the probe is lowered from there
along its axis. For a vertical probe this makes no difference. The top of the volume is far above the brain: 1.0 to 2.2 mm
above the first brain voxel for AP +1.0 to +3.0 mm and ML 0.3 to 1.2 mm. A tilted probe therefore meets the brain beside
the planned point, by about 18 µm for each 100 µm of height at a tilt of 10°. That is **170 to 380 µm in this region**,
as large as the uncertainty that the prior allows (SD 300 µm for AP, 200 µm for ML), or larger. Correct AP and ML in the animal file if your
probe is tilted ([how to do it](../configs/animals/README.md#tilted-probes)).

**Depth.** The insertion depth is measured along the probe from the brain surface to the tip. By default it is counted from
the shank that touches the brain first (`--depth-reference first_contact`). A site at the height $y$ above the lowest
site lies at the distance $c\,(d-y)$ below the surface point. Here $d$ is the insertion depth minus 217 µm, and
$c$ is the depth scale.

## 4. Prior: the surgical plan

The prior is a Gaussian around the plan, independent for each parameter:

| Parameter | Centre | SD |
|---|---|---|
| AP position | plan | 300 µm |
| ML position | plan | 200 µm |
| Yaw | 0° | 10° |
| Pitch | plan | 3° |
| Roll | plan | 3° |
| Brain surface above the lowest site ($d$) | plan | 300 µm |
| Depth scale ($c$) | 1 | 0.07 |

The depth scale allows for a brain that is smaller or larger than the atlas, or compressed. The SDs are assumptions about
the accuracy of a surgery. They were not measured. Change them with `--prior-sd`, for example `--prior-sd ap_um=200`.

## 5. Likelihood: comparison with the atlas

Code: `probe_loc/ephys_atlas/likelihood.py`, `observation.py`.

The channels are grouped in bins of 100 µm along each shank, and each bin gets the median of its channels. Dead and noisy
channels are left out. For a candidate position, the atlas predicts the mean $\mu_{bf}$ and the SD of the feature $f$ in the
bin $b$. The measured value $y_{bf}$ is described by

```math
y_{bf} = a_f + \mu_{bf} + s_{bf}\,\varepsilon, \qquad \varepsilon \sim t_{4}, \qquad
s_{bf} = \sqrt{\sigma_{bf}^2 + \tau_f^2}
```

- $t_4$ is the Student distribution with 4 degrees of freedom. It tolerates single extreme values.
- $\tau_f$ is the measurement noise, estimated from repeated Neuropixels 2.0 recordings of the same sites: 0.332 dB for
  the signal strength, 0.0896 for the spike rate, 0.166 for the polarity (0.0121 for `cor_ratio`).
- $a_f$ is one offset per feature for the whole probe. It absorbs a general difference in level between your recording and
  the IBL recordings. Its value is computed directly, with a weak Gaussian prior of SD $\tau_a$ = 3 times the global SD of the
  feature, and from the bins inside the brain only:

```math
a_f = \frac{\sum_b (y_{bf}-\mu_{bf})/s_{bf}^2}{\sum_b 1/s_{bf}^2 + 1/\tau_a^2}
```

With `--nuisance offset_gain` a gain per feature is fitted too (prior 1 ± 0.3, limited to 0.2 to 3).

**Outside the brain.** Above the brain surface the tissue model does not apply. Sites more than 1.5 mm above the planned
surface are certainly outside. Their median and spread describe "outside" in your recording, and they are not used a second
time to score positions. If there are fewer than 3 such bins, the "outside" distribution of the atlas is used.

This assumes that sites just above the brain look like sites far above it. In a chronic implant this can be wrong: dura,
regrown tissue, silicone, agar or cement may lie directly above the brain. The estimated surface is then misplaced, and all
sites move with it. The depth is what the recording mainly informs, so this is the main way in which the estimate can
fail. Check the figures `figures/profile_*.png`: the signal should change at the estimated surface.

**Edge of the atlas.** A candidate is rejected if less than 80 % of its bins in the brain lie inside the atlas grid. If the
plan itself fails this rule, the tool stops with an error.

## 6. Temperature

Neighbouring bins and different features are not independent. If they were counted as independent evidence, the result would
be far too certain. The log-likelihood is therefore divided by a constant $T$, the temperature:

```math
p(\theta \mid y) \;\propto\; p(\theta)\; L(y \mid \theta)^{1/T}
```

$\theta$ stands for the seven parameters of the prior. For one shank, $T$ = 8 was found on one half of the IBL test
insertions: the smallest value for which the 68 % and 95 % intervals contain the truth about as often as they should (within
0.03). See [validation_ibl.md](validation_ibl.md#how-the-temperature-was-chosen).

For four shanks the tool uses $T = 4 \times 8 = 32$. This treats the four shanks as if they carried no more evidence than
one. **This factor is an assumption, not a calibrated value**, because no four-shank probe with known position was
available. `--shank-redundancy none` uses $T$ = 8 and gives a narrower result.

Other combinations of features use a value calibrated for a broader group of features. The table is in
`probe_loc/data/calibration/`. These values belong to the atlas `frontal_v1` and should be calibrated again for another atlas.

## 7. Posterior sampling

Code: `probe_loc/ephys_atlas/localize.py`. The posterior is computed with weighted random samples (adaptive importance
sampling):

1. Draw 6000 positions from the prior and compute their likelihood.
2. Fit a Gaussian to the weighted samples, make it 1.5 times wider, and draw 4000 new positions. Do this at least twice.
3. The temperature is lowered step by step, so that the effective number of samples stays at 300 or more. Repeat until the
   final temperature is reached (at most 15 stages).
4. Give each sample from all stages its correct weight.

The random numbers start from a fixed seed (`--seed`, default 0), so a run can be repeated exactly.

## 8. Area probability per site

2000 positions are drawn from the posterior. For each of them, every one of the 5120 sites is placed in the Allen CCF at
10 µm and its area is looked up. The share of the 2000 positions in which a site lies in an area is its probability.
Cortical layers are merged into their area, for example `PL1` and `PL5` into `PL`. With several targets
(`--targets PL ILA`) the probabilities are added.

The lookup does not distinguish the hemispheres. If a position crosses the midline, the same area on the other side
counts as target.

## 9. Choice of the channels

Code: `probe_loc/channel_map/`. Every site belongs to exactly one channel, and a channel can reach 13 or 14 sites, 3 or 4 on
each shank ([channel_map.md](channel_map.md)).

- **Layout `free`.** Each channel takes its site with the highest target probability. The channels do not compete for sites,
  so this simple rule gives the largest possible expected number of target sites. If two sites have the same probability, the one
  whose neighbours within 150 µm are more likely in the target wins, then the one closer to the target depth of the shank, then
  the deeper one.
- **Layout `blocks`.** Each shank gets one unbroken run of blocks of 48 sites (360 µm). This is easier to sort and
  to compare over days. The best layout of this kind is found exactly by dynamic programming. The 13 "All Shanks" presets of
  Open Ephys belong to this class, so the result is never worse than the best preset.

With `--n-channels N`, only the best N channels are counted as target channels. The file always contains 384 channels.

## 10. Known weaknesses of the method

They are listed here and not hidden in the code. They may change in later versions ([roadmap.md](roadmap.md)).

1. The depth depends on recognising the brain surface. Tissue or material directly above the brain that does not look like
   the sites far above it can misplace the surface ([section 5](#5-likelihood-comparison-with-the-atlas)).
2. Hemispheres are not distinguished. A target share near the midline can be too high, and a placement in the wrong
   hemisphere is not rejected.
3. The planned entry point is applied at the top of the atlas volume, 1.0 to 2.2 mm above the brain. The plan of a tilted
   probe must be corrected by hand ([section 3](#3-geometry-and-coordinates)).
4. Bregma is 44 µm beside the middle of the atlas. A plan in the right hemisphere is placed 88 µm more medial than an IBL
   channel with the same ML, a plan in the left hemisphere 88 µm more lateral ([section 3](#3-geometry-and-coordinates)).
5. The placement of a four-shank probe has never been validated against histology.
6. The factor for four shanks is not calibrated.
7. With the defaults for four shanks, the recording informs mainly the depth. AP, ML and the angles stay close to the plan.
8. The atlas covers only the medial frontal cortex.
9. The width of the smoothing of the atlas is at the edge of the values that were tried.
10. The prior is Gaussian and its SDs are assumptions. A systematic error of the surgery is not described by it.
11. The feature code was not compared with the original IBL code on the same raw data.
12. LF features are not usable with short recorded blocks, although they carry most of the information in the IBL data.
13. The measurement noise was estimated on recordings of one set-up.
