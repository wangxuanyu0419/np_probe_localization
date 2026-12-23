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

Code: `probe_loc/ephys_atlas/reference.py`, `grid.py`, `build.py`, `build_cli.py`, `fetch_atlas.py`. The atlas (also
called the template) of this package is `brainwide_v1`. It covers the whole mouse brain. The file is attached to the
release and is not in git; the package holds its description
(`probe_loc/data/atlas/brainwide_v1/ephys_atlas_brainwide_v1.json`). This section describes how it was made. For its
source and licence see the [README](../README.md#the-reference-atlas).

### Source data

The source is the data published with the article on the electrophysiological atlas of the International Brain
Laboratory (IBL): Saguy A, Yu H, Rai P, et al., International Brain Laboratory, "An electrophysiological atlas of the
mouse brain", bioRxiv 2026, [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144). We used release
`2026_W50`. It has one row per recording channel, with the features of the signal and the position from histology. No
other recordings are merged into the atlas.

| Step | Channels | Insertions |
|---|---|---|
| All rows of the release | 402,816 | 1,049 |
| On the IBL list of rejected insertions (level L3) | -35,712 | -93 |
| Dead channels | -4,891 | |
| Noisy channels | -527 | |
| **Used** | **361,686** | **956** |

Channels that IBL labelled as "outside the brain" stay in the table (2,815). Of the used channels, 353,358 lie in the
brain according to histology and 8,328 outside it ("void").

The list of rejected insertions is older (`2026_W42`) than the tables (`2026_W50`). Insertions that were added in between
were not screened.

The brain area of a channel can be looked up in the Allen CCF at its position. This gives exactly the area in the
IBL table for 88.7 % of all used channels, and for 92.2 % if a distance of one voxel is allowed. After the merging of
cortical layers and of the strata of CA1, CA2 and CA3 (below), the two areas agree for 95.9 % of the channels, and in
the hippocampal formation for 97.2 %.

### Features

The atlas has 57 features. Extreme values are limited to the 0.5 % and 99.5 % quantiles. Amplitudes are stored as
decibels and rates as logarithms, so that their distribution is closer to a bell curve.

### Grid

The voxel centres of `brainwide_v1` lie every 100 µm over the whole Allen CCF volume on one side of the midline: AP 0 to
13.2 mm, DV 0 to 8 mm and ML 0 to 5.7 mm, in all 133 x 81 x 58 = 624,834 voxels, of which 256,033 are in the brain.
Every brain voxel lies inside this box. The other hemisphere is mirrored onto this one, for the channels and for every
position that is looked up.

### Brain areas

Each voxel gets the area of the Allen annotation at its centre. Cortical layers are merged into their area (`PL1` and
`PL5` into `PL`). The strata of the hippocampal fields CA1, CA2 and CA3 are the layers of these fields, and they are
merged in the same way (for example `CA1so`, `CA1sr` and `CA1slm` into `CA1`). This holds for the channels, the voxels
and the targets.

The parent of a structure is read from its path in the structure tree. The parent field of brainglobe-atlasapi 3.0.2 is
wrong for 24 layers of SSp-un, VISa, VISli and VISpor, whose layers were therefore not merged in version 0.2. Correcting
this changes the area of 2,236 voxels (0.87 % of the brain). It does not improve the prediction of held-out insertions
(mean R² in the isocortex 0.157 instead of 0.158); it is kept because it follows the rule of the method.

**Why the CA strata are merged.** Channels and voxels should carry the same names. The IBL tables label channels `CA1`,
`CA2` or `CA3`, never with a stratum. By their position, 22,254 of the 402,816 channels of the release (5.5 %) lie in one
of these strata. With the strata as areas of their own, none of these channels had the same name as its voxel, and in
these voxels every channel counted as a channel of another area. After the merge 21,664 of the 22,254 have the same name,
and the share with the same name over all channels of the release rises from 90.5 % to 95.9 %. The merge changes the area
of 7,382 voxels (2.9 % of the brain), and only these voxels get other values.

**Effect on the prediction of held-out insertions.** The merge was not made to improve the prediction, and its effect is
small and mixed. The values are means over the 57 features, without and with the merge.

| Region | R², atlas | Shape, atlas | Mean squared error in predicted SDs |
|---|---|---|---|
| Whole brain | 0.379 to 0.380 | 0.291 to 0.291 | 1.18 to 1.19 |
| Hippocampal formation | 0.237 to 0.240 | 0.132 to 0.128 | 1.26 to 1.30 |

In the hippocampal formation the predicted SDs are therefore further from the ideal of 1 than without the merge. The area
mean gains more than the atlas there (R² 0.119 to 0.136).

### Mean and spread per voxel

The expected value in a voxel is a weighted mean of the channels around it. Three rules set the weights.

1. **Distance.** A Gaussian with a width of $h$ = 300 µm, cut at $3h$.
2. **Area.** Channels in another brain area than the voxel count with the factor $\lambda$ = 0.3.
3. **One probe is not many probes.** Channels of one insertion are similar. If $S$ is the sum of weights 1 and 2 over the
   channels of one insertion, the whole insertion gets the weight

```math
u = 1 - e^{-S/s_0}, \qquad s_0 = 0.1\,\sqrt{2\pi}\,h\,e^{-0.5} = 45.6 \quad (h\ \text{in µm})
```

$U=\sum u$ is then the effective number of insertions at the voxel (`n_eff` in the file). Where $U$ is small, the
estimate is drawn towards the mean of the brain area:

```math
\mu = \frac{U\,m + \kappa\,\mu_\text{area}}{U+\kappa}, \qquad
v = \frac{\nu\,v_\text{local} + \kappa\,v_\text{area}}{\nu+\kappa}, \qquad
\nu = U - \frac{\sum u^2}{U}, \qquad \kappa = 0.5
```

Here $m$ and $v_\text{local}$ are the weighted mean and variance around the voxel. If $\nu$ is 0.001 or less, $v_\text{local}$ is set to 0,
because one insertion alone gives no variance. The area mean is drawn in the same
way to the mean of the larger division (for example, the isocortex) and that one to the global mean, with the strength 3.
An area without any channel gets the values of its division.

Three details are needed to reproduce the area, division and global values exactly. Each insertion counts with the weight
min(1, $n$/10), where $n$ is the number of its valid channels there. The mean is drawn to the next level with the sum of
these weights, the variance with that sum minus 1. The values `global_sd` and `outside_sd` in the file already contain
the lower limit of the SD that is given below ($0.15\,\sigma_\text{global}$); $\sigma_\text{global}$ itself does not.

The SD used for the comparison with a recording also contains the uncertainty of the mean and a lower limit:

```math
\sigma = \sqrt{v\left(1+\frac{1}{U+\kappa}\right) + (0.15\,\sigma_\text{global})^2}
```

Voxels outside the brain get one common distribution, estimated from the 8,328 void channels of 253 insertions.

### Choice of the constants

$h$, $\lambda$ and $\kappa$ were **not** chosen with the whole-brain atlas. They were chosen in the frontal region and
reused. For this, a smaller atlas `frontal_v1` (AP +0.5 to +3.3 mm from bregma, up to 2 mm from the midline; it can be
built with `--region frontal_v1`) was built, and one insertion at a time was left out and predicted from the others, for
118 insertions. The search covered $h$ = 100, 150, 200, 300 µm; $\lambda$ = 1, 0.3, 0.1; $\kappa$ = 0.5, 2, 8. The
chosen $h$ is the largest value that was tried, so an even smoother atlas might be better. The best setting is only
slightly better than others (mean score 0.2135; best score with $h$ = 200 µm: 0.211). The other constants are fixed by
the method. It is not known whether other values would be better in other regions.

### Comparison with the frontal atlas

The builder was made general for any region. With the old structure tree it reproduces the earlier `frontal_v1` exactly
(all differences of mean, SD, `n_eff` and of the leave-one-out R² are 0). With the corrected tree only the numbering of
the areas changes.

`brainwide_v1` and `frontal_v1` share 30,495 voxels in the brain. There `n_eff` is identical. The mean differs a little,
because the area and global means now use the whole brain: in units of the SD of `frontal_v1`, the median absolute
difference is 0.003 and the 95th percentile 0.037 for the typical feature (median over the 57 features; the largest
feature: 0.014 and 0.085). The largest single difference is 0.92 SD. The SD differs by 1.1 % in the
median over all voxels and features; the largest difference is a factor of 2.3.

### How well the atlas predicts

Each of the 956 insertions was left out in turn and predicted from the others, in bins of 100 µm along its track (36,368
bins in the brain). R² is the share of the variation of a feature that is explained (1 = perfect, 0 = no better than the
global mean). "Shape" compares only the profile along the track, after the mean of each insertion is removed. "Area mean"
predicts each bin from its brain area alone.

| Feature | R², atlas | R², area mean | Shape, atlas | Shape, area mean |
|---|---|---|---|---|
| Mean of all 57 features | 0.380 | 0.329 | 0.291 | 0.228 |
| LF-band signal strength | 0.677 | 0.600 | 0.619 | 0.505 |
| AP-band signal strength (default) | 0.518 | 0.490 | 0.335 | 0.289 |
| Spike rate (default) | 0.182 | 0.163 | 0.163 | 0.140 |
| Spike polarity (default) | 0.138 | 0.083 | 0.139 | 0.111 |
| Similarity to neighbouring channels | 0.561 | 0.525 | 0.339 | 0.268 |

The next table splits this by the major divisions of the brain, together with the coverage. "Above 1" and "above 3" are
the shares of the brain voxels of the division with `n_eff` (median over the features) above 1 and above 3. R² is taken
within the bins of the division, so it does not count differences between divisions. The mean over all 57 features is
given for the atlas and for the area mean.

| Division | Above 1 | Above 3 | Insertions scored | R², atlas | R², area mean | Shape, atlas | Shape, area mean |
|---|---|---|---|---|---|---|---|
| Whole brain | 85 % | 59 % | 956 | 0.380 | 0.329 | 0.291 | 0.228 |
| Isocortex | 84 % | 52 % | 512 | 0.157 | 0.109 | 0.089 | 0.010 |
| Hippocampal formation (HPF) | 97 % | 80 % | 391 | 0.240 | 0.136 | 0.128 | 0.003 |
| Olfactory areas (OLF) | 52 % | 19 % | 118 | 0.188 | 0.096 | 0.091 | 0.002 |
| Cortical subplate (CTXsp) | 99 % | 63 % | 76 | 0.088 | 0.017 | 0.123 | 0.006 |
| Striatum (STR) | 97 % | 85 % | 209 | 0.150 | 0.066 | 0.120 | 0.056 |
| Pallidum (PAL) | 96 % | 77 % | 85 | 0.091 | 0.043 | 0.087 | 0.018 |
| Thalamus (TH) | 100 % | 98 % | 284 | 0.174 | 0.124 | 0.185 | 0.088 |
| Hypothalamus (HY) | 79 % | 38 % | 91 | 0.139 | 0.072 | 0.099 | 0.009 |
| Midbrain (MB) | 97 % | 83 % | 279 | 0.163 | 0.097 | 0.166 | 0.088 |
| Hindbrain (HB) | 89 % | 57 % | 184 | 0.175 | 0.121 | 0.133 | 0.067 |
| Cerebellum (CB) | 78 % | 42 % | 137 | 0.052 | 0.029 | 0.031 | 0.015 |
| Fiber tracts | 81 % | 61 % | 542 | 0.284 | 0.221 | 0.116 | -0.008 |
| Ventricular systems (VS) | 93 % | 77 % | 111 | -0.051 | 0.007 | 0.034 | -0.122 |
| Other | 79 % | 54 % | 28 | -0.799 | -0.309 | 0.059 | 0.000 |

The default features within each division (R² of the atlas; in brackets R² of the shape):

| Division | AP-band signal strength | Spike rate | Spike polarity |
|---|---|---|---|
| Isocortex | 0.075 (0.039) | 0.123 (0.130) | 0.097 (0.126) |
| HPF | 0.059 (0.021) | 0.065 (0.063) | 0.031 (0.061) |
| OLF | 0.205 (0.209) | 0.062 (-0.010) | 0.085 (0.025) |
| CTXsp | -0.094 (0.041) | 0.025 (0.003) | -0.016 (0.005) |
| STR | 0.134 (0.178) | 0.065 (0.027) | 0.116 (0.056) |
| PAL | 0.065 (0.024) | -0.024 (-0.014) | -0.009 (0.045) |
| TH | 0.254 (0.176) | 0.070 (0.039) | 0.011 (0.075) |
| HY | 0.343 (-0.086) | 0.153 (0.040) | 0.145 (0.067) |
| MB | 0.232 (0.198) | 0.097 (0.068) | 0.006 (0.035) |
| HB | 0.342 (0.302) | 0.075 (0.053) | 0.109 (0.060) |
| CB | 0.120 (0.090) | 0.016 (0.014) | 0.035 (0.026) |
| Fiber tracts | 0.535 (0.176) | 0.114 (0.054) | 0.068 (0.049) |
| VS | -0.172 (-0.022) | -0.408 (-0.008) | -0.160 (0.016) |
| Other | -0.317 (-0.059) | -1.540 (-0.095) | -0.510 (0.046) |

What this shows:

- The atlas does better than the area mean for all 57 features, both in absolute value and in shape. The gain is modest.
- Much of the overall R² comes from differences between divisions. Within a division R² is low. For all three
  default features it is below zero in the ventricular systems and in the small group of other structures. It is also
  slightly below zero for some of them in the cortical subplate and the pallidum, and close to zero for spike rate and
  polarity in the cerebellum.
- The predicted SDs are somewhat too narrow for insertions that the atlas has not seen: the mean squared error in units
  of the predicted SD is 1.19 (mean over the features; ideal: 1), and 1.54 for the spike polarity.
- Only the insertion itself is left out. Other probes of the same animal stay in the atlas, so the values may be
  optimistic. The limits for extreme values (0.5 % and 99.5 % quantiles) are also those of the full data set. In a check
  with three insertions left out, new limits changed the mean by less than 0.0005 global SD at 200 voxels near them.
- R² describes how well signals are predicted. It is not the accuracy of localisation.

The best feature, the LF-band signal strength, cannot be used at present ([section 2](#which-features-are-comparable)).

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
each feature. The position of these recordings in the brain was itself only an estimate. The choice was not repeated for
other regions.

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
the planned point, by about 18 µm for each 100 µm of height at a tilt of 10°. That is **170 to 380 µm in the frontal
region named above** (elsewhere the height and the shift differ),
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
plan itself fails this rule, the tool stops with an error. The grid of `brainwide_v1` holds every brain voxel, so with
this atlas the rule does not reject positions in the brain, and it says nothing about how much data a voxel has. A point
in front of, behind, below or beside the box gets the global distribution, and a point above it the "outside"
distribution.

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
`probe_loc/data/calibration/`.

**These values were calibrated with the frontal atlas `frontal_v1`.** The package now uses `brainwide_v1` with the same
values. They have not been recalibrated, and the accuracy outside the frontal cortex has not been measured. The file that
holds the values says itself that they are not valid for other atlases; they are a provisional setting until the test
with probes across the brain is done ([roadmap.md](roadmap.md)).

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
Cortical layers are merged into their area, for example `PL1` and `PL5` into `PL`, and the strata of CA1, CA2 and CA3
into their field. With several targets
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
3. The planned entry point is applied at the top of the atlas volume, well above the brain (1.0 to 2.2 mm in the frontal
   cortex). The plan of a tilted
   probe must be corrected by hand ([section 3](#3-geometry-and-coordinates)).
4. Bregma is 44 µm beside the middle of the atlas. A plan in the right hemisphere is placed 88 µm more medial than an IBL
   channel with the same ML, a plan in the left hemisphere 88 µm more lateral ([section 3](#3-geometry-and-coordinates)).
5. The placement of a four-shank probe has never been validated against histology.
6. The factor for four shanks is not calibrated.
7. With the defaults for four shanks, the recording informs mainly the depth. AP, ML and the angles stay close to the plan.
8. The accuracy and the temperature were determined with the frontal atlas `frontal_v1`, not with `brainwide_v1`.
9. The constants of the smoothing were chosen in the frontal region only, and the chosen width is at the edge of the values
   that were tried.
10. The prior is Gaussian and its SDs are assumptions. A systematic error of the surgery is not described by it.
11. The feature code was not compared with the original IBL code on the same raw data.
12. LF features are not usable with short recorded blocks, although they carry most of the information in the IBL data.
13. The measurement noise was estimated on recordings of one set-up.
14. The atlas has little data in parts of the brain, and the tool does not warn about it
    ([where data is thin](../README.md#where-data-is-thin)).
