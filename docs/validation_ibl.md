# Accuracy test on held-out IBL probes

> **All numbers on this page were obtained with the frontal template `frontal_v1`, not with the whole-brain template
> `brainwide_v1` that the package uses now.** The temperature $T$ = 8 was chosen with `frontal_v1` and has not been
> recalibrated. The accuracy with `brainwide_v1` has not been measured, neither in the frontal cortex nor elsewhere. An
> accuracy test with randomly chosen IBL probes across the brain is planned next ([roadmap.md](roadmap.md)).

**Result.** With the default features and offset, for one shank and at the temperature 8, the recording reduces the median position error per channel from 528 to 446 µm in
probes that were not used for calibration. The choice of channels becomes better for four of five target areas and worse for
one (ILA). In about 1 of 9 runs the estimate is more than 100 µm worse than the plan.

The test was made with version 0.2 of the method on IBL release `2026_W50`. The tables needed for it are not available at
present ([README](../README.md#the-reference-atlas)), so it cannot be repeated from a fresh download as of 2026-12-22.

## How the test works

1. **Probes.** 118 IBL insertions with at least 20 good channels in the region of `frontal_v1` (medial frontal cortex). For each of them the position is
   known from histology. A straight line is fitted to the channel positions and serves as the truth. The channels lie 37 µm
   from the line (median).
2. **Atlas without the probe.** For each insertion the atlas is built again without this insertion.
3. **Simulated plans.** For each insertion, five surgical plans are made: the truth plus random errors with the SDs of the
   prior ([methods.md](methods.md#4-prior-the-surgical-plan)).
4. **Localisation.** The tool gets the plan and the features and estimates the position. The error is compared with that of
   the plan alone.

Two groups are reported. The **test half** (59 insertions, 295 runs) was not used to choose the temperature. The **frontal**
group (42 insertions, 210 runs) crosses the medial frontal cortex; 17 of these insertions belong to the other half, which
was used to choose it. The 25 frontal insertions of the test half alone give the same median error as the whole frontal group.

## Position error

Median, with the 90th percentile in brackets. "Default" uses signal strength, spike rate and polarity with one offset per
feature. "+ similarity" adds the feature `cor_ratio`. All values are for one shank at the temperature $T$ = 8.

| Group | Quantity | Plan alone | Default | + similarity |
|---|---|---|---|---|
| Test half | error per channel, 3-D (µm) | 528 (925) | **446 (759)** | 432 (770) |
| | along the track (µm) | 271 | **221** | 207 |
| | AP of the probe centre (µm) | 228 | **183** | 179 |
| | ML of the probe centre (µm) | 200 | **197** | 193 |
| | runs more than 100 µm worse than the plan | | **11.2 %** | 17.3 % |
| Frontal | error per channel, 3-D (µm) | 502 (869) | **423 (694)** | 409 (662) |
| | along the track (µm) | 255 | **197** | 174 |
| | AP of the probe centre (µm) | 235 | **190** | 183 |
| | ML of the probe centre (µm) | 197 | **170** | 163 |
| | runs more than 100 µm worse than the plan | | **4.8 %** | 13.3 % |

The added feature lowers the median error a little, and large failures are more frequent with it. This is only an
observation. The three default features were chosen before this test was made: the depth profile of `cor_ratio` had narrowly
failed the comparison between Neuropixels 2.0 recordings and the IBL data
([methods.md](methods.md#which-features-are-comparable)).

The share of channels with the correct brain area rises from 0.440 to 0.511 (test half) and from 0.401 to 0.469 (frontal).

## Choice of channels for a target area

This is the main use of the tool. For each insertion with at least 20 channels in the target area, the channels are sorted by
the estimated probability. The table gives the share of the top channels that truly lie in the target. The number of top
channels equals the true number of target channels.

| Target | Insertions (test half / frontal) | Plan alone | Default | + similarity |
|---|---|---|---|---|
| PL, prelimbic | 12 / 21 | 0.56 / 0.57 | 0.61 / 0.64 | 0.62 / 0.64 |
| **ILA, infralimbic** | 8 / 13 | 0.67 / 0.70 | **0.61 / 0.66 (worse)** | 0.64 / 0.69 (worse) |
| ACAd, dorsal anterior cingulate | 9 / 13 | 0.37 / 0.41 | 0.43 / 0.53 | 0.46 / 0.55 |
| MOs, secondary motor | 31 / 34 | 0.88 / 0.90 | 0.90 / 0.93 | 0.89 / 0.94 |
| Olfactory areas below (DP, TTd, TTv, AON) | 21 / 27 | 0.72 / 0.72 | 0.75 / 0.75 | 0.75 / 0.74 |

Each value is a mean over the insertions and their five simulated plans. The five runs of one insertion are not independent
of each other. For ILA the plan alone gave the better choice. The numbers of insertions are small, and no test of
significance was made.

## Are the stated uncertainties honest?

An interval of 68 % should contain the truth in 68 % of the runs. On the test half, the 68 % intervals contained it in 67 %
and the 95 % intervals in 95 % of the runs (default features, averaged over the parameters).

**This is weak evidence.** The simulated plans were drawn from the prior itself, so the intervals of the plan alone are
correct by construction. Every large temperature passes this check, because the result then stays at the plan. The numbers
show only that the recording did not make the intervals too narrow. With the errors of real surgeries, which can be larger
or systematic, the share is unknown.

These intervals are wide. The SD of the estimate is still 0.89 (AP), 0.95 (ML), 0.95 (pitch), 0.95 (roll), 0.93 (depth) and
0.98 (depth scale) of the SD of the plan. The recording of one shank narrows down the position only a little.

## How the temperature was chosen

The temperature $T$ weakens the evidence of the recording, because neighbouring bins are not independent
([methods.md](methods.md#6-temperature)). It was chosen on the other half of the insertions (59): the smallest value for which
the 68 % and 95 % intervals are within 0.03 of their nominal share. The table shows the default features on this half.

| T | Error per channel (µm) | Share of correct PL channels |
|---|---|---|
| 1 | 514 | 0.43 |
| 2 | 447 | 0.49 |
| 4 | 425 | 0.61 |
| **8 (chosen)** | **427** | **0.62** |
| 16 | 459 | 0.57 |
| 32 | 483 | 0.55 |
| 64 | 498 | 0.58 |
| plan alone | 515 | 0.52 |

At $T$ = 1 the evidence is counted at full strength. The choice for PL is then worse than that of the plan. The first version
of the selection rule was replaced after looking at the results of this half, because it preferred values at which the
recording has almost no influence. The test half was not looked at for this decision.

For a four-shank probe the tool uses $T$ = 32. That value was not tested here.

## What more features could give

With all 57 features and no offset, the median error in the frontal group is 356 µm (plan: 502 µm). With the LF features alone
and an offset it is 360 µm. The default features gave 423 µm, but the comparison is not exact: the other two numbers come
from a simpler likelihood (no measurement noise, offset fitted on all bins) and other temperatures ($T$ = 128 for all
features, 64 for the LF features). Most of the information is in the LF band, which cannot be used for short
recorded blocks at present ([methods.md](methods.md#which-features-are-comparable)). This is the main reason to work on
those features ([roadmap.md](roadmap.md)).

## Why real recordings may give worse results

1. The test probes and the atlas come from the same project, with the same probe type (Neuropixels 1.0, one shank, acute
   recordings), the same processing and the same histology. Chronic Neuropixels 2.0 recordings differ in all of these.
2. The simulated plans have exactly the errors that the prior expects. Real surgical errors can be larger or systematic.
3. The truth from histology has an error of its own, which we did not measure.
4. The constants of the atlas were chosen on the same 118 insertions.
5. The atlas can still contain other insertions of the same mouse. The tables did not allow us to check this.
6. In 25 % of the test half, less than 80 % of the true track lies inside `frontal_v1`. (In the frontal group: 0 %.) In a real run
   the tool rejects such positions.
7. Two default parts of `probe-loc localize` were not tested. The first is the description of "outside the brain" that is
   taken from the recording itself; the test used the distribution of the atlas, because the IBL probes have no sites far
   above the brain. The second is the rule that at least 80 % of the bins in the brain must lie inside the atlas.
8. The test used one shank and $T$ = 8. For four shanks the tool uses $T$ = 32.

## Repeat the test

This needs the IBL tables and the output folder of `probe-loc build-atlas` for the region `frontal_v1`
([README](../README.md#the-reference-atlas)); the downloaded atlas file is not enough. It also needs Linux or macOS.

```bash
probe-loc build-atlas --region frontal_v1 --stage checks --qc-filter pid_qc_filter.py
probe-loc build-atlas --region frontal_v1 --stage select --procs 4
probe-loc build-atlas --region frontal_v1 --stage final
```

The full test was not repeated from the published repository. A short run of the two commands below with four insertions
(`--limit 4`) and a newly built atlas finished without errors on 2026-12-22; it was not repeated with version 0.3.0.

```bash
probe-loc validate-ibl --pass 1 --pass2-after --summarize --figures --procs 8
probe-loc validate-ibl --recording-sets --pass 1 --pass2-after --summarize --procs 8
```

The second command makes the tables above (default features and "+ similarity"). The first one tests the broader groups of
features.
