# np_probe_localization

[![CI](https://github.com/wangxuanyu0419/np_probe_localization/actions/workflows/ci.yml/badge.svg)](https://github.com/wangxuanyu0419/np_probe_localization/actions/workflows/ci.yml)
[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
![Status: early research software](https://img.shields.io/badge/status-early%20research%20software-orange.svg)

This tool estimates where a chronically implanted Neuropixels 2.0 four-shank probe sits in the mouse brain, while the
animal is still in the experiment. It starts from the surgical plan, compares the recorded signals with a reference
atlas of brain activity, and gives each of the 5120 recording sites a probability of lying in each brain area. It then
writes an Open Ephys channel map (`.imro` file) of the 384 sites that are most likely in your target area.

> **Early research software (v0.3, pre-release). Results are provisional.** The method and its default settings may
> change. Do not use the output as the only evidence for where a probe was. Before you trust a result, read
> [How accurate is it?](#how-accurate-is-it) and [Known limitations](#known-limitations).

> **What you can do today.** The synthetic demo, the feature extraction, the localisation of a real probe anywhere in
> the mouse brain and the channel-map commands work with this repository. The reference atlas (here also called the
> template) covers the **whole brain**. It is downloaded once from the release page, and the Allen brain atlas is
> downloaded on first use. **How accurate the localisation is with this template has not been measured yet.** See
> [The reference atlas](#the-reference-atlas).

> **Source of the template.** The template is built only from the data published with: Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse brain. bioRxiv 2026, [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144). Please cite this article when you use the template.

## The problem

A Neuropixels 2.0 four-shank probe (part number NP2014) has 5120 recording sites on four thin shanks, but it records
only 384 of them at a time. In a chronic experiment the probe stays in the brain for weeks, and somebody has to
choose the 384 sites. That choice needs an answer to a simple question: which sites are in the area I want to study?

The surgical plan gives a first answer, but the real position can differ from it by a few hundred micrometres. The
reliable answer comes from histology, that is, from slices of the brain in which the probe track is visible. Histology
is only possible after the experiment has ended, when the choice of sites can no longer be changed.

The recording itself carries information about the position. The strength of the signal, the number of spikes and their
shape change from area to area and at the brain surface. This tool uses that information.

Other tools solve neighbouring tasks. Trajectory planners such as
[Pinpoint](https://github.com/VirtualBrainLab/Pinpoint) and the
[Neuropixels trajectory explorer](https://github.com/petersaj/neuropixels_trajectory_explorer) show which areas a planned
probe crosses. After the experiment, the probe track can be traced in brain slices, for example with
[AP_histology](https://github.com/petersaj/AP_histology) or [HERBS](https://github.com/JingyiGF/HERBS), and the recorded
signals can be aligned to it by hand, for example with the
[alignment tool of the IBL](https://github.com/int-brain-lab/iblapps). This tool is for the time in between: the plan and
the recordings exist, but no histology.

The [article](https://doi.org/10.64898/2026.12.12.773144) that is the source of our template also describes automatic
localisation of probes from their signals and releases tools for it. We have not compared our results with theirs.

## How it works

The tool combines two sources with Bayes' rule.

1. **Prior: the surgical plan.** The planned entry point, angles and depth describe the most likely position. Each
   value has an uncertainty, for example 300 µm (one standard deviation, SD) for the depth.
2. **Likelihood: the recording.** The tool summarises the signal in steps of 100 µm along each shank. It then asks for
   each candidate position: does this look like the signals that the reference atlas predicts there?
3. **Posterior: the combination.** The result is not one position but a set of plausible positions with weights. From
   them follows the probability of each brain area for each site. These probabilities depend on the assumptions of the
   model. One of them, how strongly the evidence of four shanks counts together, has not been calibrated.
4. **Channel map.** Each of the 384 channels can be connected to only 13 or 14 fixed sites. The tool picks for each
   channel the site with the highest probability of lying in the target area.

```mermaid
flowchart LR
    A["Surgical plan<br/>(entry point, angles, depth)"] -->|prior| D["Posterior<br/>plausible probe positions"]
    B["Depth sweep<br/>(short recordings, NWB files)"] --> C["Features per channel<br/>signal strength, spike rate, polarity"]
    C -->|likelihood| D
    E["Reference atlas<br/>(expected features per 100 µm voxel)"] -->|likelihood| D
    D --> F["Area probability<br/>of all 5120 sites"]
    F --> G["Channel map<br/>384 sites, .imro file"]
```

The model, all constants and the formulas are described in [docs/methods.md](docs/methods.md).

![Synthetic demo: probe in an invented brain section, signal along one shank, and the chosen sites](docs/images/demo_result.png)

*Result of the synthetic demo. All areas and signals are invented. A: the planned (dashed), true (black) and
estimated (blue) probe. B: spike rate along shank 1 with the brain surface on this shank as horizontal lines. The
heights in the title belong to the shank that touches the brain first, so they differ a little. C: the estimated
probability of the target area and the 384 chosen sites on the four shanks.*

## Installation

You need Python 3.11 or newer. The package was tested with Python 3.11 and 3.12 on Linux, not on
Windows or macOS.

```bash
git clone https://github.com/wangxuanyu0419/np_probe_localization.git
cd np_probe_localization
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e .
probe-loc --version
```

To install exactly the versions used for the tests, run these two commands instead of the `pip install` above:

```bash
python -m pip install -r requirements-tested.txt
python -m pip install --no-deps -e .
```

The reference atlas (126 MB) is not part of the repository. `probe-loc localize` downloads it once from the release page
when it first needs it, or you fetch it before with `probe-loc fetch-atlas` ([see below](#the-reference-atlas)).

The Allen brain atlas is downloaded by the package
[brainglobe-atlasapi](https://github.com/brainglobe/brainglobe-atlasapi) (about 35 MB) when a command needs it for the
first time. Neither download is needed for the demo.

**Memory.** The first localisation on a computer cuts the brain areas out of the full Allen annotation. This needs about
10 GB of memory, once. Later runs needed about 3 GB in our test.

## Quick start: the synthetic demo

The demo needs no recording and no download. It invents a brain region with five areas, simulates a reference atlas and
a recording from a probe that is not where the plan says, and runs the complete tool.

```bash
python examples/synthetic_demo.py
```

It takes less than a minute (15 s on our test computer) and prints:

```text
parameter                             truth     plan  estimate      SD
surface above lowest electrode, um     3033     3383      3073      86
AP of the probe, um                    1150     1000       979     293
ML of the probe, um                    1100     1200      1184     195
pitch, deg                              1.5      0.0      -0.0     3.0
roll, deg                              -1.0      0.0       0.1     2.9
yaw, deg                                3.0      0.0       0.2    10.0

sites that truly lie in the target area: 584 of 5120
share of the chosen channels that truly lie in the target area:
  channel map from the recording, layout free     100.0 %
  channel map from the recording, layout blocks   100.0 %
  channel map from the plan alone, layout free     78.6 %
```

Read this result with care. The depth was wrong by 350 µm in the plan and is found within 40 µm. All other parameters
stay at the plan: the recording says little about them. The simulation follows the assumptions of the model, and the
target contains more sites (584) than channels (384), so 100 % is easy to reach here. **The demo shows that the software
works. It is no evidence of accuracy in a real brain.**

The demo keeps its input files. You can run the command for real recordings on them (`--atlas` selects the invented
atlas of the demo):

```bash
probe-loc localize --animal demo --sweep synthetic --targets target \
    --atlas output/synthetic_demo/inputs/atlas/synthetic_atlas.npz \
    --config-dir output/synthetic_demo/inputs/configs \
    --features-dir output/synthetic_demo/inputs/features \
    --out output/my_first_run
```

## Using your own recordings

You need:

- a **depth sweep**: a set of short recordings (at least 45 s each) that together cover the length of the shanks, for
  example with the "All Shanks" presets of Open Ephys. Also record a few positions far above the brain surface;
- the recordings as **NWB files** with the raw 30 kHz signal ([docs/input_data.md](docs/input_data.md));
- the **surgical plan** as a small JSON file.

**1. Describe the plan.** Copy the example and enter your values. All fields are explained in
[configs/animals/README.md](configs/animals/README.md). Git ignores your own animal files.

```bash
cp configs/animals/example.json configs/animals/mouse01.json
```

**2. Compute the features.** This took about 1.5 minutes per file in our test.

```bash
probe-loc features --animal mouse01 --sweep 2026-01-15 \
    --files recordings/bank0.nwb recordings/bank1.nwb
```

**3. Localise the probe and make the channel map.** Areas are Allen acronyms without layers, for example `PL` for the
prelimbic area. The strata of CA1, CA2 and CA3 count as layers too: the target is `CA1`, not `CA1sr`. This step takes
a few seconds once the atlases are loaded.

```bash
probe-loc localize --animal mouse01 --sweep 2026-01-15 --targets PL
```

The command uses the whole-brain atlas `brainwide_v1`. If it is not on your computer yet, it is downloaded first
(`--no-download` stops with an error instead). To use another atlas, give `--atlas` or set `PROBE_LOC_ATLAS`. The first
run also downloads the Allen atlas and cuts the brain areas out of it (about 10 GB of memory, see
[Installation](#installation)). The result is kept in a cache folder.

Check three assumptions for your surgery. The recording cannot correct a wrong choice.

- The tool takes shank 3 as the shank closest to the midline. Use `--shank-order S0M` if it is shank 0.
- It counts the depth from the moment when the first shank touched the brain (see `--depth-reference`).
- It applies the planned AP and ML 1 to 2 mm above the brain. **If your probe is tilted, correct AP and ML in the animal
  file first** ([how to do it](configs/animals/README.md#tilted-probes)).

The results are in `output/localization/mouse01/2026-01-15/`:

| File | Content |
|---|---|
| `channel_map_PL_free.imro`, `channel_map_PL_blocks.imro` | The channel map for Open Ephys, in two layouts. `free` is the best possible map; `blocks` has one unbroken run of sites per shank |
| `channel_map_PL_*.csv`, `.json` | The same maps as a table and as probeinterface JSON (for spike sorting) |
| `channel_map_PL_presets.csv` | The 13 "All Shanks" presets of Open Ephys, scored in the same way |
| `per_site_area_probability.csv`, `.parquet` | All 5120 sites: probability of each area, estimated position and its SD |
| `placement_posterior.json` | Position and angles of the probe with uncertainties, settings, the reference atlas that was used (name, file, SHA-256), and a list of assumptions |
| `figures/` | Signal and prediction along each shank, area probabilities on the probe, coronal section |
| `binned_observation.csv`, `posterior_draws.npz`, `run_summary.json` | Data as used, plausible positions, short summary |

A map for another area needs no new localisation. Take the column of that area from the site table:

```bash
probe-loc channel-map select --reference ext --label mouse01_ACAd --p-column p_ACAd --out-dir output/maps_ACAd \
    --site-table output/localization/mouse01/2026-01-15/per_site_area_probability.csv
```

**4. Load the map in Open Ephys.** In the Neuropix-PXI editor open the settings view of the probe, click
**LOAD FROM IMRO** and choose the `.imro` file.

> **Warning.** The map files were checked against the published source code of the plugin (version 1.0.2) and by reading
> them back. They were never loaded on a recording rig by the authors. Before you record, look at the selected sites in
> the probe view, save the settings, and compare them with the `.csv` file. See
> [docs/channel_map.md](docs/channel_map.md).

`probe-loc <command> --help` lists all options.

## The reference atlas

The reference atlas, also called the template, is a map of expected signals. For each voxel of 100 µm it stores the mean
and the spread of 57 features of the recorded signal. The package uses the whole-brain template `brainwide_v1`.

**Source.** The template is built only from the data published with: Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse brain. bioRxiv 2026, [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144). Please cite this article when you use the template.

The data availability section of the article says that the electrophysiological features and channel positions of all
1,049 insertions are publicly available in the IBL bucket of the
[Registry of Open Data on AWS](https://registry.opendata.aws/ibl-brain-wide-map/) (folder `aggregates/atlas`). No other
recordings are merged into the template. Two other sources shape it: a list of rejected insertions from the IBL software
decides what is left out, and the Allen CCFv3 annotation provides the brain areas.

### What is in it

| | `brainwide_v1` |
|---|---|
| Region | whole mouse brain, left and right hemisphere folded onto each other |
| Grid | 100 µm in the Allen CCF, 133 x 81 x 58 voxels (AP, DV, ML), 256,033 of them in the brain |
| Probe insertions | 956 |
| Recording channels | 361,686 (353,358 in the brain and 8,328 outside it, according to histology) |
| Features per voxel | 57 |
| File | `ephys_atlas_brainwide_v1.npz`, 126,268,607 bytes |
| SHA-256 | `ac1b08a795a272595c89ce7aec45a133d7ce279441a321024f4fe6721fa212df` |

![Coronal and sagittal sections of the whole-brain template with three features and the coverage](docs/images/template_brainwide_v1.png)

*The template `brainwide_v1` in a coronal section 2 mm behind bregma and a sagittal section 1.5 mm from the midline:
AP-band signal strength (RMS), LFP (LF-band) signal strength (RMS), spike rate, and the coverage, that is the effective
number of insertions behind each voxel. Hatched: fewer than 0.5. Built from the data of Saguy, Yu, Rai et al.,
International Brain Laboratory, "An electrophysiological atlas of the mouse brain", bioRxiv 2026. Area borders from the
Allen CCFv3 (Wang et al. 2020).*

### How well it predicts insertions that it has not seen

Each of the 956 insertions was predicted by a template built without it. R² is the share of the variation of a feature
that is explained (1 = perfect, 0 = no better than one value for the whole brain). "Shape" compares only the profile
along the track, after the mean of each insertion is removed. "Area mean" predicts every position from its brain area
alone.

| Feature | R², template | R², area mean | Shape, template | Shape, area mean |
|---|---|---|---|---|
| Mean of all 57 features | 0.380 | 0.329 | 0.291 | 0.228 |
| AP-band signal strength (used by default) | 0.518 | 0.490 | 0.335 | 0.289 |
| Spike rate (used by default) | 0.182 | 0.163 | 0.163 | 0.140 |
| Spike polarity (used by default) | 0.138 | 0.083 | 0.139 | 0.111 |
| LFP signal strength (not used by default) | 0.677 | 0.600 | 0.619 | 0.505 |

The template does better than the area mean for all 57 features. The gain is modest, and much of R² comes from
differences between the large divisions of the brain. Within one division R² is much lower, for example 0.157 (mean of
all features) in the isocortex, and it is below zero in the ventricular systems. The predicted spreads are somewhat too
narrow (mean squared error in units of the predicted SD: 1.19; ideal: 1). Other probes of the same animal stayed in the
template, so these values may be optimistic. **They describe how well the template predicts signals. They are not the
accuracy of localisation.** All divisions: [docs/methods.md](docs/methods.md#how-well-the-atlas-predicts).

### Where data is thin

The data are not spread evenly over the brain. 85 % of the brain voxels have data worth more than one insertion, and
59 % worth more than three. The olfactory areas are covered worst (52 % of voxels above one insertion). In the
hypothalamus and the cerebellum only about 40 % of voxels are above three. 49 of the 454 brain areas have no channel at
all (1.4 % of the brain volume). Where data is thin, the template falls back towards the mean of the brain area or of
its division, with a wide spread. **The tool does not warn you** when a probe passes through such a region.

### How to get it

The file is attached to the [release v0.3.0](https://github.com/wangxuanyu0419/np_probe_localization/releases/tag/v0.3.0) and is not in git. There are three ways:

1. **Automatic.** The first `probe-loc localize` without `--atlas` and `PROBE_LOC_ATLAS` downloads it, checks size and
   SHA-256, and keeps it in your user cache folder (`~/.cache/probe_loc/atlas` on Linux; `PROBE_LOC_CACHE_DIR` moves
   the cache). `--no-download` or `PROBE_LOC_NO_DOWNLOAD=1` stops with an error instead.
2. **Before the first run.** `probe-loc fetch-atlas` does the same download and check.
3. **By hand,** for a computer without network. Download `ephys_atlas_brainwide_v1.npz` from the release page on another computer, put it
   into the cache folder above, and run `probe-loc fetch-atlas`. It checks the file and adds the description (`.json`)
   beside it. For another folder, use `probe-loc fetch-atlas --dest DIR` and then
   `--atlas DIR/ephys_atlas_brainwide_v1.npz`.

### What was changed compared with the published data

- Rejected insertions and dead and noisy channels were removed.
- Features were converted (for example amplitudes to decibels and spike rates to logarithms), band powers relative to
  the total were added, and extreme values were limited.
- The channel values were smoothed onto a 100 µm grid in the Allen CCF. The file holds a mean and a spread per voxel,
  not single recordings.
- The smoothing uses the Allen brain areas: channels in another area count less, and voxels with few channels are drawn towards the mean of their area.
  Cortical layers and the strata of CA1, CA2 and CA3 are merged into their area.
- The left and right hemisphere were folded onto each other.

All steps and constants: [docs/methods.md](docs/methods.md#1-the-reference-atlas).

### Licence of the atlas file

It is derived from data published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and is shared under
CC BY 4.0: name the article above and say what you changed. The brain-area numbers in it (and the list of area names and
the mask of voxels outside the brain) come from the Allen CCFv3 and are under the
[terms of use of the Allen Institute](https://alleninstitute.org/legal/terms-of-use): research and other noncommercial
use, with citation. The Allen areas were also used to compute the means and spreads. We therefore advise to treat the whole file as limited to research and other noncommercial use, unless the Allen Institute permits more. **The MIT licence covers the code, not this file.** Details:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#data-that-is-distributed-with-the-releases).

### How to rebuild it

You do not need to do this to use the tool. You need the source tables and the Allen atlas.

```bash
probe-loc fetch-tables
probe-loc build-atlas --stage checks --qc-filter pid_qc_filter.py
probe-loc build-atlas --stage final --procs 8
probe-loc build-atlas --stage figures      # optional
```

`pid_qc_filter.py` is a list of rejected insertions from the IBL package
[ibleatools](https://github.com/int-brain-lab/ibleatools); `probe-loc build-atlas --help` names the version. The result is
`output/atlas/brainwide_v1/ephys_atlas_brainwide_v1.npz` with a `.json` file beside it. To use your own build, give its path with `--atlas`
or `PROBE_LOC_ATLAS`. With 8 processes the build took about 3 minutes and up to 10 GB of memory on our server.

`--region frontal_v1` builds a smaller atlas of the medial frontal cortex. It is not distributed. It was used to choose
the constants of the method and for the accuracy test below.

**The source folder (checked on 2026-12-22).** It answered "404 Not Found" for all six source files, so `fetch-tables`
stops with an error and the atlas cannot be rebuilt without an earlier copy of them. We do not know the reason. The
download of the finished atlas does not depend on it. If you have the files, put them into
`data/external/ibl_ephys_atlas/2026_W50/` and check them with `probe-loc fetch-tables --verify-only`. Sizes and checksums
are part of this package. Details: [docs/methods.md](docs/methods.md#1-the-reference-atlas) and
[data/README.md](data/README.md).

## How accurate is it?

**These numbers were obtained with the frontal template `frontal_v1`, not with the whole-brain template `brainwide_v1`
that the package uses now.** The temperature (T = 8, below) was chosen with `frontal_v1` and has not been recalibrated.
The accuracy with `brainwide_v1` has not been measured, neither in the frontal cortex nor elsewhere. In the frontal
region the two templates are close (the median difference of the predicted mean is 0.003 SD for the typical feature),
but the test was not run again. An accuracy test with randomly chosen IBL probes across the brain is planned next
([roadmap](docs/roadmap.md)).

We tested the method on the IBL probes themselves. Each probe was localised with an atlas built without it, starting
from five simulated surgical plans with random errors of the size assumed in the prior. The table shows the default
features with the default offset, for one shank and with the weight of the evidence that was calibrated for one shank
(temperature 8; for four shanks the tool uses 32, which was not tested). "Test half" are 59 probes that were not used to
choose the temperature. The smoothing constants of the atlas were chosen on all 118 probes, including these. "Frontal" are
42 probes that pass through the medial frontal cortex; 17 of them were used to choose the temperature.

| | Plan alone | With the recording |
|---|---|---|
| Median position error per channel, test half | 528 µm | **446 µm** |
| Median position error per channel, frontal | 502 µm | **423 µm** |
| Median error along the track, frontal | 255 µm | **197 µm** |
| Runs that became worse by more than 100 µm, test half / frontal | | 11.2 % / 4.8 % |
| Precision for PL (prelimbic), test half / frontal | 0.56 / 0.57 | **0.61 / 0.64** |
| Precision for ACAd (dorsal anterior cingulate), test half / frontal | 0.37 / 0.41 | **0.43 / 0.53** |
| Precision for MOs (secondary motor), test half / frontal | 0.88 / 0.90 | **0.90 / 0.93** |
| Precision for ILA (infralimbic), test half / frontal | **0.67 / 0.70** | 0.61 / 0.66 |

*Precision: of the channels chosen for an area, the share that truly lies in it.*

In short, the recording lowers the median error by about 16 %. It helps for most target areas, **but it makes the
choice for ILA worse**, and in some runs the estimate is further from the truth than the plan. The remaining error is
several hundred micrometres. This test is optimistic for other probes: test probes and atlas come from the same project,
the same probe type (Neuropixels 1.0, one shank) and the same processing. Two parts of the default pipeline were not tested
at all: the description of "outside the brain" taken from the recording itself, and the rule that rejects positions
outside the atlas. Full tables and all caveats: [docs/validation_ibl.md](docs/validation_ibl.md).

## Known limitations

1. **Accuracy not measured with the whole-brain template.** The accuracy test and the temperature were obtained with the
   frontal template `frontal_v1`. The temperature has not been recalibrated for `brainwide_v1`, and nothing is known yet
   about the accuracy outside the frontal cortex. The default features were also chosen with frontal data only.
2. **The target share can be too high near the midline.** This concerns medial targets most, for example PL (the default
   target), ILA and ACAd. The atlas has no left and right side. The four shanks span 750 µm and the SD of the planned
   medio-lateral position is 200 µm, so plausible positions can reach across the midline. The same area of the other
   hemisphere is then counted as target. The recording cannot show this error, and a placement in the wrong hemisphere is
   not rejected.
3. **Not validated against histology.** The placement of a four-shank probe has never been validated against histology.
4. **The depth depends on recognising the brain surface.** The tool assumes that sites just above the brain look like
   sites far above it. In a chronic implant, dura, regrown tissue, silicone, agar or cement above the brain can look
   different. The surface, and with it the depth of all sites, can then be misplaced. Look at the profile figures in
   `figures/`: does the signal really change at the estimated surface?
5. **Tilted probes need a corrected plan.** The planned entry point is applied at the top of the Allen atlas volume. In
   the frontal cortex (AP +1 to +3 mm) this is 1.0 to 2.2 mm above the brain surface, and a tilt of 10° moves the entry
   point into the brain by 170 to 380 µm. This is as large as the uncertainty that the prior allows (SD 200 to 300 µm),
   or larger. Elsewhere in the brain the height and the shift differ.
   [How to correct AP and ML](configs/animals/README.md#tilted-probes).
6. **Medio-lateral offset of up to 88 µm.** Bregma is not exactly in the middle of the atlas, and this is not corrected. In
   the right hemisphere the tool places a plan 88 µm closer to the midline than the IBL convention, with which the
   atlas was built. In the left hemisphere it is 88 µm further away. See
   [docs/methods.md](docs/methods.md#3-geometry-and-coordinates).
7. **Thin data in some regions, without a warning.** See [Where data is thin](#where-data-is-thin). The tool still stops if
   less than 80 % of the planned track in the brain lies inside the atlas grid, but the grid of `brainwide_v1` holds the
   whole brain, so this rule does not protect against thin data.
8. **The recording informs mainly the depth.** With the default settings for four shanks, the anterior-posterior and
   medio-lateral position and the angles stay close to the plan, as in the demo above. An error of the plan in these
   directions is mostly not corrected. (In the test with one shank and a lower temperature, the anterior-posterior
   position improved too.)
9. **Four shanks are not calibrated.** How strongly the evidence of four neighbouring shanks should count together is an
   assumption, because the test probes have one shank.
10. **Slow signals are not used.** Features of the local field potential (LFP) carry much of the information in the IBL
    data. They depend on the length of shank that is recorded at the same time (3.84 mm there, 0.72 mm per shank in a
    sweep with the "All Shanks" presets), so they cannot be compared with the atlas and are left out by default.
11. **One recording session at a time.** Several sessions of one animal are not combined.
12. **Each file must contain sites on all four shanks.** `probe-loc features` numbers the shanks by their order within a
    file. Recordings from a single shank, such as those made with `channel-map long-shank`, would be assigned to shank 0.
13. **Never tried on a rig.** The channel-map files have not been loaded in Open Ephys or SpikeGLX by the authors.

## Roadmap

The aim is to locate any inserted Neuropixels probe in the mouse brain. Next is an accuracy test with randomly chosen IBL
probes across the whole brain, with a new calibration of the temperature. Planned after that are spike-shape and current
source density features, tissue boundaries, several sessions combined, and validation on animals with histology. See
[docs/roadmap.md](docs/roadmap.md).

## Project layout

```text
probe_loc/                the Python package
  ephys_atlas/            features, reference atlas, localisation, accuracy test
  channel_map/            wiring of the probe, choice of channels, .imro files
  atlas.py, trajectory.py, geometry.py, config.py    coordinates, probe geometry, files
  lfp.py, csd.py          LFP and current source density helpers, not used by the method yet
  data/                   description of the reference atlas, calibration constants, checksums of the IBL tables
examples/                 synthetic demo
configs/animals/          one file per animal with the surgical plan (only an example is published)
data/                     place for external data (not published)
docs/                     documentation
tests/                    automatic tests
```

## Documentation

[Index and glossary](docs/README.md) | [Methods and constants](docs/methods.md) | [Input data and output](docs/input_data.md) |
[Channel maps](docs/channel_map.md) | [Accuracy test](docs/validation_ibl.md) | [Roadmap](docs/roadmap.md) |
[Changelog](CHANGELOG.md)

## How this code was written

Most of the code and text in this repository was written by AI coding agents (Claude, by Anthropic), directed by the
maintainer. **It has not yet been fully reviewed by a human.** Each Python file says so in its first line. The line
changes when a person has reviewed the file.

These checks exist:

- automatic tests (`python -m pytest`), among them a complete run on synthetic data with a known answer;
- a comparison of the wiring rule with the 13 channel configurations stored by the Open Ephys plugin;
- the accuracy test on held-out IBL probes described above (with the frontal template).

These checks do not exist: a comparison of our feature code with the original IBL code on the same raw data, a test of the
channel maps on hardware, and an independent review of the statistics. If you find an error, please open an
[issue](https://github.com/wangxuanyu0419/np_probe_localization/issues).

## Contributing

Bug reports, questions and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. Never put
recordings, animal records or personal data into an issue or a pull request.

## Citation

If you use this software, please cite it with the data in [CITATION.cff](CITATION.cff) (GitHub shows them under "Cite this
repository"). The MIT licence covers the code; the reference atlas has other terms. If you use the reference atlas
(template), or one built from the same data, please also cite:

- Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse brain.
  bioRxiv, 2026. [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144)
- Wang Q, Ding SL, Li Y, et al. The Allen Mouse Brain Common Coordinate Framework: a 3D reference atlas. Cell
  181:936-953, 2020. [doi:10.1016/j.cell.2020.04.007](https://doi.org/10.1016/j.cell.2020.04.007)

Please also cite the [IBL brain-wide map](https://doi.org/10.1038/s41586-025-09235-0). The full references are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence and third-party data

The code is published under the [MIT licence](LICENSE). Some functions are ported from code of the IBL, and one table comes
from SpikeGLX. Their licences are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The MIT licence does not cover data:

- **Reference atlas** (a file attached to the release; its description is in `probe_loc/data/atlas/`): derived from data
  published under CC BY 4.0 and shared under CC BY 4.0 with attribution. Its brain-area labels are under the
  [terms of use of the Allen Institute](https://alleninstitute.org/legal/terms-of-use), and we advise to treat the whole
  file as limited to research and other noncommercial use
  ([details](THIRD_PARTY_NOTICES.md#data-that-is-distributed-with-the-releases)).
- **IBL source tables and Allen atlas:** not part of this repository. The Allen atlas is downloaded to your computer
  under the terms of use of the Allen Institute, which restrict commercial use.

## Acknowledgements

This tool builds on the open data and code of others: the
[International Brain Laboratory](https://www.internationalbrainlab.com) (reference recordings and feature definitions), the
[Allen Institute](https://alleninstitute.org) (mouse brain atlas), [Open Ephys](https://open-ephys.org) (recording software
and Neuropixels plugin), [BrainGlobe](https://brainglobe.info) (access to brain atlases),
[SpikeGLX](https://github.com/billkarsh/SpikeGLX) (wiring of the probe) and
[SpikeInterface and probeinterface](https://github.com/SpikeInterface) (probe geometry). None of them endorses this
project.
