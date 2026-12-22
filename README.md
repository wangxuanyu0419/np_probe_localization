# np_probe_localization

[![CI](https://github.com/wangxuanyu0419/np_probe_localization/actions/workflows/ci.yml/badge.svg)](https://github.com/wangxuanyu0419/np_probe_localization/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
![Status: early research software](https://img.shields.io/badge/status-early%20research%20software-orange.svg)

This tool estimates where a chronically implanted Neuropixels 2.0 four-shank probe sits in the mouse brain, while the
animal is still in the experiment. It starts from the surgical plan, compares the recorded signals with a reference
atlas of brain activity, and gives each of the 5120 recording sites a probability of lying in each brain area. It then
writes an Open Ephys channel map (`.imro` file) of the 384 sites that are most likely in your target area.

> **Early research software (v0.2). Results are provisional.** The method and its default settings may change. Do not
> use the output as the only evidence for where a probe was. Before you trust a result, read
> [How accurate is it?](#how-accurate-is-it) and [Known limitations](#known-limitations).

> **What you can do today.** The synthetic demo, the feature extraction and the channel-map commands work with this
> repository alone. To localise a real probe you also need a reference atlas file. It is not included, and it cannot be
> built from public files at the moment, because the source tables were not reachable at the last check on 2026-12-22.
> See [The reference atlas](#the-reference-atlas).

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

The Allen brain atlas is not needed for the demo. The package
[brainglobe-atlasapi](https://github.com/brainglobe/brainglobe-atlasapi) downloads it (about 35 MB) when a command needs
it for the first time.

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

The demo keeps its input files. You can run the command for real recordings on them:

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
- the **surgical plan** as a small JSON file;
- a **reference atlas** that covers the implanted region ([see below](#the-reference-atlas)).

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
prelimbic area. This step takes a few seconds once the atlases are loaded.

```bash
export PROBE_LOC_ATLAS=/path/to/ephys_atlas_frontal_v1.npz
probe-loc localize --animal mouse01 --sweep 2026-01-15 --targets PL
```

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
| `placement_posterior.json` | Position and angles of the probe with uncertainties, settings, and a list of assumptions |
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

The reference atlas is a map of expected signals. For each voxel of 100 µm it stores the mean and the spread of 57
features of the recorded signal. The current atlas, `frontal_v1`, covers the medial frontal cortex of the mouse and the
tissue below it: 0.5 to 3.3 mm anterior of bregma and up to 2 mm from the midline. It was built from public tables of the
International Brain Laboratory (IBL): 209 probe insertions in and around this region, whose positions are known from
histology.

**Why it is not included.** The tables came from the public IBL data bucket. The
[registry entry of the bucket](https://registry.opendata.aws/ibl-brain-wide-map/) names the licence CC BY 4.0, but we
found no licence file with these tables, and the atlas also contains brain-area labels of the Allen Institute, which has
its own terms. We will share the file only when the licence question is settled.

**How to build it.** You need the tables and the Allen atlas. We ran the three `build-atlas` commands from this repository on
2026-12-22 with an earlier copy of the tables. The atlas file was identical, byte by byte, to the one of the accuracy test
below. The run took about 6 minutes.

```bash
probe-loc fetch-tables
probe-loc build-atlas --stage checks --qc-filter pid_qc_filter.py
probe-loc build-atlas --stage select --procs 4
probe-loc build-atlas --stage final
```

`pid_qc_filter.py` is a list of rejected insertions from the IBL package
[ibleatools](https://github.com/int-brain-lab/ibleatools); `probe-loc build-atlas --help` names the version. The result is
`output/atlas/frontal_v1/ephys_atlas_frontal_v1.npz` with a `.json` file beside it. Set `PROBE_LOC_ATLAS` to this file.

**Current state (checked on 2026-12-22).** The bucket answers "404 Not Found" for all six source files, so
`fetch-tables` stops with an error and the atlas cannot be built without an earlier copy of them. We do not know the
reason. If you have the files, put them into `data/external/ibl_ephys_atlas/2026_W50/` and check them with
`probe-loc fetch-tables --verify-only`. Sizes and checksums are part of this package. Details:
[docs/methods.md](docs/methods.md#1-the-reference-atlas) and [data/README.md](data/README.md).

## How accurate is it?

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

1. **The target share can be too high near the midline.** This concerns medial targets most: PL (the default target), ILA
   and ACAd. The atlas has no left and right side. The four shanks span 750 µm and the SD of the planned medio-lateral
   position is 200 µm, so plausible positions can reach across the midline. The same area of the other hemisphere is then
   counted as target. The recording cannot show this error, and a placement in the wrong hemisphere is not rejected.
2. **Not validated against histology.** The placement of a four-shank probe has never been validated against histology.
3. **The depth depends on recognising the brain surface.** The tool assumes that sites just above the brain look like
   sites far above it. In a chronic implant, dura, regrown tissue, silicone, agar or cement above the brain can look
   different. The surface, and with it the depth of all sites, can then be misplaced. Look at the profile figures in
   `figures/`: does the signal really change at the estimated surface?
4. **Tilted probes need a corrected plan.** The planned entry point is applied at the top of the atlas volume, which is 1.0
   to 2.2 mm above the brain surface (AP +1 to +3 mm). A tilt of 10° therefore moves the entry point into the brain by 170
   to 380 µm. This is as large as the uncertainty that the prior allows (SD 200 to 300 µm), or larger.
   [How to correct AP and ML](configs/animals/README.md#tilted-probes).
5. **Medio-lateral offset of up to 88 µm.** Bregma is not exactly in the middle of the atlas, and this is not corrected. In
   the right hemisphere the tool places a plan 88 µm closer to the midline than the IBL convention, with which the
   atlas was built and tested. In the left hemisphere it is 88 µm further away. See
   [docs/methods.md](docs/methods.md#3-geometry-and-coordinates).
6. **Only medial frontal cortex.** The atlas covers no other region. The tool stops with an error if less than 80 % of
   the planned track in the brain lies inside the atlas.
7. **The recording informs mainly the depth.** With the default settings for four shanks, the anterior-posterior and
   medio-lateral position and the angles stay close to the plan, as in the demo above. An error of the plan in these
   directions is mostly not corrected. (In the test with one shank and a lower temperature, the anterior-posterior
   position improved too.)
8. **Four shanks are not calibrated.** How strongly the evidence of four neighbouring shanks should count together is an
   assumption, because the test probes have one shank.
9. **Slow signals are not used.** Features of the local field potential (LFP) carry much of the information in the IBL
   data. They depend on the length of shank that is recorded at the same time (3.84 mm there, 0.72 mm per shank in a
   sweep with the "All Shanks" presets), so they cannot be compared with the atlas and are left out by default.
10. **One recording session at a time.** Several sessions of one animal are not combined.
11. **Each file must contain sites on all four shanks.** `probe-loc features` numbers the shanks by their order within a
    file. Recordings from a single shank, such as those made with `channel-map long-shank`, would be assigned to shank 0.
12. **Never tried on a rig.** The channel-map files have not been loaded in Open Ephys or SpikeGLX by the authors.

## Roadmap

The aim is to locate any inserted Neuropixels probe in the mouse brain, in any region. Planned are a reference atlas of the
whole brain, a test on held-out public recordings from all regions, spike-shape and current source density features, tissue
boundaries, several sessions combined, and validation on animals with histology. See [docs/roadmap.md](docs/roadmap.md).

## Project layout

```text
probe_loc/                the Python package
  ephys_atlas/            features, reference atlas, localisation, accuracy test
  channel_map/            wiring of the probe, choice of channels, .imro files
  atlas.py, trajectory.py, geometry.py, config.py    coordinates, probe geometry, files
  lfp.py, csd.py          LFP and current source density helpers, not used by the method yet
  data/                   calibration constants, checksums of the IBL tables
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
- the accuracy test on held-out IBL probes described above.

These checks do not exist: a comparison of our feature code with the original IBL code on the same raw data, a test of the
channel maps on hardware, and an independent review of the statistics. If you find an error, please open an
[issue](https://github.com/wangxuanyu0419/np_probe_localization/issues).

## Contributing

Bug reports, questions and pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first. Never put
recordings, animal records or personal data into an issue or a pull request.

## Citation

If you use this software, please cite it with the data in [CITATION.cff](CITATION.cff) (GitHub shows them under "Cite this
repository"). If you use an atlas built from the IBL tables, please also cite the
[IBL electrophysiological atlas](https://doi.org/10.64898/2026.12.12.773144), the
[IBL brain-wide map](https://doi.org/10.1038/s41586-025-09235-0) and the
[Allen CCFv3](https://doi.org/10.1016/j.cell.2020.04.007). The full references are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licence and third-party data

The code is published under the [MIT licence](LICENSE). Some functions are ported from code of the IBL, and one table comes
from SpikeGLX. Their licences are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The MIT licence does not cover external data. The IBL tables and the Allen atlas are not part of this repository. The
Allen atlas is downloaded to your computer under the
[terms of use of the Allen Institute](https://alleninstitute.org/legal/terms-of-use), which restrict commercial use.

## Acknowledgements

This tool builds on the open data and code of others: the
[International Brain Laboratory](https://www.internationalbrainlab.com) (reference recordings and feature definitions), the
[Allen Institute](https://alleninstitute.org) (mouse brain atlas), [Open Ephys](https://open-ephys.org) (recording software
and Neuropixels plugin), [BrainGlobe](https://brainglobe.info) (access to brain atlases),
[SpikeGLX](https://github.com/billkarsh/SpikeGLX) (wiring of the probe) and
[SpikeInterface and probeinterface](https://github.com/SpikeInterface) (probe geometry). None of them endorses this
project.
