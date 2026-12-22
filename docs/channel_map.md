# Channel maps

A channel map tells the recording software which of the 5120 sites the 384 channels record. This page explains the wiring
of the probe, the `.imro` file, and how to load and check a map.

> **Warning.** The files were checked against the published source code of the Open Ephys plugin (version 1.0.2) and of
> SpikeGLX, by reading them back, and with probeinterface. They were never loaded on a recording rig by the authors.
> [Check a map](#check-the-map-before-you-record) before you record with it.

## Wiring rule

Each shank has 1280 sites in 640 rows and 2 columns. The rows are 15 µm apart, the columns 32 µm, and the shanks 250 µm. The
sites of a shank are numbered from the tip upwards, 0 to 1279.

The sites of a shank form banks of 384, and each bank has 8 blocks of 48 sites. The 384 channels also form 8 blocks of 48. A
table says which block of channels is connected to which block of sites:

```text
site = 384 * bank + 48 * BLOCK_MAP[shank][channel // 48] + channel % 48

channel block      0  1  2  3  4  5  6  7
shank 0            0  6  1  7  2  4  3  5
shank 1            6  0  7  1  4  2  5  3
shank 2            2  4  3  5  0  6  1  7
shank 3            4  2  5  3  6  0  7  1
```

(`//` is the division without remainder, `%` is the remainder.) It follows:

- Every site belongs to exactly one channel.
- A channel can reach 3 or 4 sites on each shank, 13 or 14 in total. The last bank has only 128 sites.
- Two sites can be recorded together unless they belong to the same channel.

The table comes from SpikeGLX. A test compares the rule with the channel configurations that the Open Ephys plugin stored for
its 13 "All Shanks" presets; all 13 x 384 entries agree.

The rule holds for the part numbers NP2014, NP2013 and NP2010. The probes for the quad base station (NP2020, NP2021) are
wired differently and are **not** supported.

## Position of a site

| Quantity | Formula |
|---|---|
| Row, column | `site // 2`, `site % 2` |
| `x_um` | `27 + 32 * column + 250 * shank` (as Open Ephys writes it) |
| `y_um` | `15 * row`, height above the lowest site of the shank |
| Distance to the tip | `y_um + 217` |

## The .imro file

The file has one line. It starts with the probe type and the number of channels. Then follows one entry per channel:

```text
(2014,384)(0 3 0 0 192)(1 3 0 0 193)...
           | | | | |
           | | | | site on the shank (0 to 1279)
           | | | reference
           | | bank
           | shank
           channel
```

| Reference | Open Ephys (NP2014) | SpikeGLX (NP2014) |
|---|---|---|
| External (`ext`) | 0 | 0 |
| Tip of shank 0 to 3 (`tip0` to `tip3`) | 1 to 4 | 2 to 5 |
| Ground (`gnd`) | 5 | 1 |

The two programs number the references differently and SpikeGLX expects the type 2013 in the header. Choose the program with
`--flavor openephys` (default) or `--flavor spikeglx`.

Together with the `.imro` file the tool writes a `.csv` file, which is easy to read, and a `.json` file for probeinterface,
SpikeInterface or Kilosort.

## Make a map

`probe-loc localize` writes the maps for its targets. For another area, use the table of site probabilities:

```bash
probe-loc channel-map select --reference ext --label mouse01_ACAd --p-column p_ACAd --out-dir output/maps_ACAd \
    --site-table output/localization/mouse01/2026-01-15/per_site_area_probability.csv
```

`--reference` has no default here, because a wrong reference is hard to notice later. Use the reference of your recording.

`probe-loc channel-map long-shank --out-dir output/long_shank` writes eight maps that record a stretch of 2.88 mm on one
shank. They are a proposal to make slow signals comparable with the reference atlas. No recording has been made with them, and
`probe-loc features` [cannot assign such files to the correct shank yet](input_data.md#the-depth-sweep).

## Load a map in Open Ephys

1. Stop acquisition and open the settings view of the probe in the Neuropix-PXI editor.
2. Click **LOAD FROM IMRO** and choose the `.imro` file. Another way: put the file into a folder `IMRO` next to the Open
   Ephys program; it then appears under **Quick-load IMRO**.
3. The plugin (1.0.2) checks the probe type, but not whether the site numbers fit the channels. It sets the reference of the
   whole probe from the file.

These steps were read from the source code of the plugin and may differ in other versions.

## Check the map before you record

1. Look at the selected sites in the probe view. They should agree with the figure `figures/probe_areas_map.png`.
2. Check that the reference is the one you use.
3. Save the settings of Open Ephys. Compare the section `CHANNELS` in the settings file with the `.csv` file for a few channels.
4. Make a short recording and look at the signal along each shank.

The probability of a site describes the time of the depth sweep. If the probe moves in the tissue afterwards, the map is no
longer exact.
