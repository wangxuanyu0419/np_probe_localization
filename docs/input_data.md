# Input data

To localise a probe the tool needs four things: a depth sweep, a file with the surgical plan, the reference atlas
(whole brain) and the Allen brain atlas. Both atlases are downloaded automatically on first use. This page describes the
files and folders.

## The depth sweep

A depth sweep is a set of short recordings that together cover the length of the shanks.

- **Sites on all four shanks in every file.** The tool numbers the shanks of a file by their horizontal position within
  that file. A file with sites on one shank only would be assigned to shank 0 without a warning. The "All Shanks" presets of
  Open Ephys are fine: each covers 720 µm on all four shanks. The 13 presets together cover the sites 1 to 1248 of 1280, that is 9.36 of
  9.6 mm.
- **At least 45 s per recording.** The tool uses 5 pieces of 5 s and ignores the first and last 10 s.
- **From the tip to far above the brain.** Sites more than 1.5 mm above the planned brain surface tell the tool what
  "outside the brain" looks like in your set-up.
- **The raw signal** at 30 kHz with all 384 channels. The common average of the signal should not have been subtracted
  while recording.
- **The probe must not move** between the recordings.

If you record the same position twice, give the second recording another `repeat` number (see below). By default the tool uses
`repeat` 0.

## NWB fields

The recordings are read from [NWB](https://www.nwb.org) files (version 2, HDF5).

| Path in the file | Required | Meaning |
|---|---|---|
| `acquisition/NeuronalData` | yes | `ElectricalSeries` with the raw signal |
| `.../data` | yes | samples x 384 channels. The attribute `conversion` turns the values into volts. A separate `channel_conversion` is **not** read |
| `.../starting_time` with attribute `rate`, or `.../timestamps` | yes | sampling rate, 30 kHz |
| `.../electrodes` | no | rows of the electrode table, one per channel. Without it, the rows are taken in order |
| `general/extracellular_ephys/electrodes` | yes | electrode table |
| `.../Xpos`, `.../Ypos` (or `rel_x`, `rel_y`) | yes | position on the probe in µm. `Ypos` is the height above the lowest site of the shank |
| `.../channel_name` | no | `CH0` to `CH383`, the hardware channel number |
| `.../inter_sample_shift` | no | time shift of each channel as a fraction of a sample. Without it, the values of Neuropixels 2.0 are computed |

The name `NeuronalData` is fixed. If your files use another name, rename the series or write a small copy with this name.

## Computing the features

```bash
probe-loc features --animal mouse01 --sweep 2026-01-15 \
    --files recordings/bank0.nwb recordings/bank1.nwb
```

`--animal` and `--sweep` are free names. They must be the same in the next step. Instead of `--files` you can give a table:

```bash
probe-loc features --animal mouse01 --sweep 2026-01-15 --file-table recordings/sweep.csv
```

```csv
file,repeat,online_car
bank0.nwb,0,none
bank1.nwb,0,none
```

| Column | Required | Meaning |
|---|---|---|
| `file` | yes | NWB file, relative to the folder of the table |
| `repeat` | no | 0 for the first recording of a position, 1 for the second, and so on |
| `online_car` | no | `online_car` if a common average was subtracted while recording, `none` or `unknown` |

A file of 60 s took about 1.5 minutes. One process needs up to 2 GB of memory; `--n-jobs` sets the number of processes
(default 4). Finished files are kept and not computed again unless you give `--overwrite`.

Output in `<features>/mouse01/`:

| File | Content |
|---|---|
| `mouse01_2026-01-15_channels.parquet` | one row per channel and file, read by `probe-loc localize` |
| `mouse01_2026-01-15_snippets.parquet` | the same for each piece of 5 s |
| `mouse01_2026-01-15_runlog.json` | settings and status of each file |
| `per_file/` | intermediate results |

## The surgical plan

One JSON file per animal, `configs/animals/<animal>.json`. All fields are described in
[configs/animals/README.md](../configs/animals/README.md).

```json
{
  "probe_center_AP_mm": 1.0,
  "probe_center_ML_mm": 1.2,
  "insertion_depth_mm_recorded": 3.6,
  "hemisphere": "right",
  "insertion": {"pitch_deg": 0.0, "roll_deg": 0.0}
}
```

The AP and ML position belong to the centre of the four shanks. The depth is the distance along the probe from the brain
surface to the tip.

**Tilted probes:** the tool applies AP and ML at the top of the Allen atlas volume and not at the brain surface. In the
frontal cortex the top is 1.0 to 2.2 mm above the surface, and a tilt of 10° moves the entry point by 170 to 380 µm.
Correct AP and ML first
([how to do it](../configs/animals/README.md#tilted-probes)).

## Folders

Every folder can be set with an option of the command or with an environment variable. The option wins.

| Variable | Default | Content |
|---|---|---|
| `PROBE_LOC_CONFIG_DIR` | `./configs/animals` | animal files |
| `PROBE_LOC_ATLAS` | the downloaded atlas `brainwide_v1` | another reference atlas (`.npz`); the option `--atlas` wins over it |
| `PROBE_LOC_NO_DOWNLOAD` | not set | `1`: never download the reference atlas; stop with an error if it is missing |
| `PROBE_LOC_OUTPUT_DIR` | `./output` | results |
| `PROBE_LOC_FEATURES_DIR` | `<output>/features` | feature tables |
| `PROBE_LOC_EXTERNAL_DATA` | `./data/external` | downloaded IBL tables |
| `PROBE_LOC_CACHE_DIR` | cache folder of your user account | the downloaded reference atlas (`atlas/`) and files derived from the Allen atlas |

## Localisation

```bash
probe-loc localize --animal mouse01 --sweep 2026-01-15 --targets PL
```

Useful options:

| Option | Meaning |
|---|---|
| `--targets PL ILA` | one or more areas, Allen acronyms without layers or CA strata (`CA1`, not `CA1sr`). Default `PL` |
| `--prior-only` | ignore the recording and use the plan alone, for comparison |
| `--atlas FILE.npz` | another reference atlas, with its `.json` file beside it |
| `--no-download` | stop with an error if the reference atlas is missing, instead of downloading it |
| `--reference ext` | reference written into the `.imro` file: `ext`, `tip0` to `tip3`, `gnd` |
| `--shank-order S0M` | shank 0 is closest to the midline (default `S3M`: shank 3) |
| `--depth-reference centre` | depth counted from the centre of the probe (default `first_contact`) |
| `--prior-sd ap_um=200 ml_um=150` | other uncertainty of the plan |
| `--out FOLDER`, `--overwrite` | other output folder, replace an existing result |

The most important output is `per_site_area_probability.csv` with one row for each of the 5120 sites:

| Column | Meaning |
|---|---|
| `shank`, `electrode`, `bank`, `row`, `column` | site on the probe, shank number of the hardware |
| `geometric_shank` | the same shank in the order used by the model |
| `x_um`, `y_um` | position on the probe, `y_um` = height above the lowest site |
| `channel` | channel that can record this site |
| `recorded` | whether the site was part of the depth sweep |
| `depth_from_surface_um_mean`, `_sd` | estimated depth below the brain surface |
| `ccf_ap_um_mean`, `ccf_dv_um_mean`, `ccf_ml_um_mean`, `_sd` | estimated position in the Allen CCF |
| `p_class_gray`, `p_class_wm`, `p_class_vent`, `p_class_out` | probability of gray matter, white matter, ventricle, outside |
| `p_target_<name>` | probability of the target area |
| `argmax_area`, `argmax_area_p` | most likely area and its probability |
| `p_<area>` | probability of each area |

`placement_posterior.json` contains the parameters with their uncertainty, the settings of the run, the reference atlas
that was used (name, file, SHA-256) and a list of known issues.
