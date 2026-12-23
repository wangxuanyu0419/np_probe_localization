# Animal files

One JSON file per animal, named `<animal>.json`. It holds the surgical plan, which is the prior of the
localisation. `probe-loc localize --animal <animal>` reads it from this folder, or from the folder given with
`--config-dir` or the environment variable `PROBE_LOC_CONFIG_DIR`.

Git ignores every file in this folder except `example.json` and this README, so your own animals are not
published by accident.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `probe_center_AP_mm` | number | yes | Anterior-posterior position of the centre of the four shanks, mm from bregma, anterior positive |
| `probe_center_ML_mm` | number | yes | Medio-lateral position of the centre of the four shanks, mm from bregma, positive on both sides |
| `insertion_depth_mm_recorded` | number | yes | Insertion depth in mm: distance along the probe from the brain surface to the tip of the shanks |
| `hemisphere` | `"right"` or `"left"` | no | Default `"right"` |
| `insertion.pitch_deg` | number | no | Tilt in the sagittal plane, degrees, positive: tip more anterior. Default 0 |
| `insertion.roll_deg` | number | no | Tilt in the coronal plane, degrees. Default 0. Positive moves the tip towards a larger medio-lateral index of the atlas (from right to left): towards the midline for a probe in the right hemisphere, away from it in the left hemisphere |

All other fields are allowed and ignored, for example `animal_id` or `notes`.

Assumptions to check for your surgery:

- **Depth zero.** The depth is counted from the moment when the first of the four shanks touches the brain
  surface. If you set zero at another point, use `--depth-reference`.
- **Shank order.** Shank 3 is assumed to be the most medial shank. If shank 0 is medial, use `--shank-order S0M`.
- **Midline.** Bregma is 44 µm beside the middle of the atlas, and the tool does not correct this
  ([details](../../docs/methods.md#3-geometry-and-coordinates)).

## Tilted probes

The tool applies AP and ML at the top of the atlas volume and lowers the probe from there along its axis. The top of the
volume is 1.0 to 2.2 mm above the brain in the frontal cortex, the region of the table below. A tilted probe therefore
enters the brain there beside the planned point: by 170 to 380 µm at a tilt of 10°. The tool does not correct this. If your AP and ML describe the entry point at the brain surface,
write corrected values into the animal file. `H` is the height of the top of the volume above the brain surface in mm:

| Value in the file | Right hemisphere | Left hemisphere |
|---|---|---|
| `probe_center_AP_mm` | AP - H * tan(pitch) | AP - H * tan(pitch) |
| `probe_center_ML_mm` | ML + H * tan(roll) | ML - H * tan(roll) |

`H` in the Allen atlas for ML 0.3 to 1.2 mm (for other parts of the brain, read `H` from the Allen atlas yourself):

| AP (mm) | H (mm) |
|---|---|
| +1.0 | 1.0 to 1.2 |
| +2.0 | 1.3 to 1.6 |
| +3.0 | 1.8 to 2.2 |

The larger values are those close to the midline. Example: entry point AP 1.8, ML 0.7 in the right hemisphere, pitch 10°
(tip to the front), H = 1.25. Write AP = 1.8 - 1.25 * 0.176 = 1.58 and leave ML at 0.7.

`example.json` contains invented values.
