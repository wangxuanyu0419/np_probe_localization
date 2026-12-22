# External data

This folder is the default place for data that is not part of the repository. Git ignores everything in it except this file.

| Folder | Content | Needed for |
|---|---|---|
| `external/ibl_ephys_atlas/2026_W50/` | feature tables of the International Brain Laboratory (IBL), 6 files, 534 MB | building the reference atlas, accuracy test |

`probe-loc fetch-tables` downloads the tables, and `probe-loc fetch-tables --verify-only` compares files that you already have
with the published sizes and checksums. **On 2026-12-22 the public bucket answered "404 Not Found" for all six files**, so the
download fails. See the [README](../README.md#the-reference-atlas).

You do not need this folder to use a finished reference atlas or to run the synthetic demo.

To use another place, set the environment variable `PROBE_LOC_EXTERNAL_DATA` to the folder that contains `ibl_ephys_atlas/`.

The licence of the IBL tables is described in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Do not commit the tables.

Small files that belong to the software are in `probe_loc/data/`: the calibrated temperatures and the list of
checksums (`ibl_ephys_atlas/MANIFEST.json`).
