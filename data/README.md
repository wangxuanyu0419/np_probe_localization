# External data

This folder is the default place for data that is not part of the repository. Git ignores everything in it except this file.

| Folder | Content | Needed for |
|---|---|---|
| `external/ibl_ephys_atlas/2026_W50/` | feature tables of the International Brain Laboratory (IBL), 6 files, 534 MB | building the reference atlas, accuracy test |

`probe-loc fetch-tables` downloads the tables, and `probe-loc fetch-tables --verify-only` compares files that you already have
with the published sizes and checksums. **On 2026-12-22 the public bucket answered "404 Not Found" for all six files**, so the
download fails. See the [README](../README.md#the-reference-atlas).

You do not need this folder to localise a probe with the downloaded reference atlas, or to run the synthetic demo.

To use another place, set the environment variable `PROBE_LOC_EXTERNAL_DATA` to the folder that contains `ibl_ephys_atlas/`.

The licence of the IBL tables is described in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Do not commit the tables.

## The reference atlas

The reference atlas (template) is neither in this folder nor in git. It is a file attached to the
[release v0.3.0](https://github.com/wangxuanyu0419/np_probe_localization/releases/tag/v0.3.0), downloaded by `probe-loc fetch-atlas` (or by the first `probe-loc localize`) into your
user cache folder.

| File | Bytes | SHA-256 |
|---|---|---|
| `ephys_atlas_brainwide_v1.npz` | 126,268,607 | `ac1b08a795a272595c89ce7aec45a133d7ce279441a321024f4fe6721fa212df` |

The `.json` file in `probe_loc/data/atlas/brainwide_v1/` describes the grid, the features and the build; a copy is put
beside the downloaded file. The atlas is built only from the data published with the
[IBL electrophysiological atlas](https://doi.org/10.64898/2026.12.12.773144) and is shared under CC BY 4.0; its
brain-area labels are under the terms of the Allen Institute. See
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#data-that-is-distributed-with-the-releases).

Files that belong to the software are in `probe_loc/data/`: the description of the reference atlas (`atlas/`), the
calibrated temperatures and the list of checksums of the IBL tables (`ibl_ephys_atlas/MANIFEST.json`).
