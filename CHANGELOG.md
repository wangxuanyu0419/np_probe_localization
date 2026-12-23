# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before version 1.0, the method and its
defaults may change with any minor version. Changes of the results are always named here.

## [Unreleased]

## [0.3.0] - 2026-12-23

### Added

- Whole-brain reference atlas (template) `brainwide_v1`: 100 µm grid, 57 features, 956 insertions. It is built only from
  the data published with the [IBL electrophysiological atlas](https://doi.org/10.64898/2026.12.12.773144), with the same
  method and constants as the frontal atlas used to develop it. It is a file attached to the release, shared under
  CC BY 4.0; its brain-area labels are under the terms of the Allen Institute
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#data-that-is-distributed-with-the-releases)).
- `probe-loc fetch-atlas`: downloads the atlas and checks its size and SHA-256.
- `probe-loc localize --no-download` and the variable `PROBE_LOC_NO_DOWNLOAD`.
- `placement_posterior.json` records name, file and SHA-256 of the atlas that was used. Its list `known_issues` says if
  the temperature was calibrated with another atlas. `localize` stops if an atlas file does not have the SHA-256 given
  in its `.json` file.
- `probe-loc build-atlas --region` (`brainwide_v1` or `frontal_v1`). The stage `final` uses several processes (`--procs`).
- Leave-one-insertion-out atlases can leave out several insertions at once and can be computed for a part of the grid.

### Changed

- Without `--atlas` and `PROBE_LOC_ATLAS`, `probe-loc localize` uses `brainwide_v1` and downloads it on first use,
  instead of stopping with an error.
- `probe-loc build-atlas` builds `brainwide_v1` by default. `probe-loc validate-ibl` still uses `frontal_v1` by default.
- The licence of the IBL tables (CC BY 4.0) is now recorded in the checksum list of the package.
- The strata of CA1, CA2 and CA3 are merged into their field, like cortical layers, because the source tables label no
  stratum; the effect on held-out prediction is small and mixed ([details](docs/methods.md#brain-areas)).

### Fixed

- 24 cortical layers of SSp-un, VISa, VISli and VISpor had a wrong parent in the structure tree and were not merged into
  their area. The parent is now read from the structure path. This changes the area of 0.87 % of the brain voxels. It
  does not improve the prediction of held-out insertions.

### Known issues

- The accuracy test and the likelihood temperature (T* = 8) were obtained with the frontal atlas `frontal_v1`. The
  temperature has not been recalibrated for `brainwide_v1`, and the accuracy outside the frontal cortex has not been
  measured.
- Data is thin in parts of the brain, most in the olfactory areas, and the tool does not warn about it. Within single
  divisions of the brain the atlas explains little of the variation of the signals.
- The predicted spreads of the atlas are somewhat too narrow.
- The first localisation on a computer needs about 10 GB of memory.
- The source tables of the atlas could not be downloaded on 2026-12-22, so the atlas cannot be rebuilt from a fresh
  download.

## [0.2.0] - 2026-12-22

First public release.

### Added

- `probe-loc localize`: estimate of the probe position from the surgical plan and a depth sweep, area probabilities for all
  5120 sites, and channel maps for one or more target areas.
- `probe-loc features`: signal features from NWB files of Neuropixels 2.0 four-shank probes.
- `probe-loc channel-map`: channel maps from any table of site probabilities, and single-shank presets. Output for Open
  Ephys, SpikeGLX and probeinterface.
- `probe-loc fetch-tables`, `build-atlas` and `validate-ibl`: download check of the IBL tables, construction of the reference
  atlas, and accuracy test on held-out IBL insertions.
- Synthetic demo that runs without any recording or download.
- Documentation, automatic tests and continuous integration.

### Known issues

- The reference atlas is not included. Its source tables were not reachable on 2026-12-22, so it cannot be built from a fresh
  download.
- `probe-loc features` needs sites on all four shanks in each file. Files with one shank are assigned to shank 0.
- Further limits are listed in the [README](README.md#known-limitations).

[Unreleased]: https://github.com/wangxuanyu0419/np_probe_localization/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/wangxuanyu0419/np_probe_localization/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/wangxuanyu0419/np_probe_localization/releases/tag/v0.2.0
