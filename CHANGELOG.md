# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before version 1.0, the method and its
defaults may change with any minor version. Changes of the results are always named here.

## [Unreleased]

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

[Unreleased]: https://github.com/wangxuanyu0419/np_probe_localization/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/wangxuanyu0419/np_probe_localization/releases/tag/v0.2.0
