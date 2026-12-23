# Third-party notices

The code of np_probe_localization is published under the MIT licence ([LICENSE](LICENSE)). Some parts come from other open
projects. This file names them and contains their licences. Data of other projects is listed at the end. It is **not** part
of this repository. One file derived from such data, the reference atlas, is attached to the releases and has its own
terms.

## Code

"Port" means that a function was written again in this repository after the original code, with the changes described in its
documentation. No package listed here is copied as a whole.

| Source | Version read | Licence | Used in |
|---|---|---|---|
| [ibl-neuropixel](https://github.com/int-brain-lab/ibl-neuropixel) | commit 286c5a9 | MIT | see table below |
| [ibleatools](https://github.com/int-brain-lab/ibleatools) | commit f764b61 | MIT | see table below |
| [SpikeGLX](https://github.com/billkarsh/SpikeGLX) | file `Src-imro/IMROTbl_T24base.cpp` | Janelia Research Campus Software Copyright | `probe_loc/channel_map/wiring.py`: `BLOCK_MAP` and the wiring rule |
| [SpikeInterface](https://github.com/SpikeInterface/spikeinterface) | not recorded | MIT | `probe_loc/ephys_atlas/features.py`: `np2_sample_shifts`, formula of `get_neuropixels_sample_shifts` |

Functions from the packages of the International Brain Laboratory:

| Function here | Original |
|---|---|
| `dsp.py`: `rms` | ibl-neuropixel, `ibldsp.utils.rms` |
| `dsp.py`: `fshift` | ibl-neuropixel, `ibldsp.fourier.fshift` |
| `dsp.py`: `butter_sosfiltfilt` | filter settings of ibl-neuropixel, `ibldsp.voltage` (`destripe`, `destripe_lfp`) |
| `dsp.py`: `car_median` | ibl-neuropixel, `ibldsp.voltage.car` |
| `dsp.py`: `detect_bad_channels`, `_detrend_medfilt`, `_channels_similarity` | ibl-neuropixel, `ibldsp.voltage.detect_bad_channels` |
| `dsp.py`: `interpolate_bad_channels` | ibl-neuropixel, `ibldsp.voltage.interpolate_bad_channels` |
| `dsp.py`: `spatial_difference_um` | adapted from ibl-neuropixel, `ibldsp.voltage.current_source_density` |
| `features.py`: `lf_from_wideband` | ibl-neuropixel, `neuropixel.NP2Converter.extract_lfp` |
| `dsp.py`: `lf_band_features` | ibleatools, `ephysatlas.features.lf` |
| `dsp.py`: `cor_ratio_um` | adapted from ibleatools, `ephysatlas.features.xcor_acor_ratio` |
| `dsp.py`: `detect_spikes` | parameter values of ibleatools, `ephysatlas.features.DartParameters`; the code is our own |
| `features.py`: `select_snippet_starts` | follows ibleatools, `get_snippet_start_times` |
| `feature_spec.py`: `IBL_BANDS`, `band_weights`, constants | ibleatools, `ephysatlas.features` (`BANDS`, `_get_power_in_band`), and ibl-neuropixel |

The writer and reader of `.imro` files are compatible with the format read by the
[Open Ephys Neuropix-PXI plugin](https://github.com/open-ephys-plugins/neuropixels-pxi). No code of that plugin is included.

The dimensions of the probe outline in `probe_loc/channel_map/io.py` (contact size, width and ends of a shank) are the values of
the entries NP2013 and NP2014 of the [probeinterface library](https://github.com/SpikeInterface/probeinterface_library).

### Licence of ibl-neuropixel

```text
MIT License

Copyright (c) 2022 International Brain Laboratory

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Licence of ibleatools

```text
MIT License

Copyright (c) 2026 International Brain Laboratory

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Licence of SpikeGLX

```text
The Janelia Research Campus Software Copyright

Copyright (c) 2025 Howard Hughes Medical Institute

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

    Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
    Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
    Neither the name of HHMI nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Licence of SpikeInterface

```text
MIT License

Copyright (c) 2019 SpikeInterface

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Packages installed separately

The following packages are installed by pip and are not part of this repository: brainglobe-atlasapi, h5py, matplotlib, numpy,
pandas, probeinterface, pyarrow, scipy. Each has its own licence.

## Data that is distributed with the releases

The MIT licence of this repository does **not** apply to the files named here. It covers the code.

### Reference atlas (template) `brainwide_v1`

The template is a file attached to the [release v0.3.0](https://github.com/wangxuanyu0419/np_probe_localization/releases/tag/v0.3.0). It is not in git.

| File | Bytes | SHA-256 |
|---|---|---|
| `ephys_atlas_brainwide_v1.npz` | 126,268,607 | `ac1b08a795a272595c89ce7aec45a133d7ce279441a321024f4fe6721fa212df` |

Its description, `probe_loc/data/atlas/brainwide_v1/ephys_atlas_brainwide_v1.json` (grid, features, build settings,
area names, size and SHA-256 of the file), is in the repository and belongs to the same terms. So does the figure
`docs/images/template_brainwide_v1.png`, which shows sections of the template with area borders of the Allen CCFv3.

**Source and attribution.** Derived from the electrophysiological features and channel positions published with:

- Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse brain. bioRxiv,
  2026. [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144)

The data availability section of the article says that the features and channel positions of all 1,049 insertions are
publicly available in the IBL bucket of the Registry of Open Data on AWS (folder `aggregates/atlas`).

**Licence of the source.** CC BY 4.0. The
[registry entry of the bucket](https://registry.opendata.aws/ibl-brain-wide-map/) names CC-BY 4.0, the
[data page of the IBL](https://www.internationalbrainlab.com/data) says "All of our work is open source and licensed by
CC-BY (publications and data)", and the preprint is published under CC BY 4.0.

**Licence of the atlas.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to the article above,
for what comes from that source. See also the brain areas of the Allen Institute below.

**Changes made to the source data.** Rejected insertions and dead and noisy channels were removed. Features were converted
(for example amplitudes to decibels and spike rates to logarithms), band powers relative to the total were added, and
extreme values were limited. The channel values were smoothed onto a 100 µm grid of means and spreads in the Allen CCF
that covers the whole brain, and the two hemispheres were folded onto each other. The smoothing uses the Allen brain areas, with cortical layers and the strata of CA1, CA2 and CA3 merged into their area: channels in another area count less, and voxels with few channels are drawn towards the mean of their area. Details:
[docs/methods.md](docs/methods.md#1-the-reference-atlas). The changes were made by the authors of this repository; the IBL
and the authors of the article have not reviewed or endorsed them.

**Brain areas of the Allen Institute.** The area number of each voxel (array `vox_area`, an index into `area_names` in the
`.json` file) and the mask of voxels outside the brain (`is_outside`) come from the annotation of the Allen Mouse Brain
Common Coordinate Framework (CCFv3). They are **not** under CC BY 4.0 but under the
[terms of use of the Allen Institute](https://alleninstitute.org/legal/terms-of-use): research and other noncommercial use,
and the source must be cited. The Allen areas were also used to compute the means and spreads. We therefore advise to treat the whole file as limited to research and other noncommercial use, unless the Allen Institute permits more.

- Wang Q, Ding SL, Li Y, et al. The Allen Mouse Brain Common Coordinate Framework: a 3D reference atlas. Cell 181:936-953,
  2020. [doi:10.1016/j.cell.2020.04.007](https://doi.org/10.1016/j.cell.2020.04.007)

## Data that is not included

The MIT licence of this repository does not apply to these data. They are not distributed here.

**Feature tables of the International Brain Laboratory (IBL).** Release `2026_W50` of the electrophysiological atlas, under
CC BY 4.0 as described above. This repository contains only the names, sizes and checksums of the files; the tables are
needed only to rebuild the atlas or to repeat the accuracy test. Please cite:

- Saguy A, Yu H, Rai P, et al., International Brain Laboratory. An electrophysiological atlas of the mouse brain. bioRxiv,
  2026. [doi:10.64898/2026.12.12.773144](https://doi.org/10.64898/2026.12.12.773144)
- International Brain Laboratory, et al. A brain-wide map of neural activity during complex behaviour. Nature 645:177-191,
  2025. [doi:10.1038/s41586-025-09235-0](https://doi.org/10.1038/s41586-025-09235-0)

**List of rejected IBL insertions.** The file `pid_qc_filter.py` of ibleatools (MIT licence) is needed to build the atlas. You
download it yourself.

**Allen Mouse Brain Common Coordinate Framework (CCFv3).** Data of the Allen Institute for Brain Science, used under its
[terms of use](https://alleninstitute.org/legal/terms-of-use), which restrict commercial use. The package
[brainglobe-atlasapi](https://github.com/brainglobe/brainglobe-atlasapi) downloads the annotation volume to your computer.
Please cite Wang et al. 2020 (above) and:

- Claudi F, et al. BrainGlobe Atlas API: a common interface for neuroanatomical atlases. Journal of Open Source Software
  5:2668, 2020. [doi:10.21105/joss.02668](https://doi.org/10.21105/joss.02668)

The position of bregma in the CCF follows the convention of the IBL package
[iblatlas](https://github.com/int-brain-lab/iblatlas).

## Further reading

- Steinmetz NA, Aydin C, Lebedeva A, Okun M, et al. Neuropixels 2.0: a miniaturized high-density probe for stable, long-term
  brain recordings. Science 372:eabf4588, 2021. [doi:10.1126/science.abf4588](https://doi.org/10.1126/science.abf4588)
- Siegle JH, Cuevas López A, et al. Open Ephys: an open-source, plugin-based platform for multichannel electrophysiology.
  Journal of Neural Engineering 14:045003, 2017. [doi:10.1088/1741-2552/aa5eea](https://doi.org/10.1088/1741-2552/aa5eea)
- Buccino AP, et al. SpikeInterface, a unified framework for spike sorting. eLife 9:e61834, 2020.
  [doi:10.7554/eLife.61834](https://doi.org/10.7554/eLife.61834)
