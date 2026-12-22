# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Channel maps for the Neuropixels 2.0 four-shank probe (NP2014; also NP2013 and NP2010).

A per-site probability of lying in the target area becomes a map of 384 channels that the probe can really
record, written as IMRO text (Open Ephys Neuropix-PXI plugin, SpikeGLX) and probeinterface JSON.

Modules
    wiring   which sites each channel can be connected to; site table; validation of a map
    select   ``select_channel_map(p_target, n_channels=384, layout="free" | "blocks")``
    io       IMRO / probeinterface JSON / CSV writers, IMRO reader
    report   summary numbers, comparison with the "All Shanks" presets, figure
    presets  presets with all 384 channels in one run on one shank
    cli      ``probe-loc channel-map select | long-shank``

The maps are checked against the wiring rule and by reading the files back. They have NOT been tested on
hardware by the authors: load a new file in the acquisition software and check it before an experiment.
"""
from .io import (  # noqa: F401
    read_imro,
    write_imro,
    write_map_csv,
    write_probeinterface_json,
)
from .presets import long_shank_preset, write_long_shank_presets  # noqa: F401
from .report import compare_presets, plot_channel_map, summarize_map  # noqa: F401
from .select import preset_map, select_channel_map, unconstrained_top_n  # noqa: F401
from .wiring import (  # noqa: F401
    BLOCK_MAP,
    N_CHANNELS,
    SUPPORTED_PART_NUMBERS,
    all_shanks_preset,
    candidates_for_channel,
    channel_of_electrode,
    electrode_of,
    site_table,
    validate_map,
)
