# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""probe_loc: where does a chronically implanted Neuropixels 2.0 four-shank probe sit in the brain?

Sub-packages
    probe_loc.ephys_atlas  Bayesian localisation of the probe in an electrophysiological reference atlas.
    probe_loc.channel_map  Channel maps (Open Ephys / SpikeGLX IMRO files) for a target brain area.

Helper modules: ``config`` (files and folders), ``atlas`` (Allen CCF access and bregma conversion),
``trajectory`` (rigid probe rotations), ``geometry`` (site coordinates to shank / column / bank),
``lfp`` and ``csd`` (array-based LFP and current-source-density functions).
"""

__version__ = "0.2.0"
