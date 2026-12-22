# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.
"""Localisation of a probe from its electrophysiology and the surgical plan.

Modules
    pipeline       One call per recording: feature table + plan -> posterior, site areas, channel maps.
    observation    Feature table -> binned observation, outside-brain model, likelihood of a recording.
    localize       Prior, placement of the probe, importance sampler, area probabilities.
    likelihood     Student-t likelihood with a profiled offset and gain; binning.
    grid, build    The gridded reference atlas and how it is estimated; ``build_cli`` is its command line.
    reference      IBL reference channels: loading, quality control, areas, feature transforms.
    features, dsp, feature_spec   Per-channel features of NWB recordings, defined as in the IBL tables.
    validate_ibl   Leave-one-insertion-out validation and temperature calibration.
    fetch_tables   Download (if served) and checksum test of the IBL tables.
    synthetic      Synthetic atlas and recording for the demo and the tests.
    report, figures   Figures of a run and of the atlas build / validation.
"""
