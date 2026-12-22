# Roadmap

This is what the maintainer plans. **The plan may change, and there are no dates.** Comments are welcome as
[issues](https://github.com/wangxuanyu0419/np_probe_localization/issues).

The goal: for any Neuropixels probe that was inserted into the mouse brain and has made a recording, estimate its path and the
brain structure at every site, in any region and not only in the medial frontal cortex. If a target is given, also choose the
best 384 sites. The surgical record gives the first guess and the recording gives the evidence.

## Planned

1. **Reference atlas of the whole brain.** A grid of 100 µm in the Allen CCF, built from public recordings, with a full
   description of the data and an open licence. Today only the medial frontal cortex is covered.
2. **Surgical record as prior.** The planned path, corrected by what was noted during surgery, for example the depth of the
   first contact with the brain. The result contains the path, the structure at every site and the channel map.
3. **More features.** The shape of the spikes differs between signals from cell bodies (somatic) and from nerve fibres
   (axonal). The current source density (CSD) shows the layers of the cortex. Both could inform more than the depth.
4. **Tissue boundaries.** Borders between gray matter, white matter and ventricles are clear in the signal. They should be
   used directly.
5. **Several sessions of one animal.** All depth sweeps of an animal should contribute to one estimate, with a check whether
   the probe has moved.
6. **Test on public recordings from the whole brain.** Each public probe with a known position is treated as a new insertion.
   All probes of the same animal are left out of the atlas (today only the probe itself is), and errors are reported per brain
   region, with and without a surgical plan. Published positions come from histology, for the IBL also aligned to the recorded
   signals, so this test will remain optimistic.
7. **Validation with histology.** The placement of four-shank probes must be compared with the tracks in brain slices.
8. **Hemisphere rule.** The two hemispheres should be separated, so that sites across the midline do not count as target.
9. **Single-shank probes.** Today the command for real recordings expects a four-shank probe.
10. **A simple graphical interface** to enter the plan, look at the result and choose the channels.

## Smaller tasks

- Assign shanks correctly in files that contain only one shank.
- Calibrate how strongly several shanks count together.
- Compare the feature code with the original IBL code on the same raw data.
- Test the channel-map files on a rig with Open Ephys and SpikeGLX.

## Not planned

Spike sorting, and other species than the mouse.
