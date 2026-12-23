# Documentation

Start with the [README of the project](../README.md). It explains the purpose, the installation and the main steps.

| Document | Read it if you want to know |
|---|---|
| [methods.md](methods.md) | how the estimate is made: reference atlas, features, model, sampling, channel choice, all constants |
| [input_data.md](input_data.md) | what to record, which NWB fields are needed, how folders and output tables are organised |
| [channel_map.md](channel_map.md) | how channels are wired to sites, what an `.imro` file contains, how to load and check it |
| [validation_ibl.md](validation_ibl.md) | how accurate the method was on held-out recordings, and where it failed |
| [roadmap.md](roadmap.md) | what is planned |

Other files:

- [configs/animals/README.md](../configs/animals/README.md): the file with the surgical plan of one animal
- [data/README.md](../data/README.md): the reference atlas file, and external data that is not part of the repository
- [CONTRIBUTING.md](../CONTRIBUTING.md): how to report a problem or change the code
- [CHANGELOG.md](../CHANGELOG.md): changes per version
- [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md): code and data of others

## Terms

| Term | Meaning |
|---|---|
| Site (electrode) | One of the 5120 recording contacts of the probe, 1280 per shank |
| Channel | One of the 384 recording lines. Each channel is connected to one site at a time |
| Bank | 384 consecutive sites of one shank; within a bank each channel occurs once. The bank number tells which of its possible sites a channel uses |
| Depth sweep | A set of short recordings that together cover the length of the shanks |
| Insertion | One probe placed once into a brain |
| Reference atlas (template) | Expected signal per position, built from recordings with known positions. The one of this package is `brainwide_v1` |
| CCF | Common Coordinate Framework, version 3, the mouse brain atlas of the Allen Institute |
| AP, ML, DV | Anterior-posterior, medio-lateral, dorso-ventral direction |
| Bregma | Landmark on the skull, the zero point of surgical coordinates |
| AP band, LF band | High-frequency part of the signal with the spikes ("action potential") and low-frequency part ("local field"). Note the two meanings of AP |
| Prior, likelihood, posterior | What is assumed before the recording, how well a position explains the recording, and the combination of both |
| Track | The path of one shank through the brain |
| SD | Standard deviation |
