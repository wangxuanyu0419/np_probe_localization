# Contributing

Thank you for your interest. Bug reports, questions, corrections of the documentation and code are all welcome.

## Never publish data

**Do not put recordings, animal records, surgical notes or personal data into an issue, a pull request or a commit.** This
includes animal names, session dates, file paths that contain names, and screenshots that show them. Use the synthetic demo or
invented values to show a problem. Git ignores the usual data files, but it cannot recognise everything.

## Report a problem

Open an [issue](https://github.com/wangxuanyu0419/np_probe_localization/issues/new/choose) and choose a form. The most useful
reports contain the command, the complete error message and the version (`probe-loc --version`). Reports of
wrong numbers, wrong anatomy or a channel map that did not load are especially helpful.

## Set up

```bash
git clone https://github.com/wangxuanyu0419/np_probe_localization.git
cd np_probe_localization
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"
```

## Tests

```bash
ruff check .
python -m pytest
python examples/synthetic_demo.py
```

The tests use synthetic data. Some need the Allen atlas, the downloaded reference atlas or the IBL tables and are skipped
if these are missing. Three tests compare the probe geometry with the library of probeinterface. They download two small files (2.4 MB each) on first use and are
skipped without a network. GitHub runs
the same three commands for every pull request.

## Send a change

1. For a larger change, open an issue first, so that we can agree on the direction.
2. Create a branch from `main` with a short name, for example `fix-shank-order`.
3. Make one change per pull request. Add a test that fails without the change.
4. Run the three commands above.
5. Describe in the pull request what changes and why. If results change, show the numbers before and after, and add a line to
   [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

**Changes of the method** (atlas, likelihood, prior, default settings) need an issue with the reason and a
comparison, best with `probe-loc validate-ibl`. The maintainer decides on them.

## Conventions

| Topic | Rule |
|---|---|
| Units | Micrometres, degrees, seconds and volts inside the code. The unit is part of the name: `depth_um`, `pitch_deg`. Animal files use millimetres (`_mm`) |
| Brain coordinates | Allen CCF, 10 µm, axes in the order AP, DV, ML, counted from the front, top and right corner of the volume |
| Surgical coordinates | From bregma, anterior positive, ML positive on both sides with a separate `hemisphere` |
| Probe | Shank 0 to 3 and site 0 to 1279 as numbered by the hardware. `y_um` is the height above the lowest site |
| Code style | `ruff` with the settings in `pyproject.toml`, 120 characters per line |
| Documentation | Every module says what goes in, what comes out and which assumptions it makes. Plain English, short sentences |
| Randomness | Always with a fixed seed that can be changed |
| Private information | No personal paths, names or addresses. `tests/test_repository.py` checks the common cases |

## Code written with AI

Most of this repository was written by AI coding agents ([README](README.md#how-this-code-was-written)). AI tools are allowed, but
the origin must be visible:

- A new file written mainly by an AI starts with the line
  `# AI-authored; not yet reviewed by a human. See README, section 'How this code was written'.`
- Say in the pull request which parts were written by an AI and what you checked yourself.
- A person who has read and tested a whole file may replace the line by
  `# AI-authored; reviewed by <name>, <date>.` in a separate commit.
- You are responsible for what you send, whoever wrote it.

## Code and data of others

Add the source and its licence to [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) when you port code. Do not add code under
the GPL, and do not add data files. The only published data file is the reference atlas. It is attached to the release and
is not in git; the repository holds its description (`.json`).

## Licence

By sending a contribution you agree that it is published under the [MIT licence](LICENSE).
