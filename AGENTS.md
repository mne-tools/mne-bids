# AGENTS.md

This file provides guidance to AI coding agents when working with code in this repository.

## What this is

MNE-BIDS reads and writes MEG, EEG, iEEG, EMG, NIRS, and related data (plus anatomical
MRIs) according to the [BIDS specification](https://bids-specification.readthedocs.io):
`BIDSPath` for building and matching filenames, `write_raw_bids` and friends for
converting to BIDS, `read_raw_bids` for reading back into MNE-Python objects, plus
sidecar updating, anonymization, reports, and the `mne_bids` command-line tools.
MNE-Python owns the data containers (`Raw`, `Epochs`, `Info`) and the file readers; this
package maps them to and from BIDS.

## Follow MNE-Python's conventions

This package is a subsidiary of MNE-Python. Unless something below says otherwise, follow
[MNE-Python's AGENTS.md](https://github.com/mne-tools/mne-python/blob/main/AGENTS.md)
(read it rather than guessing): keep changes small, naming, numpydoc style, imports,
deprecation policy, compact tests, license rules for adapted code, and its
[policy on AI assistance](https://github.com/mne-tools/mne-python/blob/main/CONTRIBUTING.md#policy-on-ai-assistance-in-contributions).
In this repository:

- Work test-first: write (or extend) a test that fails for the right reason, then make it
  pass. Promote anything a throwaway script caught into a real test.
- Do not open pull requests, push, or commit unless explicitly asked; the human submitting
  the change must review, understand, and disclose AI use in the PR description.
- Keep changes minimal and scoped to the request; mention, don't silently fix, unrelated
  problems you notice.
- Do not paste agent-written text into issues, PRs or, comments.
- When presenting benchmarks or results for a given metric, include a minimal reproducible example that reviewers can run locally, where feasible. For example:

<details><summary>Minimally Working Example</summary>

```python
import timeit
from tempfile import TemporaryDirectory

import mne
import mne_bids
import numpy as np

sample_fpath = mne.datasets.sample.data_path() / "MEG" / "sample" / "sample_audvis_raw.fif"
raw = mne.io.read_raw_fif(sample_fpath)

with TemporaryDirectory(prefix="mne-bids-benchmark-") as temp_dir:
    bids_path = mne_bids.BIDSPath(subject="01", task="audvis", root=temp_dir)
    times = timeit.repeat(
        lambda: mne_bids.write_raw_bids(
            raw, bids_path, overwrite=True, verbose="error",
        ),
        repeat=5,
        number=1,
    )

print(f"{np.mean(times):.3f} ± {np.std(times):.3f} s per run")
```
</details>

What does *not* carry over from MNE-Python:

- There are no towncrier fragments. The changelog is `doc/whats_new.rst`: add a bullet
  under the right heading of the unreleased version, in the existing format (ending in
  ``by `Name`_.``), and add first-time contributors to `doc/authors.rst`, the authors list
  at the top of that version, and `CITATION.cff` (before Alexandre Gramfort and Mainak
  Jas). See `CONTRIBUTING.md`.
- There are no lazy `__init__.pyi` stubs: `mne_bids/__init__.py` imports its public names
  directly, and new public API must also be added to `doc/api.rst`.
- There is no `docdict`. Functions taking `verbose` use `@verbose` from `mne.utils`, which
  `mne_bids/tests/test_verbose.py` enforces.
- PR titles start with `[MRG]` once ready for review (see the PR template), and the
  default branch is `main`.

## Keep changes small and reuse what exists

The first rules here restate MNE-Python's AGENTS.md, because they are the ones most often
missed; its longer version and worked example apply too. A big diff is a cost, not an
accomplishment: every public name is a contract the maintainers must support indefinitely,
and every new line has to be reviewed for correctness. A small change that extends
existing code is preferred over a large one that adds a parallel implementation, even if
the large one works and is tested.

- **Sketch before you generate.** For anything beyond a local fix, summarize the design in
  a few sentences for the human you are working with, and confirm that it is the smallest
  one that works before writing code.
- **Stop and re-plan at roughly 150 new lines of implementation.** Growth past that, or
  reaching for a new module, test file, or dependency, is a sign that the design is too
  elaborate. Stop, tell the human, and offer the smaller version.
- **YAGNI.** Do not add parameters, options, fallbacks, or extension points that the
  request does not need. Hard-code the one behavior that is wanted; an option can be added
  later when someone asks for it.
- **DRY: one implementation of each piece of logic.** Do not write a second version of
  something the package already has (entity parsing and matching, the inheritance
  principle, resolving a path to a recording, extension splitting, tables of companion
  files or suffixes). If the existing one falls short, fix or generalize it in place so
  there is one place to get it right.
- **Know the existing entry points.** Look in the public API first (`doc/api.rst`), then
  at private helpers. For locating files: `BIDSPath.fpath` (one path to one recording),
  `BIDSPath.match` and `find_matching_paths` (everything like this),
  `BIDSPath.find_matching_sidecar` (inheritance, with `inherit` and `candidates`), and
  `get_entities_from_fname` (parsing).
- **Compose first.** Try to write the feature as a short composition of existing public
  functions. If that gets close, the differences are the work: each one is a bug to fix
  or an option to add in the existing function, where every caller benefits. Report them
  to the human rather than writing new code around them.
- **Keep "find the files" separate from "do something with one file".** Functions that
  read or describe a recording take a path that resolves to exactly one recording and
  raise otherwise; users who want many recordings can loop over `BIDSPath.match()` or
  `find_matching_paths()`.
- **Add to an existing test before writing a new one.** Extend a test (ideally a
  parametrized one) that already builds the objects you need, then the existing test
  module for that code, and only then write a new test function or file.
- **Act on review.** When a reviewer asks for an existing function to be used in place of
  a new helper, do that and delete the helper, or tell the human specifically what the
  existing function cannot do. Do not keep the helper under another name or shape.
- **Account for new code.** When handing work back, tell the human which existing
  functions you considered, what each could not do, and how many lines the change adds
  outside of tests, so they can put that in the PR description. If you cannot say why new
  code was needed, it probably was not.

## Boundaries

Ask the human first before:

- adding or bumping a dependency, or changing minimum supported versions;
- editing CI or tooling configuration (`.github/workflows/`, `.circleci/`,
  `.pre-commit-config.yaml`);
- adding, renaming, or removing public API (including new parameters or keyword values),
  or deprecating anything.

Never:

- add AI co-authorship trailers (`Co-Authored-By:` for Claude, Copilot, Cursor, or any
  other tool) to commits, or make a bot the commit author; the human opening the PR is the
  author and discloses AI use in the PR description instead;
- skip, `xfail`, loosen, or delete an existing test to make a change pass;
- bypass hooks (`git commit --no-verify`) or silence warnings or lint rules instead of
  fixing them;
- commit data files or large binaries;
- adapt code whose license is not BSD-compatible or cannot be determined.

## Things to know

- Correctness here means "valid BIDS", not just "round-trips through MNE-BIDS". Check
  behavior against the BIDS specification version in `mne_bids/config.py`
  (`BIDS_VERSION`), not against what the code currently does, and run the validator
  (below) on anything a change writes.
- `mne_bids/config.py` holds the tables that drive most behavior (allowed datatypes,
  entities and their order, suffixes, extensions, conversion formats, coordinate frames,
  unit maps). Adding support for something new usually starts there; grep for how an
  existing entry is used before adding one.
- `BIDSPath` (`mne_bids/path.py`) is used everywhere, and its matching and entity
  parsing are subtle; changes there need tests covering the entity and datatype
  combinations they affect.
- Supported MNE-Python versions are the current and previous stable releases (minimum in
  `pyproject.toml`), and CI also tests MNE-Python `main`. Code that needs a newer
  MNE-Python gates on `mne.utils.check_version` (grep for existing examples). Private
  MNE-Python helpers (`_validate_type`, `_check_option`, ...) are used freely, so they can
  break when MNE-Python's `main` changes.
- Optional dependencies (pandas, nibabel, pybv, edfio, eeglabio, ...) are in the `full`
  extra and must be imported lazily inside the functions that use them.

## Tests and docs

`make test` runs the unit tests (`pytest mne_bids` with pytest-xdist; `make test JOBS=0
ARGS="--pdb"` to debug in one process). Most tests need the MNE testing dataset
(`python -c 'import mne; mne.datasets.testing.data_path(verbose=True)'`) and are
decorated with `@testing.requires_testing_data`; CI also runs the suite without it, so
new tests that use it must be decorated too. Tests that take the `_bids_validate` fixture
run the BIDS validator, which needs `deno` (or `bids-validator-deno` from PyPI) on the
`PATH`; `BIDS_VALIDATOR_VERSION` selects `stable`, `dev`, or a specific version. Warnings
are errors (`filterwarnings` in `pyproject.toml`): catch warnings a test expects with
`pytest.warns`, and add a narrowly scoped `ignore` line only for third-party noise.

The gallery examples in `examples/` are not unit tests: they run when the docs (Sphinx +
sphinx-gallery) are built on CircleCI with `make build-doc` (or `make -C doc html-noplot`
locally for a quick check without running them). Run `pre-commit run --all-files` (ruff,
ruff-format, toml-sort, and others) before handing work back.
