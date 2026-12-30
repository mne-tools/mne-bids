:orphan:

.. _whats_new:

.. currentmodule:: mne_bids

.. include:: authors.rst

What's new?
===========

.. _changes_0_22:

Version 0.22 (unreleased)
-------------------------

👩🏽‍💻 Authors
~~~~~~~~~~~~~~~

The following authors contributed for the first time. Thank you so much! 🤩

* `Christian Brodbeck`_
* `Varun Bajpai`_

The following authors had contributed before. Thank you for sticking around! 🤘

* None yet

Detailed list of changes
~~~~~~~~~~~~~~~~~~~~~~~~

🚀 Enhancements
^^^^^^^^^^^^^^^

- Add ``recordings_only`` to :func:`mne_bids.find_matching_paths` and :meth:`mne_bids.BIDSPath.match` to return one file per recording, and add the BIDS imaging datatypes to the recording extensions known to MNE-BIDS, by `Bruno Aristimunha`_ (:gh:`1748`)
- Add ``overrides=dict(duration_unit=...)`` to :func:`mne_bids.read_raw_bids` for ``events.tsv`` durations in milliseconds or samples, with ``"auto"`` to guess the unit, and warn when durations do not look like seconds, by `Bruno Aristimunha`_ (:gh:`1754`)
- :func:`mne_bids.read_raw_bids` now reads ``.nwb`` files with ``mne.io.read_raw_nwb`` (MNE-Python >= 1.14), by `Bruno Aristimunha`_ (:gh:`1752`)

🧐 API and behavior changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- None yet

🛠 Requirements
^^^^^^^^^^^^^^^

- None yet

🪲 Bug fixes
^^^^^^^^^^^^

- Fix :attr:`mne_bids.BIDSPath.fpath` looking in the wrong folder, or raising "No electrophysiological data found", for a suffix such as ``T1w`` when ``datatype`` is not set, by `Bruno Aristimunha`_ (:gh:`1738`)
- :func:`mne_bids.write_raw_bids` now writes the correct ``Manufacturer`` to the MEG sidecar for CTF, KIT/Yokogawa and 4D Magnes data written with ``format="FIF"`` (recognized by the sensor coil types) instead of ``"Elekta"``, by `Christian Brodbeck`_ (:gh:`1765`)
- :func:`mne_bids.write_raw_bids` no longer fails with a ``TypeError`` for KIT/Yokogawa data stored as FIF, by `Christian Brodbeck`_ (:gh:`1765`)
- :func:`mne_bids.read_raw_bids` no longer fails on ``.fif`` symbolic links whose target has no ``.fif`` extension (for example in a Hugging Face Hub cache), by `Varun Bajpai`_ (:gh:`1749`)

⚕️ Code health
^^^^^^^^^^^^^^

- :func:`mne_bids.read_raw_bids` now reads ``participants.tsv`` through the same cached parser as :func:`mne_bids.read_participants`, and the tests read it with the public function, by `Bruno Aristimunha`_ (:gh:`1756`)

:doc:`Find out what was new in previous releases <whats_new_previous_releases>`
