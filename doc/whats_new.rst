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
* `Ashish Simon Rattan`_

The following authors had contributed before. Thank you for sticking around! 🤘

* None yet

Detailed list of changes
~~~~~~~~~~~~~~~~~~~~~~~~

🚀 Enhancements
^^^^^^^^^^^^^^^

- Add ``recordings_only`` to :func:`mne_bids.find_matching_paths` and :meth:`mne_bids.BIDSPath.match` to return one file per recording, and add the BIDS imaging datatypes to the recording extensions known to MNE-BIDS, by `Bruno Aristimunha`_ (:gh:`1748`)
- :func:`mne_bids.read_raw_bids` now reads ``.nwb`` files with ``mne.io.read_raw_nwb`` (MNE-Python >= 1.14), by `Bruno Aristimunha`_ (:gh:`1752`)

🧐 API and behavior changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- :meth:`mne_bids.BIDSPath.get_empty_room_candidates` is deprecated in favor of :meth:`mne_bids.BIDSPath.find_empty_room_candidates`, matching the other ``find_*`` methods that return paths, and will be removed in 0.23, by `Bruno Aristimunha`_ (:gh:`1770`)
- :func:`mne_bids.get_head_mri_trans` now raises a ``ValueError`` if ``datatype`` or ``suffix`` of ``bids_path`` is not set, or if ``fs_subject`` is ``None``, completing the deprecations started in version 0.10, by `Bruno Aristimunha`_ (:gh:`1769`)
- MNE-BIDS now writes BIDS version 1.11.2, and the age ``Units`` in ``participants.json`` as ``"year"`` (as BIDS 1.11.2 requires; ``"years"`` is still read), by `Bruno Aristimunha`_ (:gh:`1767`)

🛠 Requirements
^^^^^^^^^^^^^^^

- None yet

🪲 Bug fixes
^^^^^^^^^^^^

- Fix :meth:`mne_bids.BIDSPath.find_matching_sidecar` with ``inherit=True`` or ``candidates`` missing ``electrodes.tsv`` and ``coordsystem.json`` files that have a ``space`` entity, by `Bruno Aristimunha`_ (:gh:`1751`)
- Fix :attr:`mne_bids.BIDSPath.fpath` looking in the wrong folder, or raising "No electrophysiological data found", for a suffix such as ``T1w`` when ``datatype`` is not set, by `Bruno Aristimunha`_ (:gh:`1738`)
- :func:`mne_bids.write_raw_bids` now writes the correct ``Manufacturer`` to the MEG sidecar for CTF, KIT/Yokogawa and 4D Magnes data written with ``format="FIF"`` (recognized by the sensor coil types) instead of ``"Elekta"``, by `Christian Brodbeck`_ (:gh:`1765`)
- :func:`mne_bids.write_raw_bids` no longer fails with a ``TypeError`` for KIT/Yokogawa data stored as FIF, by `Christian Brodbeck`_ (:gh:`1765`)
- :func:`mne_bids.write_raw_bids` now writes the BIDS keywords ``"Neuromag/Elekta/Megin"`` (instead of ``"Elekta"``) and ``"BTi/4D"`` (instead of ``"4D Magnes"``) to the ``Manufacturer`` field of the MEG sidecar, by `Ashish Simon Rattan`_ (:gh:`1772`)
- :func:`mne_bids.read_raw_bids` no longer fails on ``.fif`` symbolic links whose target has no ``.fif`` extension (for example in a Hugging Face Hub cache), by `Varun Bajpai`_ (:gh:`1749`)
- :func:`mne_bids.write_anat` now adds the anatomical image to ``scans.tsv``, like :func:`mne_bids.write_raw_bids` does for recordings, by `Bruno Aristimunha`_ (:gh:`1768`)

⚕️ Code health
^^^^^^^^^^^^^^

- :func:`mne_bids.inspect_dataset` and :func:`mne_bids.anonymize_dataset` now find the recordings with ``recordings_only`` of :func:`mne_bids.find_matching_paths`, so :func:`mne_bids.inspect_dataset` no longer opens the ``split-02`` and later parts of a split recording on their own, by `Bruno Aristimunha`_ (:gh:`1757`)
- :func:`mne_bids.read_raw_bids` now reads ``participants.tsv`` through the same cached parser as :func:`mne_bids.read_participants`, and the tests read it with the public function, by `Bruno Aristimunha`_ (:gh:`1756`)

:doc:`Find out what was new in previous releases <whats_new_previous_releases>`
