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

* `Varun Bajpai`_

The following authors had contributed before. Thank you for sticking around! 🤘

* None yet

Detailed list of changes
~~~~~~~~~~~~~~~~~~~~~~~~

🚀 Enhancements
^^^^^^^^^^^^^^^

- Add ``recordings_only`` to :func:`mne_bids.find_matching_paths` and :meth:`mne_bids.BIDSPath.match` to return one file per recording, and add the BIDS imaging datatypes to the recording extensions known to MNE-BIDS, by `Bruno Aristimunha`_ (:gh:`1748`)

🧐 API and behavior changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- :meth:`mne_bids.BIDSPath.get_empty_room_candidates` is deprecated in favor of :meth:`mne_bids.BIDSPath.find_empty_room_candidates`, matching the other ``find_*`` methods that return paths, and will be removed in 0.23, by `Bruno Aristimunha`_ (:gh:`PRNUM`)

🛠 Requirements
^^^^^^^^^^^^^^^

- None yet

🪲 Bug fixes
^^^^^^^^^^^^

- :func:`mne_bids.read_raw_bids` no longer fails on ``.fif`` symbolic links whose target has no ``.fif`` extension (for example in a Hugging Face Hub cache), by `Varun Bajpai`_ (:gh:`1749`)

⚕️ Code health
^^^^^^^^^^^^^^

- None yet

:doc:`Find out what was new in previous releases <whats_new_previous_releases>`
