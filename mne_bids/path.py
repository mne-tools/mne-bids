"""BIDS compatible path functionality."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import contextvars
import copy
import fnmatch
import glob
import inspect
import json
import os
import re
import shutil as sh
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime
from io import StringIO
from operator import attrgetter
from os import path as op
from pathlib import Path
from textwrap import indent

import numpy as np
from mne.utils import _check_fname, _validate_type, logger, verbose

from mne_bids._fileio import _open_lock
from mne_bids.config import (
    _BIDS_DATATYPES,
    ALLOWED_DATATYPE_EXTENSIONS,
    ALLOWED_DATATYPES,
    ALLOWED_FILENAME_EXTENSIONS,
    ALLOWED_FILENAME_SUFFIX,
    ALLOWED_PATH_ENTITIES,
    ALLOWED_PATH_ENTITIES_SHORT,
    ALLOWED_SPACES,
    ENTITY_VALUE_TYPE,
    EPHY_ALLOWED_DATATYPES,
    _get_readers,
)
from mne_bids.tsv_handler import (
    _detect_file_encoding,
    _drop,
    _from_tsv,
    _read_tsv_rows,
    _to_tsv,
    _typed_row,
)
from mne_bids.utils import (
    _check_empty_room_basename,
    _check_key_val,
    _ensure_tuple,
    param_regex,
    warn,
)

# Take all possible data types from "entity" table (Appendix in BIDS spec)
# https://bids-specification.readthedocs.io/en/latest/appendices/entity-table.html
_DATATYPE_LIST = (  # must be alphabetical
    "anat",
    "beh",
    "dwi",
    "eeg",
    "emg",
    "fmap",
    "func",
    "ieeg",
    "meg",
    "nirs",
)


def _find_empty_room_candidates(bids_path):
    """Get matching empty-room file for an MEG recording."""
    # Check whether we have a BIDS root.
    bids_root = bids_path.root
    if bids_root is None:
        raise ValueError(
            'The root of the "bids_path" must be set. '
            'Please use `bids_path.update(root="<root>")` '
            "to set the root of the BIDS folder to read."
        )

    bids_path = bids_path.copy()

    datatype = "meg"  # We're only concerned about MEG data here
    # Create a path for the empty-room directory to be used for matching.
    emptyroom_dir = BIDSPath(root=bids_root, subject="emptyroom").directory

    # Find matching "task-noise" files in the same directory as the recording.
    noisetask_path = bids_path.update(
        split=None, run=None, task="noise", datatype=datatype, suffix=datatype
    )

    allowed_extensions = list(_get_readers("reader"))

    # Get possible noise task files in the same directory as the recording.
    noisetask_tmp = [
        candidate
        for candidate in noisetask_path.match()
        if candidate.extension in allowed_extensions
    ]
    # For some reason a single file can produce multiple hits in the match function.
    # Remove dups
    noisetask_fns = []
    for i in range(len(noisetask_tmp)):
        fn = noisetask_tmp.pop()
        if len(noisetask_tmp) == 0 or not any(
            fn.fpath == f.fpath for f in noisetask_fns
        ):
            noisetask_fns.append(fn)

    # If we have more than one noise task file, we need to disambiguate.
    # It might be that it's a
    # split recording.
    if len(noisetask_fns) > 1 and any(path.split is not None for path in noisetask_fns):
        noisetask_path.update(split="01")
        noisetask_fns = [
            candidate
            for candidate in noisetask_path.match()
            if candidate.extension in allowed_extensions
        ]

    # If it wasn't a split recording, warn the user that something is wonky,
    # then resort to looking for sub-emptyroom recordings and date-matching.
    if len(noisetask_fns) > 1:
        msg = (
            "Found more than one matching noise task file."
            " Falling back to looking for sub-emptyroom recordings and date-matching."
        )
        warn(msg)
        noisetask_fns = []
    elif len(noisetask_fns) == 1:
        return noisetask_fns[0]

    if not emptyroom_dir.exists() and not noisetask_fns:
        return list()

    # Check the 'emptyroom' subject for empty-room recording sessions.
    emptyroom_session_dirs = [
        x
        for x in emptyroom_dir.iterdir()
        if x.is_dir() and str(x.name).startswith("ses-")
    ]
    if not emptyroom_session_dirs:  # No session sub-directories found
        emptyroom_session_dirs = [emptyroom_dir]

    # Now try to discover all recordings inside the session directories.
    candidate_er_fnames = []
    for session_dir in emptyroom_session_dirs:
        dir_contents = glob.iglob(
            op.join(session_dir, datatype, f"sub-emptyroom_*_{datatype}*")
        )
        for item in dir_contents:
            item = Path(item)
            if (item.suffix in allowed_extensions) or (
                not item.suffix and item.is_dir()
            ):  # Hopefully BTi?
                candidate_er_fnames.append(item.name)

    candidates = list()
    for er_fname in candidate_er_fnames:
        # get entities from filenamme
        er_bids_path = get_bids_path_from_fname(er_fname, check=False)
        er_bids_path.subject = "emptyroom"  # er subject entity is different
        er_bids_path.root = bids_root
        er_bids_path.datatype = "meg"
        candidates.append(er_bids_path)

    return candidates


def _find_matched_empty_room(bids_path):
    from mne_bids import read_raw_bids  # avoid circular import.

    candidates = _find_empty_room_candidates(bids_path)
    # If a single candidate is returned, then there's a same-session noise
    # task recording that takes priority.
    if not isinstance(candidates, list):
        return candidates

    # Walk through recordings, trying to extract the recording date:
    # First, from the filename; and if that fails, from `info['meas_date']`.
    best_er_bids_path = None
    min_delta_t = np.inf
    date_tie = False
    failed_to_get_er_date_count = 0
    bids_path = bids_path.copy().update(datatype="meg")
    _, ext = _parse_ext(bids_path.fpath)
    extra_params = None
    if ext == ".fif":
        extra_params = dict(allow_maxshield="yes")
    raw = read_raw_bids(bids_path=bids_path, extra_params=extra_params)
    if raw.info["meas_date"] is None:
        raise ValueError(
            "The provided recording does not have a measurement "
            "date set. Cannot get matching empty-room file."
        )
    ref_date = raw.info["meas_date"]
    del bids_path, raw
    for er_bids_path in candidates:
        # get entities from filenamme
        er_meas_date = None

        # Try to extract date from filename.
        if er_bids_path.session is not None:
            try:
                er_meas_date = datetime.strptime(er_bids_path.session, "%Y%m%d")
            except (ValueError, TypeError):
                # There is a session in the filename, but it doesn't encode a
                # valid date.
                pass

        if er_meas_date is None:  # No luck so far! Check info['meas_date']
            er_raw = read_raw_bids(bids_path=er_bids_path, extra_params=extra_params)

            er_meas_date = er_raw.info["meas_date"]
            if er_meas_date is None:  # There's nothing we can do.
                failed_to_get_er_date_count += 1
                continue

        er_meas_date = er_meas_date.replace(tzinfo=ref_date.tzinfo)
        delta_t = er_meas_date - ref_date

        if abs(delta_t.total_seconds()) == min_delta_t:
            date_tie = True
        elif abs(delta_t.total_seconds()) < min_delta_t:
            min_delta_t = abs(delta_t.total_seconds())
            best_er_bids_path = er_bids_path
            date_tie = False

    if failed_to_get_er_date_count > 0:
        msg = (
            f"Could not retrieve the empty-room measurement date from "
            f"a total of {failed_to_get_er_date_count} recording(s)."
        )
        warn(msg)

    if date_tie:
        msg = (
            "Found more than one matching empty-room measurement with the "
            "same recording date. Selecting the first match."
        )
        warn(msg)

    return best_er_bids_path


# ``basename`` is built for every BIDSPath, so invert this once at import
# rather than per entity per call
LONG_TO_SHORT_ENTITY = {
    long: short for short, long in ALLOWED_PATH_ENTITIES_SHORT.items()
}
_UNSET_ENTITIES = dict.fromkeys(f"_{key}" for key in LONG_TO_SHORT_ENTITY)
_get_entity_values = attrgetter(*_UNSET_ENTITIES)


class BIDSPath:
    """A BIDS path object.

    BIDS filename prefixes have one or more pieces of metadata in them. They
    must follow a particular order, which is followed by this function. This
    will generate the *prefix* for a BIDS filename that can be used with many
    subsequent files, or you may also give a suffix that will then complete
    the file name.

    BIDSPath allows dynamic updating of its entities in place, and operates
    similar to :class:`python:pathlib.Path`. In addition, it can query multiple paths
    with matching BIDS entities via the ``match`` method.

    Note that not all parameters are applicable to each suffix of data. For
    example, electrode location TSV files do not need a "task" field.

    Parameters
    ----------
    subject : str | None
        The subject ID. Corresponds to "sub".
    session : str | None
        The acquisition session. Corresponds to "ses".
    task : str | None
        The experimental task. Corresponds to "task".
    acquisition : str | None
        The acquisition parameters. Corresponds to "acq".
    run : int | None
        The run number. Corresponds to "run".
    processing : str | None
        The processing label. Corresponds to "proc".
    recording : str | None
        The recording name. Corresponds to "recording".
    space : str | None
        The coordinate space for anatomical and sensor location
        files (e.g., ``*_electrodes.tsv``, ``*_markers.mrk``).
        Corresponds to "space".
        Note that valid values for ``space`` must come from a list
        of BIDS keywords as described in the BIDS specification.
    split : int | None
        The split of the continuous recording file for ``.fif`` data.
        Corresponds to "split".
    description : str | None
        This corresponds to the BIDS entity ``desc``. It is used to provide
        additional information for derivative data, e.g., preprocessed data
        may be assigned ``description='cleaned'``.

        .. versionadded:: 0.11
    tracking_system : str | None
        The motion tracking system label for Motion-BIDS data. This corresponds
        to the BIDS entity ``tracksys``. For example,
        ``tracking_system="omcA"`` produces filenames containing
        ``tracksys-omcA``.

        .. versionadded:: 0.18
    root : path-like | None
        The root directory of the BIDS dataset.
    suffix : str | None
        The filename suffix. This is the entity after the
        last ``_`` before the extension. E.g., ``'channels'``.
        The following filename suffix's are accepted:
        'meg', 'markers', 'eeg', 'ieeg', 'T1w',
        'participants', 'scans', 'electrodes', 'coordsystem',
        'channels', 'events', 'headshape', 'digitizer',
        'beh', 'physio', 'stim'.
    extension : str | None
        The extension of the filename. E.g., ``'.json'``.
    datatype : str
        The BIDS data type, e.g., ``'anat'``, ``'func'``, ``'eeg'``, ``'meg'``,
        ``'ieeg'``.
    check : bool
        If ``True``, enforces BIDS conformity. Defaults to ``True``.
    **entities : dict
        Additional BIDS schema entities by long name (e.g., ``echo``,
        ``reconstruction``, ``direction``, ``tracer``, ``part``).

    Attributes
    ----------
    entities : dict
        A dictionary of the BIDS entities and their values:
        ``subject``, ``session``, ``task``, ``acquisition``,
        ``run``, ``processing``, ``space``, ``recording``,
        ``split``, ``description``, ``suffix``, and ``extension``.
    datatype : str | None
        The data type, i.e., one of ``'meg'``, ``'eeg'``, ``'ieeg'``,
        ``'anat'``.
    basename : str
        The basename of the file path. Similar to ``os.path.basename(fpath)``.
    root : pathlib.Path
        The root of the BIDS path.
    directory : pathlib.Path
        The directory path.
    fpath : pathlib.Path
        The full file path.
    check : bool
        Whether to enforce BIDS conformity.

    Notes
    -----
    BIDS entities are generally separated with a ``"_"`` character, while
    entity key/value pairs are separated with a ``"-"`` character.
    There are checks performed to make sure that there are no ``'-'``, ``'_'``,
    or ``'/'`` characters contained in any entity keys or values.

    To represent a filename such as ``dataset_description.json``,
    one can set ``check=False``, and pass ``suffix='dataset_description'``
    and ``extension='.json'``.

    ``BIDSPath`` can also be used to represent file and folder names of data
    types that are not yet supported through MNE-BIDS, but are recognized by
    BIDS. For example, one can set ``datatype`` to ``dwi`` or ``func`` and
    pass ``check=False`` to represent diffusion-weighted imaging and
    functional MRI paths.

    Examples
    --------
    Generate a BIDSPath object and inspect it

    >>> bids_path = BIDSPath(subject='test', session='two', task='mytask',
    ...                      suffix='ieeg', extension='.edf', datatype='ieeg')
    >>> print(bids_path.basename)
    sub-test_ses-two_task-mytask_ieeg.edf
    >>> bids_path
    BIDSPath(
    root: None
    datatype: ieeg
    basename: sub-test_ses-two_task-mytask_ieeg.edf)

    Copy and update multiple entities at once

    >>> new_bids_path = bids_path.copy().update(subject='test2',
    ...                                         session='one')
    >>> print(new_bids_path.basename)
    sub-test2_ses-one_task-mytask_ieeg.edf

    Printing a BIDSPath will show a relative path when ``root`` is not set

    >>> print(new_bids_path)
    sub-test2/ses-one/ieeg/sub-test2_ses-one_task-mytask_ieeg.edf

    Setting ``suffix`` without an identifiable datatype will make
    BIDSPath try to guess the datatype

    >>> new_bids_path = new_bids_path.update(suffix='channels',
    ...                                      extension='.tsv')
    >>> print(new_bids_path)
    sub-test2/ses-one/ieeg/sub-test2_ses-one_task-mytask_channels.tsv

    You can set a new root for the BIDS dataset. Let's see what the
    different properties look like for our object:

    >>> new_bids_path = new_bids_path.update(root='/bids_dataset')
    >>> print(new_bids_path.root.as_posix())
    /bids_dataset
    >>> print(new_bids_path.basename)
    sub-test2_ses-one_task-mytask_channels.tsv
    >>> print(new_bids_path)
    /bids_dataset/sub-test2/ses-one/ieeg/sub-test2_ses-one_task-mytask_channels.tsv
    >>> print(new_bids_path.directory.as_posix())
    /bids_dataset/sub-test2/ses-one/ieeg
    """

    def __init__(
        self,
        subject=None,
        session=None,
        task=None,
        acquisition=None,
        run=None,
        processing=None,
        recording=None,
        space=None,
        split=None,
        description=None,
        tracking_system=None,
        root=None,
        suffix=None,
        extension=None,
        datatype=None,
        check=True,
        **entities,
    ):
        if all(
            ii is None
            for ii in [
                subject,
                session,
                task,
                acquisition,
                run,
                processing,
                recording,
                space,
                description,
                root,
                suffix,
                extension,
                *entities.values(),
            ]
        ):
            raise ValueError("At least one parameter must be given.")

        vars(self).update(_UNSET_ENTITIES)
        self.update(
            subject=subject,
            session=session,
            task=task,
            acquisition=acquisition,
            run=run,
            processing=processing,
            recording=recording,
            space=space,
            split=split,
            description=description,
            tracking_system=tracking_system,
            root=root,
            datatype=datatype,
            suffix=suffix,
            extension=extension,
            check=check,
            **{key: val for key, val in entities.items() if val is not None},
        )

    @property
    def entities(self):
        """Return dictionary of the BIDS entities."""
        return dict(zip(LONG_TO_SHORT_ENTITY, _get_entity_values(self)))

    def __getstate__(self):
        """Get the object state."""
        state = self.entities
        for key in ("root", "suffix", "extension", "datatype", "check"):
            state[key] = getattr(self, key)
        return state

    def __setstate__(self, state):
        """Set the object state."""
        vars(self).update(_UNSET_ENTITIES)
        self.update(**state)

    def __hash__(self):
        """Compute the object hash.

        Returns
        -------
        hash : int
            The hash of the object.
        """
        state = self.__getstate__()
        state["__class__"] = "BIDSPath"
        return hash(frozenset(state.items()))

    @property
    def basename(self):
        """Path basename."""
        basename = []
        for key, val in self.entities.items():
            if val is not None and key != "datatype":
                # convert certain keys to shorthand
                basename.append(f"{LONG_TO_SHORT_ENTITY[key]}-{val}")

        if self.suffix is not None:
            if self.extension is not None:
                basename.append(f"{self.suffix}{self.extension}")
            else:
                basename.append(self.suffix)

        basename = "_".join(basename)
        return basename

    @property
    def directory(self):
        """Get the BIDS parent directory.

        If ``subject``, ``session`` and ``datatype`` are set, then they will be
        used to construct the directory location. For example, if
        ``subject='01'``, ``session='02'`` and ``datatype='ieeg'``, then the
        directory would be::

            <root>/sub-01/ses-02/ieeg

        Returns
        -------
        data_path : pathlib.Path
            The path of the BIDS directory.
        """
        # Create the data path based on the available entities:
        # root, subject, session, and datatype
        data_path = "" if self.root is None else self.root
        if self.subject is not None:
            data_path = op.join(data_path, f"sub-{self.subject}")
        if self.session is not None:
            data_path = op.join(data_path, f"ses-{self.session}")
        # datatype will allow 'meg', 'eeg', 'ieeg', 'anat'
        if self.datatype is not None:
            data_path = op.join(data_path, self.datatype)
        return Path(data_path)

    @property
    def subject(self) -> str | None:
        """The subject ID."""
        return self._subject

    @subject.setter
    def subject(self, value):
        self.update(subject=value)

    @property
    def session(self) -> str | None:
        """The acquisition session."""
        return self._session

    @session.setter
    def session(self, value):
        self.update(session=value)

    @property
    def task(self) -> str | None:
        """The experimental task."""
        return self._task

    @task.setter
    def task(self, value):
        self.update(task=value)

    @property
    def run(self) -> str | None:
        """The run number."""
        return self._run

    @run.setter
    def run(self, value):
        self.update(run=value)

    @property
    def acquisition(self) -> str | None:
        """The acquisition parameters."""
        return self._acquisition

    @acquisition.setter
    def acquisition(self, value):
        self.update(acquisition=value)

    @property
    def processing(self) -> str | None:
        """The processing label."""
        return self._processing

    @processing.setter
    def processing(self, value):
        self.update(processing=value)

    @property
    def recording(self) -> str | None:
        """The recording name."""
        return self._recording

    @recording.setter
    def recording(self, value):
        self.update(recording=value)

    @property
    def space(self) -> str | None:
        """The coordinate space for an anatomical or sensor position file."""
        return self._space

    @space.setter
    def space(self, value):
        self.update(space=value)

    @property
    def description(self) -> str | None:
        """The description entity."""
        return self._description

    @description.setter
    def description(self, value):
        self.update(description=value)

    @property
    def tracking_system(self) -> str | None:
        """The tracking system entity."""
        return self._tracking_system

    @tracking_system.setter
    def tracking_system(self, value):
        self.update(tracking_system=value)

    @property
    def suffix(self) -> str | None:
        """The filename suffix."""
        return self._suffix

    @suffix.setter
    def suffix(self, value):
        self.update(suffix=value)

    @property
    def root(self) -> Path | None:
        """The root directory of the BIDS dataset."""
        return self._root

    @root.setter
    def root(self, value):
        self.update(root=value)

    @property
    def datatype(self) -> str | None:
        """The BIDS data type, e.g. ``'anat'``, ``'meg'``, ``'eeg'``."""
        return self._datatype

    @datatype.setter
    def datatype(self, value):
        self.update(datatype=value)

    @property
    def split(self) -> str | None:
        """The split of the continuous recording file for ``.fif`` data."""
        return self._split

    @split.setter
    def split(self, value):
        self.update(split=value)

    @property
    def extension(self) -> str | None:
        """The extension of the filename, including a leading period."""
        return self._extension

    @extension.setter
    def extension(self, value):
        self.update(extension=value)

    def __str__(self):
        """Return the string representation of the path."""
        return str(self.fpath.as_posix())

    def __repr__(self):
        """Representation in the style of :class:`python:pathlib.Path`."""
        root = self.root.as_posix() if self.root is not None else None

        return (
            f"{self.__class__.__name__}(\n"
            f"root: {root}\n"
            f"datatype: {self.datatype}\n"
            f"basename: {self.basename})"
        )

    def __fspath__(self):
        """Return the string representation for any fs functions."""
        return str(self.fpath)

    # TODO: This allows some of the attributes to differ between objects (like one can
    # have .extension None and the other .fif for example) but maybe okay
    def __eq__(self, other):
        """Compare str representations."""
        return str(self) == str(other)

    def __copy__(self):
        """Return a shallow copy of the instance."""
        # All state is immutable (enforced by a test), so this is equivalent to a
        # deepcopy while skipping the re-validation that __setstate__ (update) does
        cls = self.__class__
        new = cls.__new__(cls)
        new.__dict__.update(self.__dict__)
        return new

    def copy(self):
        """Copy the instance.

        Returns
        -------
        bidspath : BIDSPath
            The copied bidspath.
        """
        return copy.copy(self)

    def mkdir(self, exist_ok=True):
        """Create the directory structure of the BIDS path.

        Parameters
        ----------
        exist_ok : bool
            If ``False``, raise an exception if the directory already exists.
            Otherwise, do nothing (default).

        Returns
        -------
        self : BIDSPath
            The BIDSPath object.
        """
        self.directory.mkdir(parents=True, exist_ok=exist_ok)
        return self

    @verbose
    def rm(self, *, safe_remove=True, verbose=None):
        """Safely delete a set of files from a BIDS dataset.

        Deleting a scan that conforms to the bids-validator will
        remove the respective row in ``*_scans.tsv``,  the
        corresponding sidecar files, and the data file itself.

        Deleting all files of a subject will update the
        ``*_participants.tsv`` file.

        Parameters
        ----------
        safe_remove : bool
            If ``False``, directly delete and update the files.
            Otherwise, displays the list of operations planned
            and asks for user confirmation before
            executing them (default).
        %(verbose)s

        Returns
        -------
        self : BIDSPath
            The BIDSPath object.

        Examples
        --------
        Remove one specific run:

        >>> bids_path = BIDSPath(subject='01', session='01', run="01",  # doctest: +SKIP
        ...                      root='/bids_dataset').rm()  # doctest: +SKIP
        Please, confirm you want to execute the following operations:
        Delete:
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-01_channels.tsv
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-01_events.json
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-01_events.tsv
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-01_meg.fif
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-01_meg.json
        Update:
        /bids_dataset/sub-01/ses-01/sub-01_ses-01_scans.tsv
        I confirm [y/N]>? y

        Remove all the files of a specific subject:

        >>> bids_path = BIDSPath(subject='01', root='/bids_dataset',  # doctest: +SKIP
        ...                      check=False).rm()  # doctest: +SKIP
        Please, confirm you want to execute the following operations:
        Delete:
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_acq-calibration_meg.dat
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_acq-crosstalk_meg.fif
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_coordsystem.json
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-02_channels.tsv
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-02_events.json
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-02_events.tsv
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-02_meg.fif
        /bids_dataset/sub-01/ses-01/meg/sub-01_ses-01_run-02_meg.json
        /bids_dataset/sub-01/ses-01/sub-01_ses-01_scans.tsv
        /bids_dataset/sub-01
        Update:
        /bids_dataset/participants.tsv
        I confirm [y/N]>? y
        """
        # only proceed if root is defined
        if self.root is None:
            raise RuntimeError("The root must not be None to remove files.")

        # Planning:
        paths_matched = self.match(
            ignore_json=False, ignore_nosub=False, check=self.check
        )
        subjects = set()
        paths_to_delete = list()
        paths_to_update = {}
        subjects_paths_to_delete = []
        participants_tsv_fpath = None
        for bids_path in paths_matched:
            paths_to_delete.append(bids_path)
            # if a datatype is present, then check
            # if a scan is deleted or not
            if bids_path.datatype is not None:
                # read in the corresponding scans file
                scans_fpath = (
                    bids_path.copy()
                    .update(datatype=None)
                    .find_matching_sidecar(
                        suffix="scans",
                        extension=".tsv",
                        on_error="raise",
                    )
                )
                paths_to_update.setdefault(scans_fpath, []).append(bids_path)
            subjects.add(bids_path.subject)

        files_to_delete = set(p.fpath for p in paths_to_delete)
        for subject in subjects:
            # check existence of files in the subject dir
            subj_path = BIDSPath(root=self.root, subject=subject)
            subj_files = [
                fpath for fpath in subj_path.directory.rglob("*") if fpath.is_file()
            ]
            if set(subj_files) <= files_to_delete:
                subjects_paths_to_delete.append(subj_path)
                participants_tsv_fpath = self.root / "participants.tsv"

        # Informing:
        pretty_delete_paths = "\n".join(
            [
                str(p)
                for p in paths_to_delete
                + [p.directory for p in subjects_paths_to_delete]
            ]
        )
        pretty_update_paths = "\n".join(
            [
                str(p)
                for p in list(paths_to_update.keys())
                + (
                    [participants_tsv_fpath]
                    if participants_tsv_fpath is not None
                    else []
                )
            ]
        )
        summary = ""
        if pretty_delete_paths:
            summary += f"Delete:\n{pretty_delete_paths}\n"
        if pretty_update_paths:
            summary += f"Update:\n{pretty_update_paths}\n"

        if safe_remove:
            choice = input(
                "Please, confirm you want to execute the following operations:\n"
                f"{summary}\nI confirm [y/N]"
            )
            if choice.lower() != "y":
                return
        else:
            logger.info(f"Executing the following operations:\n{summary}")

        # Execution:
        for bids_path in paths_to_delete:
            bids_path.fpath.unlink()

        for scans_fpath, bids_paths in paths_to_update.items():
            if not scans_fpath.exists():
                continue
            # get the relative datatype of these bids files
            bids_fnames = [op.join(p.datatype, p.fpath.name) for p in bids_paths]

            scans_tsv = _from_tsv(scans_fpath)
            scans_tsv = _drop(scans_tsv, bids_fnames, "filename")
            _to_tsv(scans_tsv, scans_fpath)

        subjects_to_delete = []
        for subj_path in subjects_paths_to_delete:
            if subj_path.directory.exists():
                sh.rmtree(subj_path.directory)
            subjects_to_delete.append(subj_path.subject)
        if subjects_to_delete and participants_tsv_fpath.exists():
            participants_tsv = _from_tsv(participants_tsv_fpath)
            participants_tsv = _drop(
                participants_tsv, subjects_to_delete, "participant_id"
            )
            _to_tsv(participants_tsv, participants_tsv_fpath)

        return self

    @property
    def fpath(self):
        """Full filepath for this BIDS file.

        Getting the file path consists of the entities passed in
        and will get the relative (or full if ``root`` is passed)
        path.

        Returns
        -------
        bids_fpath : pathlib.Path
            Either the relative, or full path to the dataset.
        """
        # get the inner-most BIDS directory for this file path
        data_path = self.directory

        # account for MEG data that are directory-based
        # else, all other file paths attempt to match
        if self.suffix == "meg" and self.extension == ".ds":
            bids_fpath = op.join(data_path, self.basename)
        elif self.suffix == "meg" and self.extension == ".pdf":
            bids_fpath = op.join(data_path, self.basename)
            legacy_dir = op.join(data_path, op.splitext(self.basename)[0])
            if not op.exists(bids_fpath) and op.isdir(legacy_dir):
                bids_fpath = legacy_dir
        else:
            # if suffix and/or extension is missing, and root is
            # not None, then BIDSPath will infer the dataset
            # else, return the relative path with the basename
            if (
                self.suffix is None or self.extension is None
            ) and self.root is not None:
                # get matching BIDSPaths inside the bids root
                matching_paths = _get_matching_bidspaths_from_filesystem(self)

                # FIXME This will break
                # FIXME e.g. with FIFF data split across multiple files.
                # if extension is not specified and no unique file path
                # return filepath of the actual dataset for MEG/EEG/iEEG data
                if self.suffix is None or self.suffix in ALLOWED_DATATYPES:
                    # now only use valid datatype extension
                    if self.extension is None:
                        valid_exts = ALLOWED_DATATYPE_EXTENSIONS.get(
                            self.datatype, sum(ALLOWED_DATATYPE_EXTENSIONS.values(), [])
                        )
                    else:
                        valid_exts = [self.extension]
                    matching_paths = [
                        p for p in matching_paths if _parse_ext(p)[1] in valid_exts
                    ]

                if self.split is None and (
                    not matching_paths or "_split-" in matching_paths[0]
                ):
                    # try finding FIF split files (only first one)
                    this_self = self.copy().update(split="01")
                    matching_paths = _get_matching_bidspaths_from_filesystem(this_self)

                # found no matching paths
                if not matching_paths:
                    bids_fpath = op.join(data_path, self.basename)
                # if paths still cannot be resolved, then there is an error
                elif len(matching_paths) > 1:
                    matching_paths_str = "\n".join(sorted(matching_paths))
                    msg = (
                        "Found more than one matching data file for the "
                        "requested recording. While searching:\n"
                        f"{indent(repr(self), '    ')}\n"
                        f"Found {len(matching_paths)} paths:\n"
                        f"{indent(matching_paths_str, '    ')}\n"
                        "Cannot proceed due to the "
                        "ambiguity. This is likely a problem with your "
                        "BIDS dataset. Please run the BIDS validator on "
                        "your data."
                    )
                    raise RuntimeError(msg)
                else:
                    bids_fpath = matching_paths[0]

            else:
                bids_fpath = op.join(data_path, self.basename)

        bids_fpath = Path(bids_fpath)
        return bids_fpath

    def update(self, *, check=None, **kwargs):
        """Update in-place BIDS entity key/value pairs in object.

        ``run`` and ``split`` are auto-converted to have two
        digits. For example, if ``run=1``, then it will become ``run='01'``.

        Also performs error checks on various entities to
        adhere to the BIDS specification. Specifically:

        - ``datatype`` should be one of: ``anat``, ``eeg``, ``ieeg``, ``meg``
        - ``extension`` should be one of the accepted file
           extensions in the file path: ``.con``, ``.sqd``, ``.fif``,
           ``.pdf``, ``.ds``, ``.vhdr``, ``.edf``, ``.bdf``, ``.set``,
           ``.edf``, ``.set``, ``.mefd``, ``.nwb``
        - ``suffix`` should be one of the acceptable file suffixes in: ``meg``,
           ``markers``, ``eeg``, ``ieeg``, ``T1w``,
           ``participants``, ``scans``, ``electrodes``, ``channels``,
           ``coordsystem``, ``events``, ``headshape``, ``digitizer``,
           ``beh``, ``physio``, ``stim``
        - Depending on the modality of the data (EEG, MEG, iEEG),
           ``space`` should be a valid string according to Appendix VIII
           in the BIDS specification.

        Parameters
        ----------
        check : None | bool
            If a boolean, controls whether to enforce BIDS conformity. This
            will set the ``.check`` attribute accordingly. If ``None``, rely on
            the existing ``.check`` attribute instead, which is set upon
            :class:`mne_bids.BIDSPath` instantiation. Defaults to ``None``.
        **kwargs : dict
            It can contain updates for valid BIDSPath entities:
            'subject', 'session', 'task', 'acquisition', 'processing', 'run',
            'recording', 'space', 'suffix', 'split', 'extension',
            or updates for 'root' or 'datatype'.

        Returns
        -------
        bidspath : BIDSPath
            The updated instance of BIDSPath.

        Examples
        --------
        If one creates a bids basename using
        :func:`mne_bids.BIDSPath`:

        >>> bids_path = BIDSPath(subject='test', session='two',
        ...                      task='mytask', suffix='channels',
        ...                      extension='.tsv')
        >>> print(bids_path.basename)
        sub-test_ses-two_task-mytask_channels.tsv
        >>> # Then, one can update this ``BIDSPath`` object in place
        >>> bids_path.update(acquisition='test', suffix='ieeg',
        ...                  datatype='ieeg',
        ...                  extension='.vhdr', task=None)
        BIDSPath(
        root: None
        datatype: ieeg
        basename: sub-test_ses-two_acq-test_ieeg.vhdr)
        >>> print(bids_path.basename)
        sub-test_ses-two_acq-test_ieeg.vhdr
        """
        # Update .check attribute
        if check is not None:
            self.check = check

        # ``_validate_type`` is slow, so call it only to raise its error message
        for key, val in kwargs.items():
            if key == "root":
                if val is not None and not isinstance(val, str | os.PathLike):
                    _validate_type(val, types=("path-like", None), item_name=key)
                continue

            if key == "datatype":
                if (
                    val is not None
                    and val not in ALLOWED_DATATYPES
                    and val not in _BIDS_DATATYPES
                    and self.check
                ):
                    raise ValueError(
                        f"datatype ({val}) is not valid. "
                        f"Should be one of {_BIDS_DATATYPES}"
                    )
                else:
                    continue

            if key not in ENTITY_VALUE_TYPE:
                raise ValueError(
                    f"Key must be one of {ALLOWED_PATH_ENTITIES}, got {key}"
                )

            if val is not None and not isinstance(val, str):
                if ENTITY_VALUE_TYPE[key] == "label":
                    _validate_type(val, types=(None, str), item_name=key)
                else:
                    assert ENTITY_VALUE_TYPE[key] == "index"
                    _validate_type(val, types=(int, str, None), item_name=key)
            if ENTITY_VALUE_TYPE[key] == "index":
                if isinstance(val, str) and not val.isdigit() and self.check:
                    raise ValueError(f"{key} is not an index (Got {val})")
                elif isinstance(val, int):
                    kwargs[key] = f"{val}"

        # ensure extension starts with a '.'
        extension = kwargs.get("extension")
        if extension is not None and not extension.startswith("."):
            kwargs["extension"] = f".{extension}"
        del extension

        # error check entities
        old_kwargs = dict()
        for key, val in kwargs.items():
            # check if there are any characters not allowed
            if val is not None and key != "root":
                if key == "suffix" and not self.check:
                    # suffix may skip a check if check=False to allow
                    # things like "dataset_description.json"
                    pass
                else:
                    _check_key_val(key, val)

            # set entity value, ensuring `root` is a Path
            if val is not None and key == "root":
                val = Path(val).expanduser()
            old_kwargs[key] = getattr(self, f"_{key}", None)
            setattr(self, f"_{key}", val)

        # Perform a check of the entities and revert changes if check fails
        try:
            self._check()
        except Exception as e:
            old_check = self.check
            self.check = False
            self.update(**old_kwargs)
            self.check = old_check
            raise e
        return self

    def match(self, *, ignore_json=True, ignore_nosub=False, check=False):
        """Get a list of all matching paths in the root directory.

        Performs a recursive search, starting in ``.root`` (if set), based on
        ``BIDSPath.entities`` object. Ignores ``.json`` files.

        Parameters
        ----------
        ignore_json : bool
            If ``True``, ignores json files. Defaults to ``True``.
        ignore_nosub : bool
            If ``True``, ignores all files that are not of the form ``root/sub-*``.
            Defaults to ``False``.
        check : bool
            If ``True``, only returns paths that conform to BIDS. If ``False``
            (default), the ``.check`` attribute of the returned
            :class:`mne_bids.BIDSPath` object will be set to ``True`` for paths that
            do conform to BIDS, and to ``False`` for those that don't.

        Returns
        -------
        bids_paths : list of mne_bids.BIDSPath
            The matching paths.
        """
        if self.root is None:
            raise RuntimeError(
                "Cannot match basenames if `root` "
                "attribute is not set. Please set the"
                "BIDS root directory path to `root` via "
                "BIDSPath.update()."
            )
        entities = {key: [val] for key, val in self.entities.items() if val is not None}
        kwargs = {
            f"{key}s": val
            for key, val in entities.items()
            if key in _FIND_KEYWORD_ENTITIES
        }
        kwargs.update(
            entities={
                key: val
                for key, val in entities.items()
                if key not in _FIND_KEYWORD_ENTITIES
            },
            root=self.root,
            check=check,
            ignore_json=ignore_json,
            ignore_nosub=ignore_nosub,
            datatypes=[self.datatype] if self.datatype is not None else None,
            suffixes=[self.suffix] if self.suffix is not None else None,
            extensions=[self.extension] if self.extension is not None else None,
        )
        return find_matching_paths(**kwargs)

    def _check(self):
        """Deep check or not of the instance."""
        self.basename  # run basename to check validity of arguments

        # perform error check on scans
        if (
            self.suffix == "scans" and self.extension == ".tsv"
        ) and _check_non_sub_ses_entity(self):
            raise ValueError(
                "scans.tsv file name can only contain "
                "subject and session entities. BIDSPath "
                f"currently contains {self.entities}."
            )

        # perform deeper check if user has it turned on
        if self.check:
            _check_empty_room_basename(self)

            # these acq labels are reserved for MEG fine-calibration/crosstalk files
            if (
                self.acquisition in ("calibration", "crosstalk")
                and self.datatype in (None, "meg")
                and self.task is not None
            ):
                raise ValueError(
                    f'task must be None if the acquisition is "calibration" or '
                    f'"crosstalk", but received: {self.task}'
                )

            # ensure extension starts with a '.'
            extension = self.extension
            if extension is not None:
                # check validity of the extension
                if extension not in ALLOWED_FILENAME_EXTENSIONS:
                    raise ValueError(
                        f"Extension {extension} is not "
                        f"allowed. Use one of these extensions "
                        f"{ALLOWED_FILENAME_EXTENSIONS}."
                    )

            # labels from space entity must come from list (appendix VIII)
            space = self.space
            if space is not None:
                datatype = getattr(self, "datatype", None)
                if datatype is None:
                    raise ValueError(
                        "You must define datatype if you want to "
                        "use space in your BIDSPath."
                    )

                allowed_spaces_for_dtype = ALLOWED_SPACES.get(datatype, None)
                if allowed_spaces_for_dtype is None:
                    raise ValueError(
                        f"space entity is not valid for datatype {self.datatype}"
                    )
                elif space not in allowed_spaces_for_dtype:
                    raise ValueError(
                        f"space ({space}) is not valid for "
                        f"datatype ({self.datatype}).\n"
                        f"Should be one of "
                        f"{allowed_spaces_for_dtype}"
                    )
                else:
                    pass

            # error check suffix
            suffix = self.suffix
            if suffix is not None and suffix not in ALLOWED_FILENAME_SUFFIX:
                raise ValueError(
                    f"Suffix {suffix} is not allowed. "
                    f"Use one of these suffixes "
                    f"{ALLOWED_FILENAME_SUFFIX}."
                )

    @verbose
    def find_empty_room(self, use_sidecar_only=False, *, verbose=None):
        """Find the corresponding empty-room file of an MEG recording.

        This will only work if the ``.root`` attribute of the
        :class:`mne_bids.BIDSPath` instance has been set.

        Parameters
        ----------
        use_sidecar_only : bool
            Whether to only check the ``AssociatedEmptyRoom`` entry in the
            sidecar JSON file or not. If ``False``, first look for the entry,
            and if unsuccessful, try to find the best-matching empty-room
            recording in the dataset based on the measurement date.
        %(verbose)s

        Returns
        -------
        BIDSPath | None
            The path corresponding to the best-matching empty-room measurement.
            Returns ``None`` if none was found.
        """
        if self.datatype not in ("meg", None):
            raise ValueError("Empty-room data is only supported for MEG datasets")

        if self.root is None:
            raise ValueError(
                'The root of the "bids_path" must be set. '
                'Please use `bids_path.update(root="<root>")` '
                "to set the root of the BIDS folder to read."
            )

        # needed to deal with inheritance principle
        sidecar_fname = (
            self.copy()
            .update(datatype=None, suffix="meg")
            .find_matching_sidecar(extension=".json")
        )
        with _open_lock(sidecar_fname, encoding="utf-8") as f:
            sidecar_json = json.load(f)

        if "AssociatedEmptyRoom" in sidecar_json:
            logger.info(
                'Using "AssociatedEmptyRoom" entry from MEG sidecar '
                "file to retrieve empty-room path."
            )
            emptytoom_path = sidecar_json["AssociatedEmptyRoom"]
            er_bids_path = get_bids_path_from_fname(emptytoom_path)
            er_bids_path.root = self.root
            er_bids_path.datatype = "meg"
        elif use_sidecar_only:
            logger.info(
                "The MEG sidecar file does not contain an "
                '"AssociatedEmptyRoom" entry. Aborting search for an '
                "empty-room recording, as you passed use_sidecar_only=True"
            )
            return None
        else:
            logger.info(
                "The MEG sidecar file does not contain an "
                '"AssociatedEmptyRoom" entry. Will try to find a matching '
                "empty-room recording based on the measurement date …"
            )
            er_bids_path = _find_matched_empty_room(self)

        if er_bids_path is not None and not er_bids_path.fpath.exists():
            raise FileNotFoundError(
                f"Empty-room BIDS path resolved but not found:\n"
                f"{er_bids_path}\n"
                "Check your BIDS dataset for completeness."
            )

        return er_bids_path

    def get_empty_room_candidates(self):
        """Get the list of empty-room candidates for the given file.

        Returns
        -------
        candidates : list of BIDSPath
            The candidate files that will be checked if the sidecar does not
            contain an "AssociatedEmptyRoom" entry.

        Notes
        -----
        .. versionadded:: 0.12.0
        """
        return _find_empty_room_candidates(self)

    def find_matching_sidecar(
        self,
        suffix=None,
        extension=None,
        *,
        inherit=False,
        candidates=None,
        on_error="raise",
    ):
        """Get the matching sidecar path(s).

        Parameters
        ----------
        suffix : str | None
            The filename suffix. This is the entity after the last ``_``
            before the extension. E.g., ``'ieeg'``.
        extension : str | None
            The extension of the filename. E.g., ``'.json'``.
        inherit : bool
            If ``False`` (default), return the single closest matching sidecar.
            If ``True``, return all sidecars that apply under the BIDS
            inheritance principle, ordered from the dataset root down to the
            recording directory.
        candidates : iterable of path-like | None
            Pre-collected paths or URLs to choose from instead of listing
            directories on disk. Items are returned in their input type.
        on_error : 'raise' | 'warn' | 'ignore'
            If no matching sidecar file was found and this is set to
            ``'raise'``, raise a ``RuntimeError``. If ``'warn'``, emit a
            warning, and if ``'ignore'``, neither raise an exception nor a
            warning, and return ``None`` (or ``[]`` when ``inherit=True``).

        Returns
        -------
        sidecar_path : pathlib.Path | list of path-like | None
            The path to the sidecar file when ``inherit=False``, or the list
            of applicable sidecar paths from the root down when
            ``inherit=True``.
        """
        return _find_matching_sidecar(
            self,
            suffix=suffix,
            extension=extension,
            on_error=on_error,
            inherit=inherit,
            candidates=candidates,
        )

    def read_sidecar(self, suffix=None, *, inherit=False, on_error="raise"):
        """Read the matching JSON sidecar file(s).

        Parameters
        ----------
        suffix : str | None
            The filename suffix. This is the entity after the last ``_``
            before the extension. E.g., ``'ieeg'``. If ``None``, the suffix,
            or else the datatype, of this path is used.
        inherit : bool
            If ``False`` (default), read the single closest matching sidecar.
            If ``True``, read all sidecars that apply under the BIDS
            inheritance principle and merge them from the dataset root down,
            so that lower files override higher ones.
        on_error : 'raise' | 'warn' | 'ignore'
            If no matching sidecar file was found and this is set to
            ``'raise'``, raise a ``RuntimeError``. If ``'warn'``, emit a
            warning, and if ``'ignore'``, neither raise an exception nor a
            warning, and return an empty dictionary in both cases.

        Returns
        -------
        sidecar : dict
            The content of the sidecar file(s).

        Notes
        -----
        .. versionadded:: 0.21
        """
        from mne_bids.read import _read_sidecar_json

        suffix = suffix or self.suffix or self.datatype
        return _read_sidecar_json(self, suffix, on_error, inherit=inherit)

    def read_metadata(self):
        """Read the JSON sidecars and the data summary file rows of this path.

        Returns
        -------
        metadata : dict
            Dictionary containing BIDS metadata with the following keys:

            * ``"sidecar"``: dict
                Sidecar metadata, as returned by
                :meth:`read_sidecar(inherit=True) <mne_bids.BIDSPath.read_sidecar>`.
            * ``"participant"``: dict | None
                This participant's row from `participants.tsv`_, or ``None``
                when absent.
            * ``"session"``: dict | None
                This session's row from `sessions.tsv`_, or ``None`` when
                absent.
            * ``"scans"``: list of dict
                Row(s) from `scans.tsv`_ for the resolved recording: a single
                row normally, multiple rows only for split recordings (when
                ``split`` is ``None``), or ``[]`` when ``scans.tsv`` is absent
                or empty, or the recording is unlisted (which emits a warning).
            * ``"data_dictionary"``: dict
                Column descriptions from the inherited ``participants.json``,
                ``sessions.json``, and ``scans.json`` sidecars, keyed by
                ``"participant"``, ``"session"``, and ``"scans"``.

            Any ``n/a`` or unparseable/non-finite typed values in TSV files
            become ``None``; ``acq_time`` values become UTC datetimes (naive
            timestamps are interpreted in the local timezone) and, in
            participant and session rows, ``age``, ``height``, ``weight``
            become finite floats.

        Notes
        -----
        .. versionadded:: 0.21

        A single call resolves to exactly one recording on disk: ``root`` and
        ``subject`` must be set (and ``session`` when ``ses-*`` directories
        exist), and the path must match a unique recording (raising
        ``FileNotFoundError`` if none match, ``RuntimeError`` if multiple
        recordings match, or ``ValueError`` for sidecar paths or malformed
        TSVs). To read metadata across multiple recordings, iterate over
        :func:`~mne_bids.find_matching_paths` with recording ``datatypes``,
        ``suffixes``, or ``extensions``.

        The `participants.tsv`_, `sessions.tsv`_, and `scans.tsv`_ files are
        optional in BIDS, so missing files or rows return ``None`` / ``[]``
        instead of raising; a recording that exists on disk but is not listed
        in ``scans.tsv`` emits a warning.
        """
        if self.root is None or self.subject is None:
            raise ValueError(
                "Both 'root' and 'subject' must be set on BIDSPath to read metadata."
            )
        _validate_recording_query(self)

        bp = self.copy()
        if bp.datatype is None and bp.suffix in _BIDS_DATATYPES:
            bp.update(datatype=bp.suffix)

        root = bp.root
        with _share_dir_listings():
            rec_fpath = _resolve_single_recording(bp)
            rec_bp = get_bids_path_from_fname(rec_fpath, check=False)
            rec_bp.root = root
            if rec_bp.datatype is None:
                rec_bp.update(
                    datatype=bp.datatype
                    if bp.datatype is not None
                    else (
                        rec_fpath.parent.name
                        if rec_fpath.parent.name in _BIDS_DATATYPES
                        else None
                    )
                )

            scans_file = rec_bp.find_matching_sidecar(
                suffix="scans", extension=".tsv", on_error="ignore"
            )
            scan_rows = []
            if scans_file is not None:
                rows = _read_tsv_rows(scans_file, "filename", cache=False)
                all_splits = self.split is None and rec_bp.split is not None
                scan_rows = _match_scans_rows(
                    rows, rec_fpath, rec_bp, scans_file.parent, all_splits=all_splits
                )
                if rows and not scan_rows:
                    warn(f"{rec_fpath.name} is not listed in {scans_file.name}.")

            sub, ses = rec_bp.subject, rec_bp.session
            participant_row = None
            participants_file = root / "participants.tsv"
            if _sidecar_is_file(participants_file, root):
                prows = _read_tsv_rows(participants_file, "participant_id")
                prow = prows.get(f"sub-{sub}") or prows.get(sub)
                if prow is not None:
                    participant_row = _typed_row(prow)

            session_row = None
            if ses is not None:
                sessions_file = root / f"sub-{sub}" / f"sub-{sub}_sessions.tsv"
                if _sidecar_is_file(sessions_file, root):
                    srows = _read_tsv_rows(sessions_file, "session_id")
                    srow = srows.get(f"ses-{ses}") or srows.get(ses)
                    if srow is not None:
                        session_row = _typed_row(srow)

            data_dictionary = {
                key: rec_bp.read_sidecar(suffix, inherit=True, on_error="ignore")
                for key, suffix in (
                    ("participant", "participants"),
                    ("session", "sessions"),
                    ("scans", "scans"),
                )
            }
            return dict(
                sidecar=rec_bp.read_sidecar(inherit=True, on_error="ignore"),
                participant=participant_row,
                session=session_row,
                scans=scan_rows,
                data_dictionary=data_dictionary,
            )

    @property
    def meg_calibration_fpath(self):
        """Find the matching Elekta/Neuromag/MEGIN fine-calibration file.

        This requires that at least ``root`` and ``subject`` are set, and that
        ``datatype`` is either ``'meg'`` or ``None``.

        Returns
        -------
        path : pathlib.Path | None
            The path of the fine-calibration file, or ``None`` if it couldn't
            be found.
        """
        if self.root is None or self.subject is None:
            raise ValueError("root and subject must be set.")
        if self.datatype not in (None, "meg"):
            raise ValueError("Can only find fine-calibration file for MEG datasets.")

        path = BIDSPath(
            subject=self.subject,
            session=self.session,
            acquisition="calibration",
            suffix="meg",
            extension=".dat",
            datatype="meg",
            root=self.root,
        ).fpath
        if not path.exists():
            path = None

        return path

    @property
    def meg_crosstalk_fpath(self):
        """Find the matching Elekta/Neuromag/MEGIN crosstalk file.

        This requires that at least ``root`` and ``subject`` are set, and that
        ``datatype`` is either ``'meg'`` or ``None``.

        Returns
        -------
        path : pathlib.Path | None
            The path of the crosstalk file, or ``None`` if it couldn't be
            found.
        """
        if self.root is None or self.subject is None:
            raise ValueError("root and subject must be set.")
        if self.datatype not in (None, "meg"):
            raise ValueError("Can only find crosstalk file for MEG datasets.")

        path = BIDSPath(
            subject=self.subject,
            session=self.session,
            acquisition="crosstalk",
            suffix="meg",
            extension=".fif",
            datatype="meg",
            root=self.root,
        ).fpath
        if not path.exists():
            path = None

        return path


for _short, _long in ALLOWED_PATH_ENTITIES_SHORT.items():
    if _long not in vars(BIDSPath):
        setattr(
            BIDSPath,
            _long,
            property(
                attrgetter(f"_{_long}"),
                lambda self, value, key=_long: self.update(**{key: value}),
                doc=f"The ``{_short}`` entity.",
            ),
        )
del _short, _long


def _get_matching_bidspaths_from_filesystem(bids_path):
    """Get matching file paths for a BIDSPath.

    Assumes suffix and/or extension is not provided.
    """
    # extract relevant entities to find filepath
    sub, ses = bids_path.subject, bids_path.session
    datatype = bids_path.datatype
    basename, bids_root = bids_path.basename, bids_path.root

    if datatype is None:
        datatype = _infer_datatype(root=bids_root, sub=sub, ses=ses)

    # Same as BIDSPath(...).directory, but without paying for entity validation
    parts = []
    if sub is not None:
        parts.append(f"sub-{sub}")
    if ses is not None:
        parts.append(f"ses-{ses}")
    if datatype is not None:
        parts.append(datatype)
    data_dir = bids_root.joinpath(*parts)  # bids_root is a Path (set by update)

    # For BTi data, return the run directory (with or without '.pdf' suffix)
    bti_dir_with_ext = op.join(data_dir, f"{basename}")
    bti_dir = op.join(data_dir, op.splitext(basename)[0])
    if op.isdir(bti_dir_with_ext):
        logger.info(f"Assuming BTi data in {bti_dir_with_ext}")
        matching_paths = [bti_dir_with_ext]
    elif op.isdir(bti_dir):
        logger.info(f"Assuming BTi data in {bti_dir}")
        matching_paths = [bti_dir]
    # otherwise, search for valid file paths
    else:
        # The basename should end with a separator "_" or a period "."
        # to avoid matching only the beggining of a value.
        if datatype is None:
            # datatype unknown: one level of subdirectories below data_dir
            matching_paths = glob.glob(str(data_dir / "**" / f"{basename}[_.]*"))
        else:
            # equivalent to glob.glob(str(data_dir / f"{basename}[_.]*")) but much
            # cheaper; compared as str (normcase because glob/fnmatch ignore case
            # on Windows) rather than building a Path per directory entry
            normcase = op.normcase
            base = normcase(basename)
            n_char = len(base)
            try:
                with os.scandir(data_dir) as entries:
                    matching_paths = [
                        entry.path
                        for entry in entries
                        if (name := normcase(entry.name)).startswith(base)
                        and len(name) > n_char
                        and name[n_char] in "_."
                    ]
            except OSError:  # nonexistent (or unreadable) directory
                matching_paths = []

        # Find all matching files in all supported formats.
        valid_exts = ALLOWED_FILENAME_EXTENSIONS
        matching_paths = [p for p in matching_paths if _parse_ext(p)[1] in valid_exts]
    return matching_paths


def _check_non_sub_ses_entity(bids_path):
    """Check existence of non subject/session entities in BIDSPath."""
    if (
        bids_path.task
        or bids_path.acquisition
        or bids_path.run
        or bids_path.space
        or bids_path.recording
        or bids_path.split
        or bids_path.processing
    ):
        return True
    return False


def _print_lines_with_entry(file, entry, folder, is_tsv, line_numbers, outfile):
    """Print the lines that contain the entry.

    Parameters
    ----------
    file : str
        The text file to look though.
    entry : str
        The string to look in the text file for.
    folder : str
        The base folder for relative file path printing.
    is_tsv : bool
        If ``True``, things that format a tsv nice will be used.
    line_numbers : bool
        Whether to include line numbers in the printout.
    outfile : io.StringIO | None
        The argument to pass to :func:`python:print` for ``file``. If ``None``,
        prints to the console, else a string is printed to.
    """
    entry_lines = list()
    encoding = _detect_file_encoding(file)
    with _open_lock(file, encoding=encoding) as fid:
        if is_tsv:  # format tsv files nicely
            header = _truncate_tsv_line(fid.readline())
            if line_numbers:
                header = f"1    {header}"
            header = header.rstrip()
        for i, line in enumerate(fid):
            if entry in line:
                if is_tsv:
                    line = _truncate_tsv_line(line)
                if line_numbers:
                    line = str(i + 2) + (5 - len(str(i + 2))) * " " + line
                entry_lines.append(line.rstrip())
    if entry_lines:
        print(op.relpath(file, folder), file=outfile)
        if is_tsv:
            print(f"    {header}", file=outfile)
        if len(entry_lines) > 10:
            entry_lines = entry_lines[:10]
            entry_lines.append("...")
        for line in entry_lines:
            print(f"    {line}", file=outfile)


def _truncate_tsv_line(line, lim=10):
    """Truncate a line to the specified number of characters."""
    return "".join(
        [
            (
                str(val) + (lim - len(val)) * " "
                if len(val) < lim
                else f"{val[: lim - 1]} "
            )
            for val in line.split("\t")
        ]
    )


def search_folder_for_text(
    entry, folder, extensions=(".json", ".tsv"), line_numbers=True, return_str=False
):
    """Find any particular string entry in the text files of a folder.

    .. note:: This is a search function like `grep
              <https://man7.org/linux/man-pages/man1/fgrep.1.html>`_
              that is formatted nicely for BIDS datasets.

    Parameters
    ----------
    entry : str
        The string to search for.
    folder : path-like
        The folder in which to search.
    extensions : list | tuple | str
        The extensions to search through. Default is ``json`` and
        ``tsv`` which are the BIDS sidecar file types.
    line_numbers : bool
        Whether to include line numbers.
    return_str : bool
        If ``True``, return the fields with "n/a" as a str instead of
        printing them.

    Returns
    -------
    str | None
        If ``return_str`` is ``True``, the fields are returned as a
        string. Else, ``None`` is returned and the fields are printed.
    """
    _validate_type(entry, str, "entry")
    if not op.isdir(folder):
        raise ValueError("{folder} is not a directory")
    folder = Path(folder)  # ensure pathlib.Path

    extensions = (extensions,) if isinstance(extensions, str) else extensions
    _validate_type(extensions, (tuple, list))
    _validate_type(line_numbers, bool, "line_numbers")
    _validate_type(return_str, bool, "return_str")
    outfile = StringIO() if return_str else None

    for extension in extensions:
        for file in folder.rglob("*" + extension):
            _print_lines_with_entry(
                file, entry, folder, extension == ".tsv", line_numbers, outfile
            )

    if outfile is not None:
        return outfile.getvalue()


def _check_max_depth(max_depth):
    """Check that max depth is a proper input."""
    msg = f"`max_depth` must be a positive integer or None, got {max_depth!r}"
    if not isinstance(max_depth, int | type(None)):
        raise TypeError(msg)
    if max_depth is None:
        max_depth = float("inf")
    if max_depth < 0:
        raise ValueError(msg)
    # Use max_depth same as the -L param in the unix `tree` command
    max_depth += 1
    return max_depth


def print_dir_tree(folder, max_depth=None, return_str=False):
    """Recursively print a directory tree.

    Parameters
    ----------
    folder : path-like
        The folder for which to print the directory tree.
    max_depth : int
        The maximum depth into which to descend recursively for printing
        the directory tree.
    return_str : bool
        If ``True``, return the directory tree as a str instead of
        printing it.

    Returns
    -------
    str | None
        If ``return_str`` is ``True``, the directory tree is returned as a
        string. Else, ``None`` is returned and the directory tree is printed.
    """
    folder = _check_fname(
        fname=folder, overwrite="read", must_exist=True, name="Folder", need_dir=True
    )
    max_depth = _check_max_depth(max_depth)

    _validate_type(return_str, bool, "return_str")
    outfile = StringIO() if return_str else None

    # Base length of a tree branch, to normalize each tree's start to 0
    baselen = len(str(folder).split(os.sep)) - 1

    # Recursively walk through all directories
    for root, dirs, files in os.walk(folder, topdown=True):
        # Since we're using `topdown=True`, sorting `dirs` ensures that
        # `os.walk` will continue walking through directories in alphabetical
        # order. So although we're not actually using `dirs` anywhere below,
        # sorting it here is imperative to ensure the correct (alphabetical)
        # directory sort order in the output.
        dirs.sort()
        files.sort()

        # Check how far we have walked
        branchlen = len(root.split(os.sep)) - baselen

        # Only print if this is up to the depth we asked
        if branchlen <= max_depth:
            if branchlen <= 1:
                print(f"|{op.basename(root) + os.sep}", file=outfile)
            else:
                print(
                    "|{} {}".format(
                        (branchlen - 1) * "---", op.basename(root) + os.sep
                    ),
                    file=outfile,
                )

            # Only print files if we are NOT yet up to max_depth or beyond
            if branchlen < max_depth:
                for file in files:
                    print("|{} {}".format(branchlen * "---", file), file=outfile)

    if outfile is not None:
        return outfile.getvalue()


def _parse_ext(raw_fname):
    """Split a filename into its stem and extension."""
    # Some callsites in our codebase pass _parse_ext(None)
    if not raw_fname:
        return None, None
    raw_fname = Path(raw_fname)

    # fast path for the common single-extension case (e.g. "..._meg.fif"), which
    # avoids the repeated Path manipulations below
    stem, _, ext = raw_fname.name.partition(".")
    if stem and ext and "." not in ext and "c,rf" not in stem:
        return raw_fname.with_name(stem), f".{ext}"

    fname, exts = raw_fname.with_suffix(""), raw_fname.suffixes
    while fname.suffix:
        fname = fname.with_suffix("")

    # BTi data is the only file format that does not have a file extension
    if not exts or "c,rf" in fname.name:
        logger.info(
            f"Found no extension for raw file {raw_fname}.\n assuming 'BTi' format "
            "and appending extension .pdf"
        )
        ext = ".pdf"
    elif len(exts) == 1:
        ext = exts[0]
    else:  # >1 extension e.g. .nii.gz, .tsv.gz
        ext = "".join(raw_fname.suffixes)
    return fname, ext


def _infer_datatype_from_path(fname: Path, assume_exists=False):
    # get the parent
    if assume_exists or fname.exists():
        datatype = fname.parent.name
        if datatype.startswith(("sub", "ses")):
            datatype = None
    elif fname.stem.split("_")[-1] in ("meg", "eeg", "ieeg"):
        datatype = fname.stem.split("_")[-1]
    else:
        datatype = None

    return datatype


@verbose
def get_bids_path_from_fname(fname, check=True, *, verbose=None):
    """Retrieve a BIDSPath object from a filename.

    Parameters
    ----------
    fname : path-like
        The path to parse a :class:`~mne_bids.BIDSPath` from.
    check : bool
        Whether to check if the generated :class:`~mne_bids.BIDSPath` complies with the
        BIDS specification, i.e., whether all included entities and the suffix are
        valid.
    %(verbose)s

    Returns
    -------
    bids_path : BIDSPath
        The BIDSPath object.
    """
    fpath = Path(fname)
    bids_path = BIDSPath(**_parse_bids_fname(fpath), check=check)
    if verbose:
        logger.info(f"From {fpath}, formed a BIDSPath: {bids_path}.")
    return bids_path


def _parse_bids_fname(fpath, assume_exists=False):
    """Parse a file path into keyword arguments for :class:`BIDSPath`."""
    fname = fpath.name
    entities = get_entities_from_fname(fname)

    # parse suffix and extension
    last_entity = fname.split("-")[-1]
    if "_" in last_entity:
        suffix = last_entity.split("_")[-1]
        suffix, extension = _get_bids_suffix_and_ext(suffix)
    else:
        suffix = None
        extension = fpath.suffix or None  # already starts with a period

    # The root is above the subject, session, and datatype folders (a scans file
    # sits directly in the subject or session folder). ``parents`` stops at the
    # top-level folder, as ``.parent`` does.
    root_level = (
        (entities["subject"] is not None)
        + (entities["session"] is not None)
        + (suffix != "scans")
    )
    parents = fpath.parents
    root = parents[min(root_level, len(parents) - 1)]

    return dict(
        root=root,
        datatype=_infer_datatype_from_path(fpath, assume_exists),
        suffix=suffix,
        extension=extension,
        **entities,
    )


_SEGMENT_FIX_KEYS = (
    "sub",
    "ses",
    "task",
    "tracksys",
    "acq",
    "run",
    "proc",
    "space",
    "recording",
    "split",
    "desc",
)


def _suggest_fix_for_segment(segment, known_keys):
    """Decompose a multi-hyphen segment into valid BIDS key-value pairs.

    Parameters
    ----------
    segment : str
        A filename segment with 2+ hyphens (e.g., ``"task-ECONrun-1"``).
    known_keys : list of str
        Known BIDS entity short keys (e.g., ``["sub", "ses", "task", ...]``).

    Returns
    -------
    list of str or None
        Corrected segments (e.g., ``["task-ECON", "run-1"]``), or ``None``
        if the decomposition is ambiguous or impossible.
    """
    parts = segment.split("-")
    if len(parts) < 3:
        return None

    current_key = parts[0]
    result = []

    for middle in parts[1:-1]:
        found_key = None
        for k in known_keys:
            if len(middle) > len(k) and middle.endswith(k):
                if found_key is not None:
                    return None  # Ambiguous: two keys match
                found_key = k

        if found_key is None:
            return None

        value = middle[: -len(found_key)]
        result.append(f"{current_key}-{value}")
        current_key = found_key

    last_value = parts[-1]
    if not last_value:
        return None
    result.append(f"{current_key}-{last_value}")

    return result


@verbose
def get_entities_from_fname(fname, on_error="raise", *, verbose=None):
    """Retrieve a dictionary of BIDS entities from a filename.

    Entities not present in ``fname`` will be assigned the value of ``None``.

    Parameters
    ----------
    fname : BIDSPath | path-like
        The path to parse.
    on_error : 'raise' | 'warn' | 'autofix' | 'ignore'
        If any unsupported labels in the filename are found and this is set
        to ``'raise'``, raise a ``ValueError``.
        If ``'warn'``, emit a warning and continue without modifying
        the parsed filename. If ``'autofix'``, emit a warning and apply
        unambiguous fixes for missing underscore separators between entities
        (e.g., ``"task-ECONrun-1"`` to ``"task-ECON_run-1"``).
        If ``'ignore'``,
        neither raise an exception nor a warning, and
        return all entities found. For example, currently MNE-BIDS does not
        support derivatives yet, but the ``desc`` entity label is used to
        differentiate different derivatives and will work with this function
        if ``on_error='ignore'``.
    %(verbose)s

    Returns
    -------
    params : dict
        A dictionary with the keys corresponding to the BIDS entity names, and
        the values to the entity values encoded in the filename.

    Examples
    --------
    >>> fname = 'sub-01_ses-exp_run-02_meg.fif'
    >>> entities = get_entities_from_fname(fname)
    >>> entities['subject'], entities['session'], entities['run'], entities['task']
    ('01', 'exp', '02', None)
    """
    if on_error not in ("warn", "raise", "ignore", "autofix"):
        raise ValueError(
            f"Acceptable values for on_error are: warn, raise, "
            f"autofix, ignore, but got: {on_error}"
        )

    fname = str(fname)  # to accept also BIDSPath or Path instances

    # filename keywords to the BIDS entity mapping
    entity_vals = list(ALLOWED_PATH_ENTITIES_SHORT.values())
    fname_vals = list(ALLOWED_PATH_ENTITIES_SHORT.keys())

    # Check for segments with multiple hyphens, which likely indicates
    # missing underscore separators between entities. When possible,
    # attempt to decompose the segment into valid key-value pairs.
    parse_basename = op.basename(fname)
    if on_error != "ignore":
        stem, dot, ext_part = parse_basename.partition(".")
        ext = dot + ext_part  # "" if no extension
        segments = stem.split("_")
        fixed_segments = []
        needs_fix = False
        for segment_idx, segment in enumerate(segments):
            if segment.count("-") < 2:
                fixed_segments.append(segment)
                continue

            fix = _suggest_fix_for_segment(segment, _SEGMENT_FIX_KEYS)
            msg = (
                f'Found segment "{segment}" with multiple hyphens '
                f'in filename "{fname}". This likely indicates a '
                f"missing underscore separator between entities."
            )
            if fix is not None:
                suggested_segments = list(fixed_segments) + fix
                suggested_segments.extend(segments[segment_idx + 1 :])
                suggested_fname = "_".join(suggested_segments) + ext
                msg += f' Suggested fix: "{suggested_fname}".'
            if on_error == "raise":
                raise ValueError(msg)
            warn(msg)
            if fix is not None and on_error == "autofix":
                fixed_segments.extend(fix)
                needs_fix = True
            else:
                fixed_segments.append(segment)

        if needs_fix:
            parse_basename = "_".join(fixed_segments) + ext

    params = {key: None for key in entity_vals}
    idx_key = 0
    for match in re.finditer(param_regex, parse_basename):
        key, value = match.groups()

        if on_error in ("raise", "warn", "autofix"):
            if key not in fname_vals:
                msg = f'Unexpected entity "{key}" found in filename "{fname}"'
                if on_error == "raise":
                    raise KeyError(msg)
                warn(msg)
            elif fname_vals.index(key) < idx_key:
                msg = (
                    f"Entities in filename not ordered correctly."
                    f' "{key}" should have occurred earlier in the '
                    f'filename "{fname}"'
                )
                raise ValueError(msg)
            else:
                idx_key = fname_vals.index(key)

        key_short_hand = ALLOWED_PATH_ENTITIES_SHORT.get(key, key)
        params[key_short_hand] = value
    return params


def _find_matching_sidecar(
    bids_path,
    suffix=None,
    extension=None,
    on_error="raise",
    *,
    inherit=False,
    candidates=None,
):
    """Try to find a sidecar file with a given suffix for a data file.

    Parameters
    ----------
    bids_path : BIDSPath
        Full name of the data file.
    suffix : str | None
        The filename suffix. This is the entity after the last ``_``
        before the extension. E.g., ``'ieeg'``.
    extension : str | None
        The extension of the filename. E.g., ``'.json'``.
    on_error : 'raise' | 'warn' | 'ignore'
        If no matching sidecar file was found and this is set to ``'raise'``,
        raise a ``RuntimeError``. If ``'warn'``, emit a warning, and if
        ``'ignore'``, neither raise an exception nor a warning, and return
        ``None`` in both cases.

    Returns
    -------
    sidecar_fname : str | None
        Path to the identified sidecar file, or ``None`` if none could be found
        and ``on_error`` was set to ``'warn'`` or ``'ignore'``.
    """
    if on_error not in ("warn", "raise", "ignore"):
        raise ValueError(
            f"Acceptable values for on_error are: warn, raise, "
            f"ignore, but got: {on_error}"
        )

    if bids_path.root is None:
        raise ValueError(
            "The root of the BIDSPath must be set to find a matching sidecar file."
        )
    bids_root = Path(bids_path.root)

    if inherit or candidates is not None:
        sidecars = _find_inherited_sidecars(
            bids_path, suffix=suffix, extension=extension, candidates=candidates
        )
        if sidecars:
            return sidecars if inherit else sidecars[-1]
        msg = (
            f"Did not find any {suffix or bids_path.suffix}{extension or ''} "
            f"associated with {bids_path.basename}."
        )
        if on_error == "raise":
            raise RuntimeError(msg)
        elif on_error == "warn":
            warn(msg)
        return [] if inherit else None

    # Try to shortcut the search
    shortcut_file = _find_matching_sidecar_shortcut(
        bids_path, suffix=suffix, extension=extension
    )
    if shortcut_file is not None:
        # Have to treat coordsystem and electrodes a special way: check for others at
        # same level of hierarchy and only take the short path if exactly one match is
        # found; if we find more than one let the slow code below run and emit
        # a proper message (or ignore etc.)
        if suffix in ("coordsystem", "electrodes"):
            # if we have more than one, don't shortcut, allow code below to be
            # executed (slow but will result in the error message)
            search_suffix = f"{suffix}{extension or _ext_map[suffix]}"
            check_name = f"{shortcut_file.name[-len(search_suffix) :]}*{search_suffix}"
            if len(list(_path_glob(shortcut_file.parent, check_name))) == 1:
                return shortcut_file
        else:
            return shortcut_file

    # search suffix is BIDS-suffix and extension
    if suffix is not None:
        search_suffix = suffix

        # do not search for suffix if suffix is explicitly passed
        bids_path = bids_path.copy()
        bids_path.check = False
        bids_path.update(suffix=None)
    elif bids_path.suffix is not None:
        search_suffix = bids_path.suffix
    else:
        search_suffix = ""

    if extension is not None:
        search_suffix += extension

        # do not search for extension if extension is explicitly passed
        bids_path = bids_path.copy()
        bids_path.check = False
        bids_path = bids_path.update(extension=None)
    elif bids_path.extension is not None:
        search_suffix += bids_path.extension

    # We only use subject and session as identifier, because all other
    # parameters are potentially not binding for metadata sidecar files

    # Start with searches using subject as root
    subj_base = f"sub-{bids_path.subject}"

    # Find all potential sidecar files

    # 1. Always check the subject root:
    #
    #    sub-N/sub-N*<search_suffix>
    #
    subj_dir = Path(glob.escape(str(bids_root))) / subj_base
    search_name = f"{subj_base}*{search_suffix}"
    search_strs_complete = [str(subj_dir / search_name)]
    # 2. Check in datatype subdirs:
    #
    #    sub-N/<datatype>/sub-N*<search_suffix>
    #
    if bids_path.datatype is not None:
        datatype_dir = bids_path.datatype
        broad_wildcard = False
    else:
        datatype_dir = "*"
        broad_wildcard = True
    search_strs_complete.append(str(subj_dir / datatype_dir / search_name))
    # 3. Check in session subdirs (if not already implicitly checked above):
    #
    #    sub-N/ses-*/sub-N_ses-*<search_suffix>
    #
    ses_name = bids_path.session or "*"
    this_dir = subj_dir / f"ses-{ses_name}"
    search_name = f"{subj_base}_ses-{ses_name}*{search_suffix}"
    if not broad_wildcard:  # the broad wildcard will return a superset of this search
        search_strs_complete.append(str(this_dir / search_name))
    # 4. Check in datatype subdirs within session subdirs:
    #
    #    sub-N/ses-*/<datatype>/sub-N_ses-*<search_suffix>
    #
    search_strs_complete.append(str(this_dir / datatype_dir / search_name))

    # Actually search now!
    candidate_list = []
    for search_str in search_strs_complete:
        candidate_list.extend(_sidecar_glob(search_str))
    best_candidates = _find_best_candidates(bids_path.entities, candidate_list)

    # If no candidates found within subject directory, search at dataset root
    # level per BIDS inheritance principle. Root-level sidecars apply to all
    # subjects and have no subject/session entities in the filename.
    root_candidates = []
    if len(best_candidates) == 0:
        root_search_str = op.join(glob.escape(str(bids_root)), f"*{search_suffix}")
        root_candidates = glob.iglob(root_search_str)
        # Filter to only files without subject entity (true root-level sidecars)
        root_candidates = [c for c in root_candidates if "sub-" not in Path(c).name]
        if root_candidates:
            # For root-level sidecars, use the one with no conflicting entities
            best_candidates = _find_best_candidates(bids_path.entities, root_candidates)
    if len(best_candidates) == 1:
        # Success
        return Path(best_candidates[0])

    # We failed. Construct a helpful error message.
    # If this was expected, simply return None, otherwise, raise an exception.
    all_candidates = candidate_list + root_candidates
    msg = None
    if len(best_candidates) == 0:
        msg = f"Did not find any {search_suffix} associated with {bids_path.basename}."
    elif len(best_candidates) > 1:
        # More than one candidates were tied for best match
        msg = (
            f"Expected to find a single {search_suffix} file "
            f"associated with {bids_path.basename}, "
            f"but found {len(all_candidates)}:\n\n" + "\n".join(all_candidates)
        )
    msg += "\n\nThe search strings were:\n" + "\n".join(search_strs_complete)
    if on_error == "raise":
        raise RuntimeError(msg)
    elif on_error == "warn":
        warn(msg)

    return None


def _find_inherited_sidecars(bids_path, suffix=None, extension=None, candidates=None):
    """Find all sidecar files that apply to a recording, from the root down."""
    if bids_path.datatype is None and bids_path.suffix in _BIDS_DATATYPES:
        bids_path = bids_path.copy().update(datatype=bids_path.suffix)
    if bids_path.datatype is None:
        raise ValueError(
            "The datatype of the BIDSPath must be set to find inherited sidecar files."
        )
    suffix = suffix or bids_path.suffix or bids_path.datatype
    extension = extension or _ext_map.get(suffix) or bids_path.extension or ".json"
    if not extension.startswith("."):
        extension = f".{extension}"
    tail = f"{suffix}{extension}"
    root = Path(bids_path.root)
    levels = [root]
    for part in bids_path.directory.relative_to(root).parts:
        levels.append(levels[-1] / part)
    if candidates is None:
        candidates = [
            Path(fname)
            for level in levels
            for fname in _sidecar_glob(op.join(glob.escape(str(level)), f"*{tail}"))
        ]
    rec_entities = {k: v for k, v in bids_path.entities.items() if v is not None}
    sidecars = []
    for fname in candidates:
        if not os.fspath(fname).endswith(tail):
            continue
        path = Path(fname)
        if (
            not path.is_absolute()
            and "://" not in str(fname)
            and not path.is_relative_to(root)
        ):
            path = root / path
        if path.parent not in levels or (
            path.name != tail and not path.name.endswith(f"_{tail}")
        ):
            continue
        found = {
            k: v
            for k, v in get_entities_from_fname(path.name, on_error="ignore").items()
            if v is not None
        }
        if found.items() <= rec_entities.items():
            sidecars.append((levels.index(path.parent), len(found), path, fname))
    return [fname for *_, fname in sorted(sidecars, key=lambda item: item[:3])]


_ext_map = {  # these sidecar files should only ever have these extensions
    "scans": ".tsv",
    "coordsystem": ".json",
    "electrodes": ".tsv",
}


_SAME_SUFFIX_DATATYPES = frozenset(
    (*EPHY_ALLOWED_DATATYPES, "beh", "dwi", "motion", "pet")
)
_TABULAR_RECORDING_SUFFIXES = frozenset(("motion", "beh", "physio", "stim"))


def _file_ext(path):
    for double_ext in (".nii.gz", ".tsv.gz"):
        if path.name.endswith(double_ext):
            return double_ext
    return path.suffix


def _validate_recording_query(bp):
    is_non_rec_ext = bp.extension in (".json", ".pos", ".mrk", ".bval", ".bvec")
    is_tsv_sidecar = bp.extension in (".tsv", ".tsv.gz") and bp.suffix not in (
        None,
        *_TABULAR_RECORDING_SUFFIXES,
    )
    is_sidecar_suffix = bp.suffix in (
        "participants",
        "sessions",
        "scans",
        "events",
        "channels",
        "electrodes",
        "optodes",
        "coordsystem",
        "headshape",
        "digitizer",
        "markers",
        "photo",
    )
    is_meg_cal = bp.datatype in (None, "meg") and bp.acquisition in (
        "crosstalk",
        "calibration",
    )
    if is_non_rec_ext or is_tsv_sidecar or is_sidecar_suffix or is_meg_cal:
        raise ValueError(f"Expected a recording path, got {bp.basename!r}.")


def _is_recording_candidate(path, bp):
    """Return True if ``path`` in a datatype folder is a recording file."""
    ext = _file_ext(path)
    stem = path.name.removesuffix(ext)
    suffix = stem.rsplit("_", 1)[-1]
    datatype = path.parent.name

    if ext in (".json", ".pos", ".mrk", ".bval", ".bvec"):
        return False
    if ext in (".tsv", ".tsv.gz") and suffix not in _TABULAR_RECORDING_SUFFIXES:
        return False
    if datatype == "meg" and get_entities_from_fname(path.name, on_error="ignore").get(
        "acquisition"
    ) in ("crosstalk", "calibration"):
        return False
    if bp.suffix is None:
        if datatype in _SAME_SUFFIX_DATATYPES and suffix != datatype:
            return False
        if suffix == "photo":
            return False
    if bp.extension is None and ext in (".eeg", ".vmrk", ".fdt", ".dat"):
        return False
    return True


def _resolve_single_recording(bp):
    """Resolve ``bp`` to a unique recording file on disk, or raise."""
    if bp.datatype and bp.suffix and bp.extension:
        fast = Path(op.join(bp.directory, bp.basename))
        if op.lexists(fast):
            return fast

    base = bp.root / f"sub-{bp.subject}"
    if bp.session is not None:
        base = base / f"ses-{bp.session}"
    try:
        os.listdir(bp.root)  # surface PermissionError on an unreadable root
        with os.scandir(base) as it:
            entries = [e for e in it if not e.name.startswith(".")]
    except FileNotFoundError:
        entries = []

    if bp.session is None:
        ses_dirs = sorted(
            e.name for e in entries if e.name.startswith("ses-") and e.is_dir()
        )
        if ses_dirs:
            raise ValueError(
                f"Subject 'sub-{bp.subject}' has session directories "
                f"({', '.join(ses_dirs)}); please specify 'session' in "
                "the BIDSPath to resolve a single recording."
            )

    allowed_dtypes = (bp.datatype,) if bp.datatype is not None else _BIDS_DATATYPES
    candidates = []
    for entry in entries:
        if entry.is_dir() and entry.name in allowed_dtypes:
            with os.scandir(entry.path) as it:
                for f in it:
                    if not f.name.startswith(".") and (
                        not f.is_dir()
                        or f.name.endswith((".ds", ".mefd", ".pdf"))
                        or "." not in f.name
                    ):
                        candidates.append(Path(f.path))

    ext_filter = (".edf", ".EDF") if bp.extension == ".edf" else bp.extension
    matches = _filter_fnames(
        candidates,
        suffix=bp.suffix,
        extension=ext_filter,
        **{k: v for k, v in bp.entities.items() if v is not None},
    )
    matches = [p for p in matches if _is_recording_candidate(p, bp)]
    if bp.split is None:
        by_recording = {}
        for p in matches:
            unsplit_key = (
                p.parent,
                get_bids_path_from_fname(p.name, check=False)
                .update(split=None)
                .basename,
            )
            by_recording.setdefault(unsplit_key, p)
        matches = list(by_recording.values())

    if not matches:
        raise FileNotFoundError(
            f"No recording file found matching {bp!r}. "
            "Please check the path or specify valid BIDSPath entities."
        )
    if len(matches) > 1:
        found_str = "\n".join(f"    {p}" for p in matches)
        raise RuntimeError(
            f"Found {len(matches)} recordings matching {bp!r}:\n{found_str}\n"
            "Please specify additional BIDSPath entities (such as task, run, "
            "acquisition, or extension) to resolve a single recording."
        )
    return matches[0]


def _same_scan_format(ext_a, ext_b):
    if ext_a.lower() == ext_b.lower():
        return True
    for group in (
        (".vhdr", ".eeg", ".vmrk"),
        (".set", ".fdt"),
        (".lay", ".dat"),
        (".pdf", ""),
    ):
        if ext_a in group and ext_b in group:
            return True
    return False


def _match_scans_rows(rows, rec_fpath, rec_bp, scans_dir, *, all_splits):
    """Return the typed row(s) from scans.tsv that match ``rec_fpath``."""
    rel_path = rec_fpath.relative_to(scans_dir)
    target_ext = _file_ext(rel_path)
    target_stem = rel_path.with_name(rel_path.name.removesuffix(target_ext))
    unsplit_name = rec_bp.copy().update(split=None, extension=None).basename

    matched = {}
    for raw_fname, row in rows.items():
        entry = Path(raw_fname.replace("\\", "/"))
        row_ext = _file_ext(entry)
        row_stem = entry.with_name(entry.name.removesuffix(row_ext))
        if not _same_scan_format(row_ext, target_ext) or (
            row_stem.parent != target_stem.parent
        ):
            continue
        if all_splits:
            if "_split-" not in row_stem.name:
                continue
            row_unsplit = (
                get_bids_path_from_fname(row_stem.name, check=False)
                .update(split=None)
                .basename
            )
            if row_unsplit != unsplit_name:
                continue
        elif row_stem != target_stem:
            continue
        if row_stem not in matched or row_ext == target_ext:
            matched[row_stem] = _typed_row(row, numeric_cols=())
    return list(matched.values())


_DIR_LISTINGS = contextvars.ContextVar("_DIR_LISTINGS", default=None)


@contextmanager
def _share_dir_listings():
    """List each directory once for all sidecar lookups made inside the block.

    Reading one recording looks up several sidecars in the same few directories.
    On network filesystems every lookup is a round trip to the server.
    """
    token = _DIR_LISTINGS.set(_DIR_LISTINGS.get() or {})  # nested: reuse
    try:
        yield
    finally:
        _DIR_LISTINGS.reset(token)


def _listed(dir_):
    """Return the entries of ``dir_`` by name, or None when listings are not shared."""
    listings = _DIR_LISTINGS.get()
    if listings is None:
        return None
    if dir_ not in listings:
        listings[dir_] = {entry.name: entry for entry in _scandir(dir_)}
    return listings[dir_]


def _sidecar_is_file(path, bids_root):
    """Like ``path.is_file()``, answered from a shared directory listing if any."""
    # The root can hold thousands of subject folders: ask for the one file there.
    entries = None if path.parent == bids_root else _listed(str(path.parent))
    if entries is None:
        return path.is_file()
    return path.name in entries and entries[path.name].is_file()


def _sidecar_glob(search_str):
    """Like ``glob.iglob(search_str)``, answered from a shared listing if any."""
    dir_, pattern = os.path.split(search_str)
    entries = None if glob.has_magic(dir_) else _listed(dir_)
    if entries is None:
        return glob.iglob(search_str)
    return [os.path.join(dir_, name) for name in fnmatch.filter(entries, pattern)]


def _find_matching_sidecar_shortcut(bids_path, suffix=None, extension=None):
    # try some shortcuts that should work for some standard files
    # (e.g., those written with MNE-BIDS) when the BIDSPath is sufficiently complete
    bids_root = bids_path.root

    # Only proceed if suffix and extension are provided, or can be inferred
    if not suffix:
        return
    extension = extension or _ext_map.get(suffix)
    if extension is None:
        return
    assert isinstance(suffix, str)
    assert isinstance(extension, str)

    # The directory hierarchy checked (in order):
    paths = list()
    if bids_path.subject is not None:
        subj_str = f"sub-{bids_path.subject}"
        subj_name = f"{subj_str}_"
        root_subj = bids_root / subj_str
        if bids_path.session is not None:
            sess_str = f"ses-{bids_path.session}"
            root_subj_sess = root_subj / sess_str
            subj_sess_name = f"{subj_str}_{sess_str}_"
            if bids_path.datatype is not None:
                # 1. root/sub-N/ses-M/datatype/sub-N_ses-M_<end>
                paths.append((root_subj_sess / bids_path.datatype, subj_sess_name))
            # 2. root/sub-N/ses-M/sub-N_ses-M_<end>
            paths.append((root_subj_sess, subj_sess_name))
        if bids_path.datatype is not None:
            # 3. root/sub-N/datatype/sub-N_<end>
            paths.append((root_subj / bids_path.datatype, subj_name))
        # 4. root/sub-N/sub-N_<end>
        paths.append((root_subj, subj_name))
    # 5. root/<end>
    paths.append((bids_root, ""))

    # Now do the heavy lifting: look for the files
    if suffix in ("scans", "coordsystem", "electrodes"):
        path_end = f"{suffix}{extension}"
        for dir_, entity_str in paths:
            # we need to check with task as well
            if suffix != "scans" and bids_path.task is not None:
                shortcut_file = dir_ / f"{entity_str}task-{bids_path.task}_{path_end}"
                if _sidecar_is_file(shortcut_file, bids_root):
                    return shortcut_file
            shortcut_file = dir_ / f"{entity_str}{path_end}"
            if _sidecar_is_file(shortcut_file, bids_root):
                return shortcut_file
    # Ensure we can use our fast path in .fpath
    # knowing that extension and suffix are not None already
    elif bids_path.datatype is not None:
        fast_path = (
            bids_path.copy()
            .update(
                check=False,
                suffix=suffix,
                extension=extension,
            )
            .fpath
        )
        if _sidecar_is_file(fast_path, bids_root):
            return fast_path


def _get_bids_suffix_and_ext(str_suffix):
    """Parse suffix for valid suffix and ext."""
    # no matter what the suffix is, suffix and extension are last
    suffix = str_suffix
    ext = None
    if "." in str_suffix:
        # handle case of multiple '.' in extension
        split_str = str_suffix.split(".")
        suffix = split_str[0]
        ext = ".".join(split_str[1:])
        ext = f".{ext}"  # prepend period
    return suffix, ext


@verbose
def get_datatypes(root, *, verbose=None):
    """Get list of data types ("modalities") present in a BIDS dataset.

    Parameters
    ----------
    root : path-like
        Path to the root of the BIDS directory.
    %(verbose)s

    Returns
    -------
    modalities : list of str
        List of the data types present in the BIDS dataset pointed to by
        ``root``.
    """
    datatypes = list()
    for sub_dir in glob.iglob(os.path.join(root, "sub-*/*/"), recursive=True):
        _dir = Path(sub_dir).parts[-1]
        if _dir in _DATATYPE_LIST:
            if _dir not in datatypes:
                datatypes.append(_dir)
        # Check session subdirs
        elif not _dir.startswith("ses-"):
            continue
        for next_dir in glob.iglob(os.path.join(sub_dir, "*/")):
            _dir = Path(next_dir).parts[-1]
            if _dir in _DATATYPE_LIST and _dir not in datatypes:
                datatypes.append(_dir)

    return sorted(datatypes)


# Helpers for testing glob accesses
def _path_glob(root, pattern):
    return root.glob(pattern)


@verbose
def get_entity_vals(
    root,
    entity_key,
    *,
    ignore_subjects="emptyroom",
    ignore_sessions=None,
    ignore_tasks=None,
    ignore_acquisitions=None,
    ignore_runs=None,
    ignore_processings=None,
    ignore_spaces=None,
    ignore_recordings=None,
    ignore_splits=None,
    ignore_descriptions=None,
    ignore_modalities=None,
    ignore_datatypes=None,
    ignore_dirs=("derivatives", "sourcedata"),
    ignore_suffixes=None,
    include_match=None,
    with_key=False,
    ignore_hidden=True,
    maxdepth=None,
    verbose=None,
):
    """Get list of values associated with an ``entity_key`` in a BIDS dataset.

    BIDS file names are organized by key-value pairs called "entities" [1]_.
    With this function, you can get all values for an entity indexed by its
    key.

    Parameters
    ----------
    root : path-like
        Path to the "root" directory from which to start traversing to gather
        BIDS entities from file- and folder names. This will commonly be the
        BIDS root, but it may also be a subdirectory inside of a BIDS dataset,
        e.g., the ``sub-X`` directory of a hypothetical subject ``X``.

        .. note:: This function searches the names of all files and directories
                  nested within ``root``. Depending on the size of your
                  dataset and storage system, searching the entire BIDS dataset
                  may take a **considerable** amount of time (seconds up to
                  several minutes). If you find yourself running into such
                  performance issues, consider limiting the search to only a
                  subdirectory in the dataset, e.g., to a single subject or
                  session only.
    entity_key : str
        The name of the entity key to search for.
    ignore_subjects : str | array-like of str | None
        Subject(s) to ignore. By default, entities from the ``emptyroom``
        mock-subject are not returned. If ``None``, include all subjects.
    ignore_sessions : str | array-like of str | None
        Session(s) to ignore. If ``None``, include all sessions.
    ignore_tasks : str | array-like of str | None
        Task(s) to ignore. If ``None``, include all tasks.
    ignore_acquisitions : str | array-like of str | None
        Acquisition(s) to ignore. If ``None``, include all acquisitions.
    ignore_runs : str | array-like of str | None
        Run(s) to ignore. If ``None``, include all runs.
    ignore_processings : str | array-like of str | None
        Processing(s) to ignore. If ``None``, include all processings.
    ignore_spaces : str | array-like of str | None
        Space(s) to ignore. If ``None``, include all spaces.
    ignore_recordings : str | array-like of str | None
        Recording(s) to ignore. If ``None``, include all recordings.
    ignore_splits : str | array-like of str | None
        Split(s) to ignore. If ``None``, include all splits.
    ignore_descriptions : str | array-like of str | None
        Description(s) to ignore. If ``None``, include all descriptions.

        .. versionadded:: 0.11
    ignore_modalities : str | array-like of str | None
        Modalities to ignore. If ``None``, include all modalities.
    ignore_datatypes : str | array-like of str | None
        Datatype(s) to ignore. If ``None``, include all datatypes (i.e.
        ``anat``, ``ieeg``, ``eeg``, ``meg``, ``func``, etc.).
    ignore_dirs : str | array-like of str | None
        Directories nested directly within ``root`` to ignore. If ``None``,
        include all directories in the search.

        .. versionadded:: 0.9
    ignore_suffixes : str | array-like of str | None
        Suffixes to ignore. If ``None``, include all suffixes. This can be helpful for
        ignoring non-data sidecars such as ``*_scans.tsv`` or ``*_coordsystem.json``.

        .. versionadded:: 0.17
    include_match : str | array-like of str | None
        Glob-style pattern(s) of *directories* to include in the search (i.e., each
        must end with ``"/"``). ``None`` (the default) is equivalent to ``"**/"``
        (search within any subdirectory of the BIDS root).

        .. versionadded:: 0.17
    with_key : bool
        If ``True``, returns the full entity with the key and the value. This
        will for example look like ``['sub-001', 'sub-002']``.
        If ``False`` (default), just returns the entity values. This
        will for example look like ``['001', '002']``.
    ignore_hidden : bool
        If ``True``, ignore hidden files and directories (those starting
        with a period ``.``).
    maxdepth : int | None
        The maximum depth into which to descend recursively for searching for
        entities. If ``None``, search the entire directory tree under ``root``,
        unless the entity is ``subject`` or ``session``, in which case
        use ``maxdepth=1`` or ``maxdepth=2``, respectively.

        .. versionadded:: 0.18
    %(verbose)s

    Returns
    -------
    entity_vals : list of str
        List of the values associated with an ``entity_key`` in the BIDS dataset
        pointed to by ``root``.

    Notes
    -----
    This function will scan the entire ``root``, except for a
    ``derivatives`` subfolder placed directly under ``root``.

    References
    ----------
    .. [1] https://bids-specification.rtfd.io/en/latest/common-principles.html#entities

    Examples
    --------
    >>> root = Path('./mne_bids/tests/data/tiny_bids').absolute()
    >>> entity_key = 'subject'
    >>> get_entity_vals(root, entity_key)
    ['01']
    >>> get_entity_vals(root, entity_key, with_key=True)
    ['sub-01']
    """
    params = inspect.signature(get_entity_vals).parameters  # for debug messages
    root = _check_fname(
        fname=root,
        overwrite="read",
        must_exist=True,
        need_dir=True,
        name="Root directory",
    )
    root = Path(root).expanduser()

    entities = (
        "subject",
        "task",
        "session",
        "acquisition",
        "run",
        "processing",
        "space",
        "recording",
        "split",
        "description",
        "suffix",
    )
    entities_abbr = (
        "sub",
        "task",
        "ses",
        "acq",
        "run",
        "proc",
        "space",
        "rec",
        "split",
        "desc",
        "suffix",
    )
    entity_long_abbr_map = dict(zip(entities, entities_abbr))

    if entity_key not in entities:
        raise ValueError(
            f"`key` must be one of: {', '.join(entities)}. Got: {entity_key}"
        )

    if entity_key == "subject" and maxdepth is None:
        maxdepth = 1
    if entity_key == "session" and maxdepth is None:
        maxdepth = 2

    ignore_subjects = _ensure_tuple(ignore_subjects)
    ignore_sessions = _ensure_tuple(ignore_sessions)
    ignore_tasks = _ensure_tuple(ignore_tasks)
    ignore_acquisitions = _ensure_tuple(ignore_acquisitions)
    ignore_runs = _ensure_tuple(ignore_runs)
    ignore_processings = _ensure_tuple(ignore_processings)
    ignore_spaces = _ensure_tuple(ignore_spaces)
    ignore_recordings = _ensure_tuple(ignore_recordings)
    ignore_splits = _ensure_tuple(ignore_splits)
    ignore_descriptions = _ensure_tuple(ignore_descriptions)
    ignore_modalities = _ensure_tuple(ignore_modalities)
    ignore_suffixes = _ensure_tuple(ignore_suffixes)
    ignore_dirs = _ensure_tuple(ignore_dirs)
    existing_ignore_dirs = [
        root / d for d in ignore_dirs if (root / d).exists() and (root / d).is_dir()
    ]
    ignore_dirs = _ensure_tuple(existing_ignore_dirs)

    p = re.compile(rf"{entity_long_abbr_map[entity_key]}-(.*?)_")
    values = list()
    entity_abbr = entity_long_abbr_map[entity_key]
    search_str = f"**/*{entity_abbr}-*_*"
    ignore_dirs_set = set(ignore_dirs)  # resolved absolute Paths, for fast lookup

    if include_match is not None:
        include_match = _ensure_tuple(include_match)
        filenames = [
            f
            for im in include_match
            for f in _path_glob(root, im + search_str)
            if not any(f.is_relative_to(d) for d in ignore_dirs_set)
            and not (
                ignore_hidden
                and any(p.startswith(".") for p in f.relative_to(root).parts)
            )
        ]
    else:
        filenames = []
        for dirpath, dirs, files in os.walk(root, topdown=True):
            dp = Path(dirpath)
            depth = len(dp.relative_to(root).parts)
            # Prevent os.walk from descending into ignored dirs
            dirs[:] = [d for d in dirs if dp / d not in ignore_dirs_set]
            if ignore_hidden:
                dirs[:] = [d for d in dirs if not d.startswith(".")]
            matched_in_dir = False
            for f in files:
                if ignore_hidden and f.startswith("."):
                    continue
                if f"{entity_abbr}-" in f and "_" in f:
                    filenames.append(dp / f)
                    matched_in_dir = True
            # Beyond maxdepth, stop descending once a match was found here
            if maxdepth is not None and depth >= maxdepth and matched_in_dir:
                dirs[:] = []

    for filename in filenames:
        if ignore_suffixes and any(
            [filename.stem.endswith(s) for s in ignore_suffixes]
        ):
            continue
        if ignore_datatypes and filename.parent.name in ignore_datatypes:
            continue
        if ignore_subjects and any(
            [filename.stem.startswith(f"sub-{s}_") for s in ignore_subjects]
        ):
            continue
        if ignore_sessions and any(
            [f"_ses-{s}_" in filename.stem for s in ignore_sessions]
        ):
            continue
        if ignore_tasks and any([f"_task-{t}_" in filename.stem for t in ignore_tasks]):
            continue
        if ignore_acquisitions and any(
            [f"_acq-{a}_" in filename.stem for a in ignore_acquisitions]
        ):
            continue
        if ignore_runs and any([f"_run-{r}_" in filename.stem for r in ignore_runs]):
            continue
        if ignore_processings and any(
            [f"_proc-{p}_" in filename.stem for p in ignore_processings]
        ):
            continue
        if ignore_spaces and any(
            [f"_space-{s}_" in filename.stem for s in ignore_spaces]
        ):
            continue
        if ignore_recordings and any(
            [f"_recording-{a}_" in filename.stem for a in ignore_recordings]
        ):
            continue
        if ignore_splits and any(
            [f"_split-{s}_" in filename.stem for s in ignore_splits]
        ):
            continue
        if ignore_descriptions and any(
            [f"_desc-{d}_" in filename.stem for d in ignore_descriptions]
        ):
            continue
        if ignore_modalities and any(
            [f"_{k}" in filename.stem for k in ignore_modalities]
        ):
            continue

        match = p.search(filename.stem)
        value = match.group(1)
        if with_key:
            value = f"{entity_long_abbr_map[entity_key]}-{value}"
        if value not in values:
            values.append(value)
            # display all non-default params passed into the function
            param_string = ", ".join(
                f"{k}={v!r}"
                for k, v in inspect.currentframe().f_back.f_locals.items()
                if k in params and v != params[k].default
            )
            logger.debug(
                "%s matched by get_entity_vals(%s)", filename.name, param_string
            )
    return sorted(values)


def _mkdir_p(path, overwrite=False):
    """Create a directory, making parent directories as needed [1].

    References
    ----------
    .. [1] stackoverflow.com/questions/600268/mkdir-p-functionality-in-python
    """
    if overwrite and op.isdir(path):
        sh.rmtree(path)
        logger.info(f"Clearing path: {path}")

    os.makedirs(path, exist_ok=True)
    if not op.isdir(path):
        logger.info(f"Creating folder: {path}")


def _find_best_candidates(params, candidate_list):
    """Return the best candidate, based on the number of param matches.

    Assign each candidate a score, based on how many entities are shared with
    the ones supplied in the ``params`` parameter. The candidate with the highest
    score wins. Candidates with entities that conflict with the supplied
    ``params`` are disqualified.

    Parameters
    ----------
    params : dict
        The entities that the candidate should match.
    candidate_list : list of str
        A list of candidate filenames.

    Returns
    -------
    best_candidates : list of str
        A list of all the candidate filenames that are tied for first place.
        Hopefully, the list will have a length of one.
    """
    params = {key: value for key, value in params.items() if value is not None}

    best_candidates = []
    best_n_matches = 0
    for candidate in candidate_list:
        n_matches = 0
        candidate_disqualified = False
        candidate_params = get_entities_from_fname(candidate)
        for entity, value in params.items():
            if entity in candidate_params:
                if candidate_params[entity] is None:
                    continue
                elif candidate_params[entity] == value:
                    n_matches += 1
                else:
                    # Incompatible entity found, candidate is disqualified
                    candidate_disqualified = True
                    break
        if not candidate_disqualified:
            if n_matches > best_n_matches:
                best_n_matches = n_matches
                best_candidates = [candidate]
            elif n_matches == best_n_matches:
                best_candidates.append(candidate)
    return best_candidates


def _get_datatypes_for_sub(*, root, sub, ses=None):
    """Retrieve data modalities for a specific subject and session."""
    subject_dir = op.join(root, f"sub-{sub}")
    if ses is not None:
        subject_dir = op.join(subject_dir, f"ses-{ses}")

    # TODO We do this to ensure we don't accidentally pick up any "spurious"
    # TODO sub-directories. But is that really necessary with valid BIDS data?
    modalities_in_dataset = get_datatypes(root=root)
    subdirs = [f.name for f in os.scandir(subject_dir) if f.is_dir()]
    available_modalities = [s for s in subdirs if s in modalities_in_dataset]
    return available_modalities


def _infer_datatype(*, root, sub, ses):
    # Check which suffix is available for this particular
    # subject & session. If we get no or multiple hits, throw an error.

    modalities = _get_datatypes_for_sub(root=root, sub=sub, ses=ses)

    # We only want to handle electrophysiological data here.
    allowed_recording_modalities = ["eeg", "emg", "ieeg", "meg"]
    modalities = list(set(modalities) & set(allowed_recording_modalities))
    if not modalities:
        raise ValueError("No electrophysiological data found.")
    elif len(modalities) >= 2:
        msg = (
            f"Found data of more than one recording datatype. Please "
            f"pass the `suffix` parameter to specify which data to load. "
            f"Found the following modalitiess: {modalities}"
        )
        raise RuntimeError(msg)

    assert len(modalities) == 1
    return modalities[0]


def _path_to_str(var):
    """Make sure var is a string or Path, return string representation."""
    if not isinstance(var, Path | str):
        raise ValueError(
            f"All path parameters must be either strings or "
            f"pathlib.Path objects. Found type {type(var)}."
        )
    else:
        return str(var)


_RE_METACHARS = frozenset(r".^$*+?{}[]\|()")


def _literal_suffix(pattern):
    """Return the longest trailing run of ``pattern`` with no regexp meaning.

    Used to derive a cheap ``str.endswith`` pre-filter from a regexp fragment.
    The result is a suffix every match of ``pattern`` must literally end with,
    so filtering on it can only reject names the regexp would reject too.
    """
    out = []
    for char in reversed(pattern):
        if char in _RE_METACHARS:
            break
        out.append(char)
    return "".join(reversed(out))


def _filter_fnames(fnames, *, suffix=None, extension=None, **entities):
    """Filter a list of BIDS filenames / paths based on BIDS entity values.

    Input can be str or list of str.

    Parameters
    ----------
    fnames : iterable of pathlib.Path | iterable of str

    Returns
    -------
    list of pathlib.Path
    """
    suffix = _ensure_tuple(suffix)
    extension = _ensure_tuple(extension)

    leading_path_str = r".*\/?"  # nothing or something ending with a `/`
    entities_str = ""
    for short, long in ALLOWED_PATH_ENTITIES_SHORT.items():
        values = _ensure_tuple(entities.get(long))
        group = (
            rf"{short}-("
            + ("|".join(re.escape(v) for v in values) if values else r"[^_]+")
            + ")"
        )
        if long == "subject":
            entities_str += group
        elif values:
            entities_str += "_" + group
        else:
            entities_str += f"(|_{group})"
    suffix_str = (
        r"_(" + "|".join(re.escape(s) for s in suffix) + ")" if suffix else r"_([^_]+)"
    )
    ext_str = (
        r"(" + "|".join(re.escape(ext) for ext in extension) + ")$"
        if extension
        else r"\.([^_]+)"
    )

    regexp = leading_path_str + entities_str + suffix_str + ext_str

    # Convert to str so we can apply the regexp ...
    fnames = [str(f) for f in fnames]

    # The regexp ends with the extension alternatives followed by ``$``, so
    # every name it can match ends with one of their literal tails. Rejecting
    # the rest with str.endswith first is exactly equivalent and much cheaper
    # than letting the regexp backtrack over the leading path of every
    # candidate (28x on a 4800-file tree).
    tails = tuple(_literal_suffix(ext) for ext in extension)
    if tails and all(tails):
        fnames = [fname for fname in fnames if fname.endswith(tails)]

    # https://stackoverflow.com/a/51246151/1944216
    fnames_filtered = sorted(filter(re.compile(regexp).match, fnames))

    # ... and return Paths.
    fnames_filtered = [Path(f) for f in fnames_filtered]
    return fnames_filtered


_FIND_KEYWORD_ENTITIES = tuple(
    ALLOWED_PATH_ENTITIES_SHORT[k] for k in _SEGMENT_FIX_KEYS
)


def find_matching_paths(
    root,
    subjects=None,
    sessions=None,
    tasks=None,
    acquisitions=None,
    runs=None,
    processings=None,
    recordings=None,
    spaces=None,
    splits=None,
    descriptions=None,
    *,
    tracking_systems=None,
    entities=None,
    suffixes=None,
    extensions=None,
    datatypes=None,
    check=False,
    ignore_json=False,
    ignore_nosub=False,
    fnames=None,
):
    """Get list of all matching paths for all matching entity values.

    Input can be str or list of str. None matches all found values.

    Performs a recursive search, starting in ``.root`` (if set), based on
    ``BIDSPath.entities`` object.

    Parameters
    ----------
    root : pathlib.Path | str
        The root of the BIDS path.
    subjects : str | array-like of str | None
        The subject ID. Corresponds to "sub".
    sessions : str | array-like of str | None
        The acquisition session. Corresponds to "ses".
    tasks : str | array-like of str | None
        The experimental task. Corresponds to "task".
    acquisitions : str | array-like of str | None
        The acquisition parameters. Corresponds to "acq".
    runs : str | array-like of str | None
        The run number. Corresponds to "run".
    processings : str | array-like of str | None
        The processing label. Corresponds to "proc".
    recordings : str | array-like of str | None
        The recording name. Corresponds to "recording".
    spaces : str | array-like of str | None
        The coordinate space for anatomical and sensor location
        files (e.g., ``*_electrodes.tsv``, ``*_markers.mrk``).
        Corresponds to "space".
        Note that valid values for ``space`` must come from a list
        of BIDS keywords as described in the BIDS specification.
    splits : str | array-like of str | None
        The split of the continuous recording file for ``.fif`` data.
        Corresponds to "split".
    descriptions : str | array-like of str | None
        This corresponds to the BIDS entity ``desc``. It is used to provide
        additional information for derivative data, e.g., preprocessed data
        may be assigned ``description='cleaned'``.

        .. versionadded:: 0.11
    tracking_systems : str | array-like of str | None
        The motion tracking system labels to match for Motion-BIDS data. These
        correspond to the BIDS entity ``tracksys``. For example,
        ``tracking_systems="omcA"`` matches filenames containing
        ``tracksys-omcA``.

        .. versionadded:: 0.19
    entities : dict | None
        The values to match for the BIDS entities that have no keyword argument
        of their own, by entity name (as in :attr:`mne_bids.BIDSPath.entities`).
        For example, ``entities={"echo": "1"}`` matches filenames containing
        ``echo-1``, and ``entities={"reconstruction": ["norm", "raw"]}`` those
        containing ``rec-norm`` or ``rec-raw``. Each value can be a str, an
        array-like of str, or None.

        .. versionadded:: 0.21
    suffixes : str | array-like of str | None
        The filename suffix. This is the entity after the
        last ``_`` before the extension. E.g., ``'channels'``.
        The following filename suffix's are accepted:
        'meg', 'markers', 'eeg', 'ieeg', 'T1w',
        'participants', 'scans', 'electrodes', 'coordsystem',
        'channels', 'events', 'headshape', 'digitizer',
        'beh', 'physio', 'stim'.
    extensions : str | array-like of str | None
        The extension of the filename. E.g., ``'.json'``.
    datatypes : str | array-like of str | None
        The BIDS data type, e.g., ``'anat'``, ``'func'``, ``'eeg'``, ``'meg'``,
        ``'ieeg'``.
    check : bool
        If ``True``, only returns paths that conform to BIDS. If ``False``
        (default), the ``.check`` attribute of the returned
        :class:`mne_bids.BIDSPath` object will be set to ``True`` for paths that
        do conform to BIDS, and to ``False`` for those that don't.
    ignore_json : bool
        If ``True``, ignores json files. Defaults to ``False``.
    ignore_nosub : bool
        If ``True``, ignores all files that are not of the form ``root/sub-*``.
        Defaults to ``False``.
    fnames : iterable of path-like | None
        File paths to filter instead of listing the files in ``root``, for
        example the members of an archive or the listing of a remote dataset.
        Each path must be inside ``root`` or relative to it, and is not checked
        for existence. The returned :class:`BIDSPath` objects are ``root``
        joined with these paths. URLs are not accepted: pass the part after the
        dataset root, for example ``"sub-01/eeg/sub-01_task-rest_eeg.edf"``.

        .. versionadded:: 0.21

    Returns
    -------
    bids_paths : list of mne_bids.BIDSPath
        The matching paths.
    """
    entities = dict() if entities is None else entities
    allowed = [
        entity
        for entity in ALLOWED_PATH_ENTITIES_SHORT.values()
        if entity not in _FIND_KEYWORD_ENTITIES
    ]
    unknown = sorted(set(entities).difference(allowed))
    if unknown:
        raise ValueError(
            f"entities got {unknown}, but its keys must be among {allowed}; the "
            "other entities have keyword arguments of their own, such as subjects."
        )
    entities_opt = dict()
    if subjects is not None:
        if isinstance(subjects, str):
            entities_opt["subject"] = subjects
        elif len(subjects) == 1:
            entities_opt["subject"] = subjects[0]
    if sessions is not None:
        if isinstance(sessions, str):
            entities_opt["session"] = sessions
        elif len(sessions) == 1:
            entities_opt["session"] = sessions[0]
    fpaths = _return_root_paths(
        root,
        datatype=datatypes,
        ignore_json=ignore_json,
        ignore_nosub=ignore_nosub,
        entities=entities_opt,
        fnames=fnames,
    )

    fpaths_filtered = _filter_fnames(
        fpaths,
        subject=subjects,
        session=sessions,
        task=tasks,
        acquisition=acquisitions,
        run=runs,
        processing=processings,
        recording=recordings,
        space=spaces,
        split=splits,
        description=descriptions,
        tracking_system=tracking_systems,
        suffix=suffixes,
        extension=extensions,
        **entities,
    )

    bids_paths = _fnames_to_bidspaths(fpaths_filtered, root, check=check)
    return bids_paths


def _return_root_paths(
    root,
    datatype=None,
    ignore_json=True,
    ignore_nosub=False,
    entities=None,
    fnames=None,
):
    """Return all file paths + .ds paths in root with entity-aware optimization.

    Can be filtered by datatype (which is present in the path but not in
    the BIDSPath basename). Can also be list of datatypes.

    Parameters
    ----------
    root : pathlib.Path | str
        The root of the BIDS path.
    datatype : str | array-like of str | None
        The BIDS data type, e.g., ``'anat'``, ``'func'``, ``'eeg'``, ``'meg'``,
        ``'ieeg'``.
    ignore_json : bool
        If ``True`` (default), do not return files ending with ``.json``.
    ignore_nosub : bool
        If ``True``, return only files of the form ``root/sub-*``. Defaults to
        ``False``.
    entities : dict | None
        Dictionary of BIDS entities to enable targeted directory scanning.
        If provided with 'subject', will scan only that subject's directory.
    fnames : iterable of path-like | None
        Paths to filter instead of listing the files in ``root``.

    Returns
    -------
    paths : list of pathlib.Path
        All files + .ds paths in ``root``, filtered according to the function
        parameters.
    """
    root = Path(root)  # if root is str
    datatypes = None if datatype is None else _ensure_tuple(datatype)
    # Start from the subject (and session) directory when they are known
    start = ()
    if entities and entities.get("subject"):
        ignore_nosub = False
        start = (f"sub-{entities['subject']}",)
        if entities.get("session"):
            start += (f"ses-{entities['session']}",)
    if fnames is not None:
        if isinstance(fnames, str | os.PathLike) or not isinstance(fnames, Iterable):
            raise TypeError(
                f"fnames must be an iterable of path-like, got {type(fnames)}"
            )
        cands = {}
        for f in fnames:
            _validate_type(f, "path-like", "fnames item")
            if "://" in str(f):
                raise ValueError(
                    f"fnames must be file paths, got the URL {f!r}: pass its path "
                    "relative to the dataset root instead"
                )
            p = Path(f)
            if p.is_relative_to(root):
                p = p.relative_to(root)
            rel = p.parts
            if p.is_absolute() or ".." in rel:
                raise ValueError(f"fnames item {f!r} is not inside root {root}")
            for i in range(1, len(rel) + 1):
                if i == len(rel) or rel[i - 1].endswith((".ds", ".mefd")):
                    cands[rel[:i]] = None
        return [
            root.joinpath(*r)
            for r in cands
            if "." in r[-1]
            and not any(x.startswith(".") for x in r)
            and not (ignore_json and r[-1].endswith(".json"))
            and not (ignore_nosub and not (len(r) > 1 and r[0].startswith("sub-")))
            and (datatypes is None or (len(r) > 1 and r[-2] in datatypes))
            and r[: len(start)] == start  # as the walk below, which starts there
        ]

    # Walk the tree once. File types come from the directory listings, so no file
    # needs a ``stat`` call of its own (a round trip on network filesystems).
    paths = []

    def visit(dir_, keep, top=False):
        # ``keep``: whether the entries listed directly in ``dir_`` are returned.
        # ``top``: whether ``dir_`` is the directory the walk starts from.
        for entry in _scandir(dir_):
            name = entry.name
            try:
                is_dir, is_file = entry.is_dir(), entry.is_file()
            except OSError:
                continue
            # Return files and CTF .ds or MEF3 .mefd directories with an extension
            # (so not README or LICENSE), and omit the JSON sidecars if
            # `ignore_json` is True.
            wanted = keep and "." in name
            if wanted and is_dir and name.endswith((".ds", ".mefd")):
                paths.append(Path(entry.path))
            elif wanted and is_file and not (ignore_json and name.endswith(".json")):
                paths.append(Path(entry.path))
            # Go into every directory, a .ds directory included, except that
            # `ignore_nosub` skips the directories of the starting directory that
            # are not subject directories (derivatives, sourcedata, code, ...).
            # Without `datatypes`, everything below is returned. With `datatypes`,
            # only the entries of a directory named after one of them are.
            if is_dir and not (top and ignore_nosub and not name.startswith("sub-")):
                visit(entry.path, datatypes is None or name in datatypes)

    # The entries of the starting directory itself are returned only by a search
    # of the whole dataset: `datatypes` restricts the result to the datatype
    # directories, and `ignore_nosub` to what is inside the sub-* directories.
    visit(root.joinpath(*start), datatypes is None and not ignore_nosub, top=True)
    return paths


def _scandir(path):
    """List the non-hidden entries of ``path`` (none if it cannot be listed)."""
    try:
        with os.scandir(path) as it:
            return [entry for entry in it if not entry.name.startswith(".")]
    except OSError:
        return []


def _fnames_to_bidspaths(fnames, root, check=False):
    """Make BIDSPaths from file names.

    To check whether the BIDSPath is conforming to BIDS if check=True, we
    first instantiate without checking and then run the check manually,
    allowing us to be more specific about the exception to catch.

    Parameters
    ----------
    fnames : list of str
        Filenames as list of strings.
    root : path-like | None
        The root directory of the BIDS dataset.
    check : bool
        If ``True``, only returns paths that conform to BIDS. If ``False``
        (default), the ``.check`` attribute of the returned
        :class:`mne_bids.BIDSPath` object will be set to ``True`` for paths that
        do conform to BIDS, and to ``False`` for those that don't.

    Returns
    -------
    bids_paths : list of mne_bids.BIDSPath
        Bids paths.
    """
    bids_paths = []
    for fname in fnames:
        fpath = Path(fname)
        try:
            # the names come from a directory listing, so the files are known to exist
            kwargs = _parse_bids_fname(fpath, assume_exists=True)
            # Use ``root`` if it reproduces the path, else the root inferred from it
            inferred_root, kwargs["root"] = kwargs["root"], root
            bids_path = BIDSPath(**kwargs, check=False)
        except ValueError as exc:
            # not even an unchecked BIDSPath can hold this file (for example,
            # FreeSurfer output in derivatives), so leave it out
            logger.debug(f"Skipping {fpath}: {exc}")
            continue
        if bids_path.directory / bids_path.basename != fpath:
            bids_path.root = inferred_root
        bids_path.check = True

        try:
            bids_path._check()
        except ValueError:
            # path is not BIDS-compatible
            if check:  # skip!
                continue
            else:
                bids_path.check = False

        bids_paths.append(bids_path)
    return bids_paths
