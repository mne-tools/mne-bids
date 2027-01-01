"""Configuration values for MNE-BIDS."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import functools

from mne.io.constants import FIFF

BIDS_VERSION = "1.11.2"

PYBV_VERSION = "0.7.3"
EEGLABIO_VERSION = "0.0.2"
CURRYREADER_VERSION = "0.1.2"

DOI = """https://doi.org/10.21105/joss.01896"""

EPHY_ALLOWED_DATATYPES = ["eeg", "emg", "ieeg", "meg", "nirs"]

ALLOWED_DATATYPES = EPHY_ALLOWED_DATATYPES + ["anat", "beh", "motion"]
# datatypes, suffixes and entities of the BIDS schema, checked against bidsschematools
# in test_schema_entities_order_and_validation
_BIDS_DATATYPES = [
    "anat",
    "beh",
    "dwi",
    "eeg",
    "emg",
    "fmap",
    "func",
    "ieeg",
    "meg",
    "micr",
    "motion",
    "mrs",
    "nirs",
    "perf",
    "pet",
    "phenotype",
]

MEG_CONVERT_FORMATS = ["FIF", "auto"]
EEG_CONVERT_FORMATS = ["BrainVision", "EDF", "BDF", "EEGLAB", "auto"]
EMG_CONVERT_FORMATS = ["EDF", "BDF", "auto"]
IEEG_CONVERT_FORMATS = ["BrainVision", "EDF", "EEGLAB", "auto"]
NIRS_CONVERT_FORMATS = ["auto"]
MOTION_CONVERT_FORMATS = ["tsv", "auto"]
CONVERT_FORMATS = {
    "meg": MEG_CONVERT_FORMATS,
    "eeg": EEG_CONVERT_FORMATS,
    "emg": EMG_CONVERT_FORMATS,
    "ieeg": IEEG_CONVERT_FORMATS,
    "nirs": NIRS_CONVERT_FORMATS,
    "motion": MOTION_CONVERT_FORMATS,
}

# Mapping from format names to file extensions - single source of truth
# for format-to-extension resolution used in write_raw_bids.
FORMAT_EXTENSIONS = {
    "BrainVision": ".vhdr",
    "EDF": ".edf",
    "BDF": ".bdf",
    "EEGLAB": ".set",
    "FIF": ".fif",
}

# Orientation of the coordinate system dependent on manufacturer
ORIENTATION = {
    ".con": "KitYokogawa",
    ".ds": "CTF",
    ".fif": "ElektaNeuromag",
    ".pdf": "4DBti",
    ".sqd": "KitYokogawa",
}

EXT_TO_UNIT_MAP = {".con": "m", ".ds": "cm", ".fif": "m", ".pdf": "m", ".sqd": "m"}

UNITS_MNE_TO_BIDS_MAP = {
    "C": "oC",  # temperature in deg. C
}

# Mapping from FIFF unit constants to BIDS unit strings for writing
# This supplements MNE's _unit2human which doesn't include all FIFF units
UNITS_FIFF_TO_BIDS_MAP = {
    FIFF.FIFF_UNIT_M: "m",
    FIFF.FIFF_UNIT_NONE: "arbitrary",
    FIFF.FIFF_UNIT_PX: "pixel",
    FIFF.FIFF_UNIT_RAD: "rad",
}

# Mapping from BIDS unit strings to FIFF unit constants for reading
UNITS_BIDS_TO_FIFF_MAP = {
    "V": FIFF.FIFF_UNIT_V,
    "µV": FIFF.FIFF_UNIT_V,  # stored as V in FIFF, scaling handled separately
    "uV": FIFF.FIFF_UNIT_V,
    "mV": FIFF.FIFF_UNIT_V,
    "T": FIFF.FIFF_UNIT_T,
    "T/m": FIFF.FIFF_UNIT_T_M,
    "rad": FIFF.FIFF_UNIT_RAD,
    "S": FIFF.FIFF_UNIT_S,
    "oC": FIFF.FIFF_UNIT_CEL,
    "M": FIFF.FIFF_UNIT_MOL,
    "px": FIFF.FIFF_UNIT_PX,
    "pixel": FIFF.FIFF_UNIT_PX,
    "arbitrary": FIFF.FIFF_UNIT_NONE,
}

# Manufacturer names follow the restricted keywords in the BIDS MEG systems appendix:
# https://bids-specification.readthedocs.io/en/stable/appendices/meg-systems.html
meg_manufacturers = {
    ".con": "KIT/Yokogawa",
    ".ds": "CTF",
    ".fif": "Neuromag/Elekta/Megin",
    ".meg4": "CTF",
    ".pdf": "BTi/4D",
    ".sqd": "KIT/Yokogawa",
}

eeg_manufacturers = {
    ".vhdr": "Brain Products",
    ".eeg": "Brain Products",
    ".edf": "n/a",
    ".EDF": "n/a",
    ".bdf": "Biosemi",
    ".BDF": "Biosemi",
    ".set": "n/a",
    ".fdt": "n/a",
    ".lay": "Persyst",
    ".dat": "Persyst",
    ".EEG": "Nihon Kohden",
    ".cnt": "Neuroscan",
    ".CNT": "Neuroscan",
    ".bin": "EGI",
    ".cdt": "Curry",
}

ieeg_manufacturers = {
    ".vhdr": "Brain Products",
    ".eeg": "Brain Products",
    ".edf": "n/a",
    ".EDF": "n/a",
    ".set": "n/a",
    ".fdt": "n/a",
    ".mefd": "n/a",
    ".nwb": "n/a",
    ".lay": "Persyst",
    ".dat": "Persyst",
    ".EEG": "Nihon Kohden",
}

emg_manufacturers = {
    ".edf": "n/a",
    ".EDF": "n/a",
    ".bdf": "Biosemi",
    ".BDF": "Biosemi",
}

nirs_manufacturers = {".snirf": "SNIRF"}

# file-extension map to the *names* of mne-python readers. Resolving a name to the
# function imports that reader (and, transitively, much of MNE), so it is deferred
# to _get_readers() rather than done when mne_bids is imported.
_READER_NAMES = {
    ".con": "read_raw_kit",
    ".sqd": "read_raw_kit",
    ".fif": "read_raw_fif",
    ".pdf": "read_raw_bti",
    ".ds": "read_raw_ctf",
    ".vhdr": "read_raw_brainvision",
    ".edf": "read_raw_edf",
    ".EDF": "read_raw_edf",
    ".bdf": "read_raw_bdf",
    ".set": "read_raw_eeglab",
    ".lay": "read_raw_persyst",
    ".EEG": "read_raw_nihon",
    ".cnt": "read_raw_cnt",
    ".CNT": "read_raw_cnt",
    ".bin": "read_raw_egi",
    ".snirf": "read_raw_snirf",
    ".cdt": "read_raw_curry",
    ".mefd": "read_raw_mef",
    ".nwb": "read_raw_nwb",
}

_EPOCH_READER_NAMES = {".set": "read_epochs_eeglab", ".fif": "read_epochs"}

# Continuous-format files where each "trial" is a fixed-length segment of the
# file. Trial duration is read from the sidecar's ``EpochLength`` field.
_CONTINUOUS_EPOCHED_READER_NAMES = {
    ".edf": "read_raw_edf",
    ".bdf": "read_raw_bdf",
    ".vhdr": "read_raw_brainvision",
}
_EPOCHED_EXTS = frozenset(_EPOCH_READER_NAMES) | frozenset(
    _CONTINUOUS_EPOCHED_READER_NAMES
)
# Some file extensions are ambiguous: more than one MNE reader can produce a
# file with that extension. For example, ``.cnt`` is used both by Neuroscan,
# read via :func:`mne.io.read_raw_cnt`, and by ANT Neuro eego recordings, read
# via :func:`mne.io.read_raw_ant`. When re-reading the original file (e.g. to
# obtain an unmodified copy), the extension alone is therefore not always enough
# to pick the reader that produced a given ``raw`` object; using the wrong one
# passes mismatched ``raw._init_kwargs`` (e.g. ``read_raw_cnt`` does not accept
# the ``fname`` argument used by ``read_raw_ant``) and raises ``TypeError``.
# This maps the class name of the ``raw`` object to the reader that created it,
# taking precedence over the extension-based ``reader`` lookup.
# See https://github.com/mne-tools/mne-bids/issues/1500
_READER_BY_RAW_CLASS_NAMES = {"RawANT": "read_raw_ant"}

_LAZY_READERS = {
    "reader": _READER_NAMES,
    "epoch_reader": _EPOCH_READER_NAMES,
    "_continuous_epoched_reader": _CONTINUOUS_EPOCHED_READER_NAMES,
    "reader_by_raw_class": _READER_BY_RAW_CLASS_NAMES,
}


@functools.cache
def _get_readers(name):
    """Get one of the ``_LAZY_READERS`` maps, with the names resolved (and cached).

    Parameters
    ----------
    name : str
        Which map to get.

    Returns
    -------
    readers : dict
        Maps file extensions (or ``raw`` class names) to MNE reader functions.
    """
    import mne
    from mne import io

    # hasattr because a few readers need a newer MNE than we require: read_raw_mef
    # (MNE >= 1.12) and read_raw_ant (MNE >= 1.9). mne.read_epochs is not in mne.io.
    return {
        key: getattr(io, func, None) or getattr(mne, func)
        for key, func in _LAZY_READERS[name].items()
        if hasattr(io, func) or hasattr(mne, func)
    }


def __getattr__(name):
    # PEP 562: keep ``from mne_bids.config import reader`` (etc.) working, without
    # building the maps -- and thus importing mne.io -- at import time
    if name in _LAZY_READERS:
        return _get_readers(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _reader_for_raw(raw, ext):
    """Return the MNE reader function that produced ``raw``.

    Most file extensions map to a single reader, but some are shared by multiple
    readers (see :data:`reader_by_raw_class`). In that case the class of ``raw``
    is used to disambiguate, so the original file is re-read with the same reader
    that created it rather than one inferred from the (ambiguous) extension.

    Parameters
    ----------
    raw : instance of mne.io.BaseRaw
        The raw object whose original file should be re-read.
    ext : str
        The file extension (including the leading dot) of the original file.

    Returns
    -------
    reader : callable
        The ``mne.io.read_raw_*`` function to use.
    """
    return _get_readers("reader_by_raw_class").get(
        type(raw).__name__, _get_readers("reader")[ext]
    )


# Merge the manufacturer dictionaries in a python2 / python3 compatible way
# MANUFACTURERS dictionary only includes the extension of the input filename
# that mne-python accepts (e.g. BrainVision has three files, but the reader
# takes the filename for `.vhdr`)
MANUFACTURERS = dict()
MANUFACTURERS.update(meg_manufacturers)
MANUFACTURERS.update(eeg_manufacturers)
MANUFACTURERS.update(emg_manufacturers)
MANUFACTURERS.update(ieeg_manufacturers)
MANUFACTURERS.update(nirs_manufacturers)

# FIF files can store data of any MEG system, so map the system that MNE-Python
# infers from the sensor coil types (mne.channels.channels._get_meg_system)
MEG_SYSTEM_MANUFACTURERS = {
    "CTF_275": "CTF",
    "KIT": "KIT/Yokogawa",
    "Magnes_2500wh": "BTi/4D",
    "Magnes_3600wh": "BTi/4D",
}

# List of synthetic channels by manufacturer that are to be excluded from the
# channel list. Currently this is only for stimulus channels.
IGNORED_CHANNELS = {
    "KIT/Yokogawa": ["STI 014"],
    "BrainProducts": ["STI 014"],
    "n/a": ["STI 014"],  # for unknown manufacturers, ignore it
    "Biosemi": ["STI 014"],
}

allowed_extensions_meg = (".con", ".sqd", ".fif", ".pdf", ".ds")
allowed_extensions_eeg = (
    ".vhdr",  # BrainVision, accompanied by .vmrk, .eeg
    ".edf",  # European Data Format
    ".bdf",  # Biosemi
    ".set",  # EEGLAB, potentially accompanied by .fdt
)

allowed_extensions_emg = (
    ".edf",  # European Data Format
    ".bdf",  # Biosemi
)

allowed_extensions_ieeg = (
    ".vhdr",  # BrainVision, accompanied by .vmrk, .eeg
    ".edf",  # European Data Format
    ".set",  # EEGLAB, potentially accompanied by .fdt
    ".mefd",  # MEF3: Multiscale Electrophysiology File (directory)
    ".nwb",  # Neurodata without borders
)

allowed_extensions_nirs = (
    ".snirf",  # SNIRF
)

allowed_extensions_motion = (
    ".tsv",  # Tab-separated values
)

_nii_exts = (".nii", ".nii.gz")
allowed_extensions_anat = _nii_exts
allowed_extensions_dwi = _nii_exts
allowed_extensions_fmap = _nii_exts
allowed_extensions_func = _nii_exts
allowed_extensions_mrs = _nii_exts  # NIfTI-MRS, introduced in BIDS 1.10
allowed_extensions_perf = _nii_exts
allowed_extensions_pet = _nii_exts

# allowed extensions (data formats) in BIDS spec
ALLOWED_DATATYPE_EXTENSIONS = {
    "meg": allowed_extensions_meg,
    "eeg": allowed_extensions_eeg,
    "emg": allowed_extensions_emg,
    "ieeg": allowed_extensions_ieeg,
    "nirs": allowed_extensions_nirs,
    "motion": allowed_extensions_motion,
    "anat": allowed_extensions_anat,
    "dwi": allowed_extensions_dwi,
    "fmap": allowed_extensions_fmap,
    "func": allowed_extensions_func,
    "mrs": allowed_extensions_mrs,
    "perf": allowed_extensions_perf,
    "pet": allowed_extensions_pet,
}

# allow additional extensions that are not BIDS
# compliant, but we will convert to the
# recommended formats
ALLOWED_INPUT_EXTENSIONS = sorted(
    set(
        allowed_extensions_meg
        + allowed_extensions_eeg
        + allowed_extensions_emg
        + allowed_extensions_ieeg
        + allowed_extensions_nirs
        + (".lay", ".EEG", ".cnt", ".CNT", ".bin", ".cdt")
    )
)


# allowed suffixes (i.e. last "_" delimiter in the BIDS filenames before
# the extension)
ALLOWED_FILENAME_SUFFIX = [
    # datatypes:
    "meg",
    "markers",
    "eeg",
    "ieeg",
    "emg",
    "nirs",
    "T1w",
    "T2w",
    "FLASH",
    # sidecars:
    "participants",
    "scans",
    "sessions",
    "electrodes",
    "optodes",
    "channels",
    "coordsystem",
    "events",
    # MEG-specific sidecars:
    "headshape",
    "digitizer",
    # behavioral:
    "beh",
    "physio",
    "stim",
    "motion",
]
ALLOWED_FILENAME_SUFFIX += """
    2PE ADC BF CARS CONF Chimap DF DIC FA FLAIR FLUO IRT1 M0map MEGRE MESE MP2RAGE
    MPE MPM MTR MTRmap MTS MTVmap MTsat MWFmap NLO OCT PC PD PDT2 PDmap PDw PLI
    R1map R2map R2starmap RB1COR RB1map S0map SEM SPIM SR T1map T1rho T2map T2star
    T2starmap T2starw TB1AFI TB1DAM TB1EPI TB1RFM TB1SRGE TB1TFL TB1map TEM UNIT1
    VFA XPCT angio asl aslcontext asllabeling blood bold cbv colFA defacemask dwi
    epi expADC fieldmap inplaneT1 inplaneT2 m0scan magnitude magnitude1 magnitude2
    mrsi mrsref noRF pet phase phase1 phase2 phasediff photo physioevents sbref svs
    trace uCT unloc
""".split()

# converts suffix to known path modalities
SUFFIX_TO_DATATYPE = {
    "meg": "meg",
    "headshape": "meg",
    "digitizer": "meg",
    "markers": "meg",
    "eeg": "eeg",
    "ieeg": "ieeg",
    "emg": "emg",
    "T1w": "anat",
    "FLASH": "anat",
}

# allowed BIDS extensions (extension in the BIDS filename)
ALLOWED_FILENAME_EXTENSIONS = (
    ALLOWED_INPUT_EXTENSIONS
    + [".json", ".tsv", ".tsv.gz", ".nii", ".nii.gz"]
    + [".pos", ".eeg", ".vmrk"]  # extra datatype-specific metadata files.
    + [".dat", ".EEG"]  # extra eeg extensions
    + [".mrk"]  # KIT/Yokogawa/Ricoh marker coil
)

# allowed BIDSPath entities (short name -> long name), in BIDS filename order
ALLOWED_PATH_ENTITIES_SHORT = {
    "sub": "subject",
    "tpl": "template",
    "ses": "session",
    "cohort": "cohort",
    "sample": "sample",
    "task": "task",
    "tracksys": "tracking_system",
    "acq": "acquisition",
    "nuc": "nucleus",
    "voi": "volume",
    "ce": "ceagent",
    "trc": "tracer",
    "stain": "stain",
    "rec": "reconstruction",
    "dir": "direction",
    "run": "run",
    "mod": "modality",
    "echo": "echo",
    "flip": "flip",
    "inv": "inversion",
    "mt": "mtransfer",
    "part": "part",
    "proc": "processing",
    "hemi": "hemisphere",
    "space": "space",
    "recording": "recording",
    "chunk": "chunk",
    "atlas": "atlas",
    "seg": "segmentation",
    "scale": "scale",
    "res": "resolution",
    "den": "density",
    "label": "label",
    "split": "split",
    "desc": "description",
}
ALLOWED_PATH_ENTITIES = (*ALLOWED_PATH_ENTITIES_SHORT.values(), "suffix", "extension")

# Annotations to never remove during reading or writing
ANNOTATIONS_TO_KEEP = ("BAD_ACQ_SKIP",)

BIDS_STANDARD_TEMPLATE_COORDINATE_SYSTEMS = [
    "ICBM452AirSpace",
    "ICBM452Warp5Space",
    "IXI549Space",
    "fsaverage",
    "fsaverageSym",
    "fsLR",
    "MNIColin27",
    "MNI152Lin",
    "MNI152NLin2009aSym",
    "MNI152NLin2009bSym",
    "MNI152NLin2009cSym",
    "MNI152NLin2009aAsym",
    "MNI152NLin2009bAsym",
    "MNI152NLin2009cAsym",
    "MNI152NLin6Sym",
    "MNI152NLin6ASym",
    "MNI305",
    "NIHPD",
    "OASIS30AntsOASISAnts",
    "OASIS30Atropos",
    "Talairach",
    "UNCInfant",
]

coordsys_standard_template_deprecated = [
    "fsaverage3",
    "fsaverage4",
    "fsaverage5",
    "fsaverage6",
    "fsaveragesym",
    "UNCInfant0V21",
    "UNCInfant1V21",
    "UNCInfant2V21",
    "UNCInfant0V22",
    "UNCInfant1V22",
    "UNCInfant2V22",
    "UNCInfant0V23",
    "UNCInfant1V23",
    "UNCInfant2V23",
]

# accepted BIDS formats, which may be subject to change
# depending on the specification
BIDS_IEEG_COORDINATE_FRAMES = ["ACPC", "Pixels", "ScanRAS"]
BIDS_MEG_COORDINATE_FRAMES = [
    "CTF",
    "ElektaNeuromag",
    "4DBti",
    "KitYokogawa",
    "ChietiItab",
]
BIDS_EEG_COORDINATE_FRAMES = ["CapTrak", "EEGLAB", "EEGLAB-HJ"]

# accepted coordinate SI units
BIDS_COORDINATE_UNITS = ["m", "cm", "mm"]
coordsys_wildcard = ["Other"]
BIDS_SHARED_COORDINATE_FRAMES = (
    BIDS_STANDARD_TEMPLATE_COORDINATE_SYSTEMS
    + coordsys_standard_template_deprecated
    + coordsys_wildcard
)


# EMG allows arbitrary (user-defined) coord frames
class EmgCoordFrames(list):
    """Container for arbitrary (user-defined) coordinate frames (spaces)."""

    def __contains__(self, item):
        """Pretends to contain any non-empty string."""
        return isinstance(item, str) and len(item)


BIDS_EMG_COORDINATE_FRAMES = EmgCoordFrames()

ALLOWED_SPACES = dict()
ALLOWED_SPACES["meg"] = ALLOWED_SPACES["eeg"] = (
    BIDS_SHARED_COORDINATE_FRAMES
    + BIDS_MEG_COORDINATE_FRAMES
    + BIDS_EEG_COORDINATE_FRAMES
)
ALLOWED_SPACES["ieeg"] = BIDS_SHARED_COORDINATE_FRAMES + BIDS_IEEG_COORDINATE_FRAMES
ALLOWED_SPACES["emg"] = BIDS_EMG_COORDINATE_FRAMES
ALLOWED_SPACES["anat"] = None
ALLOWED_SPACES["beh"] = None
ALLOWED_SPACES["motion"] = None

# See: https://bids-specification.readthedocs.io/en/latest/appendices/entity-table.html#encephalography-eeg-ieeg-and-meg  # noqa: E501
ENTITY_VALUE_TYPE = {
    **dict.fromkeys(ALLOWED_PATH_ENTITIES, "label"),
    **dict.fromkeys(("run", "echo", "flip", "inversion", "split", "chunk"), "index"),
}

# mapping from supported BIDs coordinate frames -> MNE
BIDS_TO_MNE_FRAMES = {
    "CTF": "ctf_head",
    "4DBti": "ctf_head",
    "KitYokogawa": "ctf_head",
    "ElektaNeuromag": "head",
    "ChietiItab": "head",
    "CapTrak": "head",
    # EEGLAB uses ALS orientation, same as CTF (FieldTrip: ctf2eeglab = eye(4))
    # https://www.fieldtriptoolbox.org/faq/coordsys/
    "EEGLAB": "ctf_head",
    # EEGLAB-HJ: same as EEGLAB but uses helix-tragus junction landmarks
    "EEGLAB-HJ": "ctf_head",
    "ACPC": "ras",  # assumes T1 is ACPC-aligned, if not the coordinates are lost
    # ScanRAS: scanner-based RAS coordinates from the T1w image
    "ScanRAS": "ras",
    "fsaverage": "mni_tal",  # XXX: note fsaverage and MNI305 are the same
    "MNI305": "mni_tal",
    # MNI152 templates - all map to mni_tal as they are MNI-based
    "MNI152Lin": "mni_tal",
    "MNI152NLin6Sym": "mni_tal",
    "MNI152NLin6ASym": "mni_tal",
    "MNI152NLin2009aSym": "mni_tal",
    "MNI152NLin2009bSym": "mni_tal",
    "MNI152NLin2009cSym": "mni_tal",
    "MNI152NLin2009aAsym": "mni_tal",
    "MNI152NLin2009bAsym": "mni_tal",
    "MNI152NLin2009cAsym": "mni_tal",
    "MNIColin27": "mni_tal",
    "Talairach": "mni_tal",  # Talairach is similar to MNI
}

# mapping from supported MNE coordinate frames -> BIDS
# XXX: note that there are a lot fewer MNE available coordinate
# systems so the range of BIDS supported coordinate systems we
# can write is limited.
MNE_TO_BIDS_FRAMES = {"ctf_head": "CTF", "head": "CapTrak", "mni_tal": "fsaverage"}

# these coordinate frames in mne-python are related to scalp/meg
# 'meg', 'ctf_head', 'ctf_meg', 'head', 'unknown'
# copied from "mne.transforms.MNE_STR_TO_FRAME"
MNE_STR_TO_FRAME = dict(
    meg=FIFF.FIFFV_COORD_DEVICE,
    mri=FIFF.FIFFV_COORD_MRI,
    mri_voxel=FIFF.FIFFV_MNE_COORD_MRI_VOXEL,
    head=FIFF.FIFFV_COORD_HEAD,
    mni_tal=FIFF.FIFFV_MNE_COORD_MNI_TAL,
    ras=FIFF.FIFFV_MNE_COORD_RAS,
    fs_tal=FIFF.FIFFV_MNE_COORD_FS_TAL,
    ctf_head=FIFF.FIFFV_MNE_COORD_CTF_HEAD,
    ctf_meg=FIFF.FIFFV_MNE_COORD_CTF_DEVICE,
    unknown=FIFF.FIFFV_COORD_UNKNOWN,
)
MNE_FRAME_TO_STR = {val: key for key, val in MNE_STR_TO_FRAME.items()}

# see BIDS specification for description we copied over from each
BIDS_COORD_FRAME_DESCRIPTIONS = {
    "acpc": "The origin of the coordinate system is at the Anterior "
    "Commissure and the negative y-axis is passing through the "
    "Posterior Commissure. The positive z-axis is passing through "
    "a mid-hemispheric point in the superior direction.",
    "pixels": "If electrodes are localized in 2D space (only x and y are "
    "specified and z is n/a), then the positions in this file "
    "must correspond to the locations expressed in pixels on "
    "the photo/drawing/rendering of the electrodes on the brain. "
    "In this case, coordinates must be (row,column) pairs, with "
    "(0,0) corresponding to the upper left pixel and (N,0) "
    "corresponding to the lower left pixel.",
    "scanras": (
        "The origin of the coordinate system is the center of the "
        "gradient coil for the corresponding T1w image. The X-axis "
        "increases from left to right, the Y-axis increases from "
        "posterior to anterior, and the Z-axis increases from inferior "
        "to superior. "
        "See Appendix VIII in the BIDS specification."
    ),
    "ctf": "ALS orientation and the origin between the ears",
    "elektaneuromag": "RAS orientation and the origin between the ears",
    "4dbti": "ALS orientation and the origin between the ears",
    "kityokogawa": "ALS orientation and the origin between the ears",
    "chietiitab": "RAS orientation and the origin between the ears",
    "captrak": (
        "The X-axis goes from the left preauricular point (LPA) through "
        "the right preauricular point (RPA). "
        "The Y-axis goes orthogonally to the X-axis through the nasion (NAS). "
        "The Z-axis goes orthogonally to the XY-plane through the vertex of "
        "the head. "
        'This corresponds to a "RAS" orientation with the origin of the '
        "coordinate system approximately between the ears. "
        "See Appendix VIII in the BIDS specification."
    ),
    "eeglab": (
        "The X-axis goes from the origin towards the nasion (NAS). "
        "The Y-axis goes from the origin towards the left pre-auricular "
        "point (LPA). The Z-axis goes orthogonally to the XY-plane through "
        "the vertex of the head. "
        'This corresponds to an "ALS" orientation with the origin of the '
        "coordinate system exactly between LPA and RPA. "
        "See Appendix VIII in the BIDS specification."
    ),
    "eeglab-hj": (
        "The X-axis goes from the origin towards the nasion (NAS). "
        "The Y-axis goes from the origin towards the left helix-tragus "
        "junction point (LHJ). The Z-axis goes orthogonally to the "
        "XY-plane through the vertex of the head. "
        'This corresponds to an "ALS" orientation with the origin of the '
        "coordinate system exactly between LHJ and RHJ. "
        "See Appendix VIII in the BIDS specification."
    ),
    "fsaverage": "Defined by FreeSurfer, the MRI (surface RAS) origin is "
    "at the center of a 256×256×256 mm^3 anisotropic volume "
    "(may not be in the center of the head).",
    "icbm452airspace": 'Reference space defined by the "average of 452 '
    'T1-weighted MRIs of normal young adult brains" '
    'with "linear transforms of the subjects into the '
    "atlas space using a 12-parameter affine "
    'transformation"',
    "icbm452warp5space": 'Reference space defined by the "average of 452 '
    'T1-weighted MRIs of normal young adult brains" '
    '"based on a 5th order polynomial transformation '
    'into the atlas space"',
    "ixi549space": 'Reference space defined by the average of the "549 (...) '
    'subjects from the IXI dataset" linearly transformed to '
    "ICBM MNI 452.",
    "fsaveragesym": "The fsaverage is a dual template providing both "
    "volumetric and surface coordinates references. The "
    "volumetric template corresponds to a FreeSurfer variant "
    "of MNI305 space. The fsaverageSym atlas also defines a "
    "symmetric surface reference system (formerly described "
    "as fsaveragesym).",
    "fslr": "The fsLR is a dual template providing both volumetric and "
    "surface coordinates references. The volumetric template "
    "corresponds to MNI152NLin6Asym. Surface templates are given "
    "at several sampling densities: 164k (used by HCP pipelines "
    "for 3T and 7T anatomical analysis), 59k (used by HCP pipelines "
    "for 7T MRI bold and DWI analysis), 32k (used by HCP pipelines "
    "for 3T MRI bold and DWI analysis), or 4k (used by HCP "
    "pipelines for MEG analysis) fsaverage_LR surface "
    "reconstructed from the T1w image.",
    "mnicolin27": "Average of 27 T1 scans of a single subject.",
    "mni152lin": "Also known as ICBM (version with linear coregistration).",
    "mni152nlin6sym": "Also known as symmetric ICBM 6th generation "
    "(non-linear coregistration).",
    "mni152nlin6asym": "A variation of MNI152NLin6Sym built by A. Janke that "
    "is released as the MNI template of FSL. Volumetric "
    "templates included with HCP-Pipelines correspond to "
    "this template too.",
    "mni305": "Also known as avg305.",
    "nihpd": "Pediatric templates generated from the NIHPD sample. Available "
    "for different age groups (4.5–18.5 y.o., 4.5–8.5 y.o., "
    "7–11 y.o., 7.5–13.5 y.o., 10–14 y.o., 13–18.5 y.o. This "
    "template also comes in either -symmetric or -asymmetric flavor.",
    "oasis30antsoasisants": "See https://figshare.com/articles/ANTs_ANTsR_Brain_Templates/915436",  # noqa: E501
    "oasis30atropos": "See https://mindboggle.info/data.html",
    "talairach": "Piecewise linear scaling of the brain is implemented as "
    "described in TT88.",
    "uncinfant": "Infant Brain Atlases from Neonates to 1- and 2-year-olds.",
}

for letter in ("a", "b", "c"):
    for sym in ("Sym", "Asym"):
        BIDS_COORD_FRAME_DESCRIPTIONS[f"mni152nlin2009{letter}{sym}"] = (
            "Also known as ICBM (non-linear coregistration with 40 iterations,"
            " released in 2009). It comes in three different flavours "
            "each in symmetric or asymmetric version."
        )

REFERENCES = {
    "mne-bids": "Appelhoff, S., Sanderson, M., Brooks, T., Vliet, M., "
    "Quentin, R., Holdgraf, C., Chaumon, M., Mikulan, E., "
    "Tavabi, K., Höchenberger, R., Welke, D., Brunner, C., "
    "Rockhill, A., Larson, E., Gramfort, A. and Jas, M. (2019). "
    "MNE-BIDS: Organizing electrophysiological data into the "
    "BIDS format and facilitating their analysis. Journal of "
    "Open Source Software 4: (1896)."
    "https://doi.org/10.21105/joss.01896",
    "meg": "Niso, G., Gorgolewski, K. J., Bock, E., Brooks, T. L., "
    "Flandin, G., Gramfort, A., Henson, R. N., Jas, M., Litvak, "
    "V., Moreau, J., Oostenveld, R., Schoffelen, J., Tadel, F., "
    "Wexler, J., Baillet, S. (2018). MEG-BIDS, the brain "
    "imaging data structure extended to magnetoencephalography. "
    "Scientific Data, 5, 180110."
    "https://doi.org/10.1038/sdata.2018.110",
    "eeg": "Pernet, C. R., Appelhoff, S., Gorgolewski, K. J., "
    "Flandin, G., Phillips, C., Delorme, A., Oostenveld, R. (2019). "
    "EEG-BIDS, an extension to the brain imaging data structure "
    "for electroencephalography. Scientific Data, 6, 103."
    "https://doi.org/10.1038/s41597-019-0104-8",
    "ieeg": "Holdgraf, C., Appelhoff, S., Bickel, S., Bouchard, K., "
    "D'Ambrosio, S., David, O., … Hermes, D. (2019). iEEG-BIDS, "
    "extending the Brain Imaging Data Structure specification "
    "to human intracranial electrophysiology. Scientific Data, "
    "6, 102. https://doi.org/10.1038/s41597-019-0105-7",
    "nirs": "Luke, R., Oostenveld, R., Cockx, H., Niso, G., Shader, M., "
    "Orihuela-Espina, F., Innes-Brown, H., Tucker, S., Boas, D., Gau, R., "
    "Salo, T., Appelhoff, S., Markiewicz, C McAlpine, D., BIDS maintainers, "
    "Pollonini, L. (2023). fNIRS-BIDS, the Brain Imaging Data Structure "
    "Extended to Functional Near-Infrared Spectroscopy. PsyArXiv. "
    "https://doi.org/10.31219/osf.io/7nmcp",
    "beh": "Szinte, M., Bach, DR., Draschkow, D., Esteban, O., Gagle, B., "
    "Gau, R., Gregorova, K., Halchenko, Y.O., Huberty, S., Kling, S., Kulkarni, S., "
    "Markiewicz, C., Mikkelsen, M., Oostenveld, R., Pfarr, JK. (2026). "
    "Eye-Tracking-BIDS: the Brain Imaging Data Structure extended to gaze position "
    "and pupil data. (In review).",
    "emg": "In preparation",
}


# Mapping subject information between MNE-BIDS and MNE-Python.
HAND_BIDS_TO_MNE = {
    ("n/a",): 0,
    ("right", "r", "R", "RIGHT", "Right"): 1,
    ("left", "l", "L", "LEFT", "Left"): 2,
    ("ambidextrous", "a", "A", "AMBIDEXTROUS", "Ambidextrous"): 3,
}

HAND_MNE_TO_BIDS = {0: "n/a", 1: "R", 2: "L", 3: "A"}

SEX_BIDS_TO_MNE = {
    ("n/a", "other", "o", "O", "OTHER", "Other"): 0,
    ("male", "m", "M", "MALE", "Male"): 1,
    ("female", "f", "F", "FEMALE", "Female"): 2,
}

SEX_MNE_TO_BIDS = {0: "n/a", 1: "M", 2: "F"}


def _map_options(what, key, fro, to):
    if what == "sex":
        mapping_bids_mne = SEX_BIDS_TO_MNE
        mapping_mne_bids = SEX_MNE_TO_BIDS
    elif what == "hand":
        mapping_bids_mne = HAND_BIDS_TO_MNE
        mapping_mne_bids = HAND_MNE_TO_BIDS
    else:
        raise ValueError("Can only map `sex` and `hand`.")

    if fro == "bids" and to == "mne":
        # Many-to-one mapping
        mapped_option = None
        for bids_keys, mne_option in mapping_bids_mne.items():
            if key in bids_keys:
                mapped_option = mne_option
                break
    elif fro == "mne" and to == "bids":
        # One-to-one mapping
        mapped_option = mapping_mne_bids.get(key, None)
    else:
        raise RuntimeError(
            f"fro value {fro} and to value {to} are not accepted. Use 'mne', or 'bids'."
        )

    return mapped_option


# Which JSON data can safely be transferred from a non-anonymized to an
# anonymized dataset without accidentally exposing personal identifiable
# information
ANONYMIZED_JSON_KEY_WHITELIST = [
    # Common
    "Manufacturer",
    "ManufacturersModelName",
    "InstitutionName",
    "InstitutionalDepartmentName",
    "InstitutionAddress",
    "DeviceSerialNumber",
    # MRI
    # Many of these are not standardized, but produced by dcm2niix.
    "Modality",
    "MagneticFieldStrength",
    "ImagingFrequency",
    "StationName",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "StudyID",
    "BodyPartExamined",
    "PatientPosition",
    "ProcedureStepDescription",
    "SoftwareVersions",
    "MRAcquisitionType",
    "SeriesDescription",
    "ProtocolName",
    "ScanningSequence",
    "SequenceVariant",
    "ScanOptions",
    "SequenceName",
    "ImageType",
    "SeriesNumber",
    "AcquisitionNumber",
    "SliceThickness",
    "SAR",
    "EchoTime",
    "RepetitionTime",
    "InversionTime",
    "FlipAngle",
    "PartialFourier",
    "BaseResolution",
    "ShimSetting",
    "TxRefAmp",
    "PhaseResolution",
    "ReceiveCoilName",
    "ReceiveCoilActiveElements",
    "PulseSequenceDetails",
    "ConsistencyInfo",
    "PercentPhaseFOV",
    "PercentSampling",
    "PhaseEncodingSteps",
    "AcquisitionMatrixPE",
    "PixelBandwidth",
    "DwellTime",
    "ImageOrientationPatientDICOM",
    "InPlanePhaseEncodingDirectionDICOM",
    "ConversionSoftware",
    "ConversionSoftwareVersion",
    # Electrophys common
    "TaskName",
    "TaskDescription",
    "Instructions",
    "PowerLineFrequency",
    "SamplingFrequency",
    "SoftwareFilters",
    "RecordingType",
    "EEGChannelCount",
    "EOGChannelCount",
    "ECGChannelCount",
    "EMGChannelCount",
    "MiscChannelCount",
    "TriggerChannelCount",
    "RecordingDuration",
    # EEG
    "EEGReference",
    "EEGPlacementScheme",
    # MEG
    "DewarPosition",
    "DigitizedLandmarks",
    "DigitizedHeadPoints",
    "MEGChannelCount",
    "MEGREFChannelCount",
    "ContinuousHeadLocalization",
    "HeadCoilFrequency",
]
