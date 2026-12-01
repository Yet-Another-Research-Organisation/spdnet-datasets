"""How the covariance-series diagrams name and lay out the axes of each dataset.

Shared by ``make_series_samples.py`` (which writes the data image of a diagram, on a machine
that holds the data), ``make_series_schemas.py`` (which draws the diagrams without the data)
and the ``series-table`` directive (overlap column). Nothing here reads data.

Axis names are the same in every diagram and table:

- ``Nx`` columns / width, ``Ny`` rows / height (``Ny·Nx``: the pixels of a block or a parcel
  taken as one axis);
- ``T`` time: frames, spectrogram columns, dates, volumes, samples;
- ``C`` channels: bands, MFCC, log-mel bands, Doppler bins, polarisations, regions,
  electrodes, descriptors, coordinates of a joint;
- ``J`` joints of a skeleton.

A diagram draws three axes of the sample: ``x`` (horizontal, front face), ``y`` (vertical,
front face) and ``z`` (depth, receding). The data image is drawn on the front face, the
``x × y`` face: :func:`face_axes` gives the registry axes of that face. A 2-D sample is drawn
as a flat slab (no ``z``). AVIRIS samples have four axes: ``Ny`` and ``Nx`` are drawn as one
pixel axis ``Ny·Nx``, the pixels taken block by block.
"""

from __future__ import annotations

#: Role colours of the diagrams: variables (p), observations (n_t), token axis (S).
ROLE_COLOURS = {
    "light": {"p": "#2a6fdb", "n": "#c2780a", "S": "#19976b"},
    "dark": {"p": "#6ea0ff", "n": "#f0a640", "S": "#3fd19a"},
}
ROLE_LABELS = {"p": "variables of the covariance (p)", "n": "observations of a token (n_t)",
               "S": "token axis: the series (S)"}

#: Registry name -> kind of sample.
KIND = {
    "esc50": "audio", "gtzan": "audio", "birdset_xcm": "audio",
    "ci4r": "radar", "mvdoppler": "radar", "dopnet": "radar",
    "ntu120": "skeleton", "pastis_r": "sits", "cpazmal": "sar_dates",
    "pol_insar_island": "polsar", "air_polsar_seg": "air", "aviris_ca_ml": "aviris",
    "moabb": "eeg", "nilearn": "fmri",
}  # every other dataset: "hsi"

#: Per kind: registry axis letter -> (display name, meaning), and the drawn axes
#: (x, y, z) as registry letters (z None: flat slab; a tuple: axes drawn as one), with
#: ``down``: index 0 of the y axis at the top (images, joints) rather than at the bottom.
KINDS = {
    "audio": ({"T": ("T", "frames"), "F": ("C", "MFCC")}, ("T", "F", None), False),
    "radar": ({"T": ("T", "spectrogram columns"), "F": ("C", "Doppler bins")},
              ("T", "F", None), False),
    "eeg": ({"T": ("T", "time samples"), "C": ("C", "electrodes")}, ("T", "C", None), True),
    "fmri": ({"T": ("T", "volumes"), "R": ("C", "regions")}, ("T", "R", None), True),
    "hsi": ({"H": ("Ny", "rows"), "W": ("Nx", "columns"), "B": ("C", "bands")},
            ("W", "H", "B"), True),
    "polsar": ({"H": ("Ny", "rows"), "W": ("Nx", "columns"), "F": ("C", "log-powers")},
               ("W", "H", "F"), True),
    "air": ({"H": ("Ny", "imagette rows"), "W": ("Nx", "imagette columns"),
             "F": ("C", "descriptors")}, ("W", "H", "F"), True),
    "skeleton": ({"T": ("T", "frames"), "J": ("J", "joints"), "C": ("C", "coordinates")},
                 ("T", "J", "C"), True),
    "sits": ({"T": ("T", "dates"), "N": ("Ny·Nx", "parcel pixels"), "B": ("C", "bands")},
             ("T", "B", "N"), False),
    "sar_dates": ({"T": ("T", "dates"), "N": ("Ny·Nx", "block pixels (12 × 12)"),
                   "P": ("C", "polarisations")}, ("T", "P", "N"), True),
    "aviris": ({"T": ("T", "dates"), "H": ("Ny", "rows"), "W": ("Nx", "columns"),
                "B": ("C", "bands")}, ("T", "B", ("H", "W")), False),
}

#: Meanings that differ from the kind's, per dataset or (dataset, mode): {letter: meaning}.
MEANING = {
    "hyperleaf": {"W": "px along the leaf", "H": "px across the leaf"},
    "rices90": {"H": "px of the grain box", "W": "px of the grain box"},
    "deephsfruit": {"H": "px of the fruit box", "W": "px of the fruit box"},
    "hyperpistachio": {"H": "px of the nut crop", "W": "px of the nut crop"},
    "mvdoppler": {"T": "frames", "F": "Doppler bins (2 views)"},
    "dopnet": {"T": "frames", "F": "energy-band channels"},
    ("dopnet", "temporal"): {"F": "bands of the 128 central Doppler bins"},
    "cpazmal": {"T": "date pairs (asc + desc)",
                "P": "polarisations: HH, HV × 2 orbits"},
    "aviris_ca_ml": {"T": "dates"},
    ("ntu120", "axis"): {"C": "body axes (lateral, vertical, sagittal)"},
}

#: Variable axes when they are not the last axis (registry letters); every other axis that
#: is not a one-index token axis holds observations.
VARIABLES = {
    ("ntu120", "axis"): ("J",),
    ("ntu120", "window_p45"): ("J", "C"),
    ("ntu120", "part"): ("J", "C"),
    ("cpazmal", "dates_both"): ("T", "P"),
}

#: Modes whose tokens depend on the data (windows entirely inside the object): the diagram
#: tokenizes the object mask of the sample image instead of a full sample.
DATA_CUT = {("hyperpistachio", "inner_windows")}


def kind(name):
    return KIND.get(name, "hsi")


def axis_names(name, mode=None):
    """{registry letter: (display name, meaning)} of a dataset and a :class:`SeriesMode`."""
    names, _, _ = KINDS[kind(name)]
    out = dict(names)
    for key in (name, (name, getattr(mode, "name", mode))):
        for letter, meaning in MEANING.get(key, {}).items():
            out[letter] = (out[letter][0], meaning)
    if kind(name) == "audio" and getattr(mode, "loader_defaults", {}).get("features") == "logmel":
        out["F"] = ("C", "log-mel bands")
    return out


def display(name, letter):
    """Display name of registry axis ``letter`` of dataset ``name`` (``"W"`` -> ``"Nx"``)."""
    return KINDS[kind(name)][0].get(letter, (letter,))[0]


def layout(name):
    """``((x, y, z), down)`` registry letters of the drawn axes."""
    _, axes, down = KINDS[kind(name)]
    return axes, down


def face_axes(name):
    """Registry letters of the front face (x, y): where the data image is drawn."""
    (x, y, _), down = layout(name)
    return x, y, down


def variables(name, mode_name, axes):
    """Registry letters of the variable axes of a mode."""
    return VARIABLES.get((name, mode_name), (axes[-1],))
