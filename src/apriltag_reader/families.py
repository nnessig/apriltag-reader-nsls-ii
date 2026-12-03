"""Tag family names and the one-family-per-run rule."""

# Families supported by pupil-apriltags. Several families in one detector are unreliable: tags
# are missed or reported with the wrong ID, so detection accepts exactly one.
KNOWN_FAMILIES = (
    "tag16h5",
    "tag25h9",
    "tag36h11",
    "tagCircle21h7",
    "tagCircle49h12",
    "tagCustom48h12",
    "tagStandard41h12",
    "tagStandard52h13",
)


def validate_family(families):
    """Check that exactly one known tag family is named.

    Several families in one detector are unreliable, so only one is accepted.

    Parameters
    ----------
    families : str
        A family name, optionally with surrounding spaces or commas.

    Returns
    -------
    str
        The family name.

    Raises
    ------
    ValueError
        If `families` does not name exactly one family, or the name is not in ``KNOWN_FAMILIES``.
    """
    names = families.replace(",", " ").split()
    if len(names) != 1:
        raise ValueError(f"exactly one tag family is supported, got {families!r}")
    if names[0] not in KNOWN_FAMILIES:
        raise ValueError(f"unknown tag family {names[0]!r}; use one of {', '.join(KNOWN_FAMILIES)}")
    return names[0]
