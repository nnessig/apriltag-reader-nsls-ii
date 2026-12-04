"""Tests for the tag family check."""

import pytest

from apriltag_reader.families import KNOWN_FAMILIES, validate_family


@pytest.mark.parametrize("name", KNOWN_FAMILIES)
def test_validate_family_accepts_every_known_family(name):
    assert validate_family(name) == name


def test_validate_family_strips_spaces_and_commas():
    assert validate_family(" tag36h11, ") == "tag36h11"


def test_validate_family_rejects_several_families():
    with pytest.raises(ValueError, match="exactly one"):
        validate_family("tag36h11,tag16h5")


def test_validate_family_rejects_empty():
    with pytest.raises(ValueError, match="exactly one"):
        validate_family("")


def test_validate_family_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown tag family 'tag99h9'"):
        validate_family("tag99h9")
