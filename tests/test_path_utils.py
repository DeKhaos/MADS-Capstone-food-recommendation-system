"""Tests for the cross-platform path normalization in project_package.config."""
import os
from pathlib import Path

import pytest

from project_package.config import _to_native_str, to_native_path


@pytest.mark.parametrize("value", ["E:\\MADS-Capstone\\repo", "E:/MADS-Capstone/repo"])
def test_windows_path_on_windows(value, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    assert _to_native_str(value) == value  # native form: passed through untouched


@pytest.mark.parametrize("value", ["E:\\MADS-Capstone\\repo", "E:/MADS-Capstone/repo"])
def test_windows_path_on_posix(value, monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    assert _to_native_str(value) == "/e/MADS-Capstone/repo"


@pytest.mark.parametrize(
    "value,expected",
    [("/e/MADS-Capstone/repo", "E:\\MADS-Capstone\\repo"), ("/e", "E:\\"), ("/e/", "E:\\")],
)
def test_msys_path_on_windows(value, expected, monkeypatch):
    monkeypatch.setattr(os, "name", "nt")
    assert _to_native_str(value) == expected


def test_msys_path_on_posix(monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    assert _to_native_str("/e/MADS-Capstone/repo") == "/e/MADS-Capstone/repo"


@pytest.mark.parametrize(
    "value", ["/home/user/repo", "relative/path", ".", "", "\\\\server\\share"]
)
def test_passthrough(value, monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    assert _to_native_str(value) == value


@pytest.mark.parametrize("os_name", ["nt", "posix"])
@pytest.mark.parametrize(
    "value", ["./data", ".\\Reports", "data/processed", "../repo", "Reports"]
)
def test_relative_paths_pass_through(value, os_name, monkeypatch):
    # relative paths are OS-neutral strings: the OS's Path/open resolves them
    # against the cwd, so _to_native_str must not touch them on either OS
    monkeypatch.setattr(os, "name", os_name)
    assert _to_native_str(value) == value


def test_to_native_path_returns_absolute_path():
    # "/e/x" is an absolute path on both OSes: E:\x on Windows, /e/x on POSIX
    assert to_native_path("/e/x").is_absolute()
    assert isinstance(to_native_path("/e/x"), Path)