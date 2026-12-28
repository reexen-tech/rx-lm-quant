"""Freeze and validate the host scorer without imposing host paths on containers."""
from pathlib import Path
import os
import platform
import sys
import unicodedata

from .contracts import checked_file, read, require, sha

SCHEMA = "glmasr-host-scoring-environment-v1"
HARD_FIELDS = {"executable", "python", "unicode_version", "platform", "python_implementation", "byteorder"}


def host_platform():
    system = os.uname()
    require(system.sysname == "Linux", "host scoring environment requires Linux")
    libc = os.confstr("CS_GNU_LIBC_VERSION")
    require(type(libc) is str and bool(libc.strip()), "host libc identity unavailable")
    return "-".join([system.sysname, system.release, system.machine, "with", libc.replace(" ", "")])


def freeze_host_environment():
    executable = Path(sys.executable).resolve(strict=True)
    return {"schema": SCHEMA, "scope": "host_scoring", "hard_binding": {
        "executable": {"path": str(executable), "sha256": sha(executable), "bytes": executable.stat().st_size},
        "python": sys.version, "unicode_version": unicodedata.unidata_version,
        "platform": host_platform(), "python_implementation": platform.python_implementation(),
        "byteorder": sys.byteorder}, "audit": {"invocation_executable": sys.executable,
            "description": "Host runner/observer/scorer only; HF/native use the frozen runtime image. "
                           "Executable path is the resolved physical target; invocation alias is audit-only. "
                           "Platform is Linux uname system/release/machine plus CS_GNU_LIBC_VERSION; no subprocess."}}


def validate_environment_document(document):
    require(type(document) is dict and set(document) == {"schema", "scope", "hard_binding", "audit"},
            "host environment document fields differ")
    require(document["schema"] == SCHEMA, "unknown host environment schema")
    require(document["scope"] == "host_scoring", "host environment scope must be host_scoring")
    hard = document["hard_binding"]
    require(type(hard) is dict and set(hard) == HARD_FIELDS, "host environment hard-binding fields differ")
    for field in HARD_FIELDS - {"executable"}:
        require(type(hard[field]) is str and bool(hard[field].strip()), "invalid host environment field: " + field)
    require(hard["byteorder"] in {"little", "big"}, "invalid host environment field: byteorder")
    executable = hard["executable"]
    require(type(executable) is dict and set(executable) == {"path", "sha256", "bytes"},
            "host environment interpreter fields differ")
    path = executable["path"]
    require(type(path) is str and Path(path).is_absolute() and str(Path(path)) == path
            and ".." not in Path(path).parts, "invalid host environment interpreter path")
    require(type(executable["sha256"]) is str and len(executable["sha256"]) == 64
            and all(character in "0123456789abcdef" for character in executable["sha256"]),
            "invalid host environment interpreter SHA")
    require(type(executable["bytes"]) is int and executable["bytes"] > 0,
            "invalid host environment interpreter byte count")
    audit = document["audit"]
    require(type(audit) is dict and set(audit) == {"invocation_executable", "description"},
            "host environment audit fields differ")
    require(all(type(value) is str and bool(value.strip()) for value in audit.values()),
            "invalid host environment audit field")
    require(Path(audit["invocation_executable"]).is_absolute(), "invalid audited host interpreter path")
    return document


def validate_host_environment(bundle):
    document = validate_environment_document(read(checked_file(bundle["assets"]["scoring_environment"])))
    hard = document["hard_binding"]
    require(type(sys.executable) is str and bool(sys.executable), "invalid current host interpreter path")
    current = Path(sys.executable).resolve(strict=True)
    require(str(current) == hard["executable"]["path"], "host environment differs: executable.path")
    require(current.is_file(), "host interpreter is not a regular file")
    require(sha(current) == hard["executable"]["sha256"], "host environment differs: executable.sha256")
    require(current.stat().st_size == hard["executable"]["bytes"], "host environment differs: executable.bytes")
    for field, actual in [("python", sys.version), ("unicode_version", unicodedata.unidata_version),
                          ("platform", host_platform())]:
        require(actual == hard[field], "host environment differs: " + field)
    require(platform.python_implementation() == hard["python_implementation"],
            "host environment differs: python_implementation")
    require(sys.byteorder == hard["byteorder"], "host environment differs: byteorder")
    return hard["executable"]["path"]
