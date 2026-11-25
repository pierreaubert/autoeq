"""Load an optional commissioning report against the open native preset."""

import hashlib
import json
from pathlib import Path

from .payload_binding import ALGORITHM, payload_digest


def _session_file(root, name):
    if not isinstance(name, str):
        return None
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    try:
        path = (root / relative).resolve(strict=True)
        return path if path.is_relative_to(root) and path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def _hash_file(path):
    if path is None:
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _read(path):
    root, report, _ = read_field_report(path)
    return root, report


def read_field_report(path):
    path = Path(path).resolve(strict=True)
    content = path.read_bytes()
    report = json.loads(content)
    if not isinstance(report, dict):
        raise ValueError("The field report must be a JSON object")
    return path.parent, report, hashlib.sha256(content).hexdigest()


def _bound_payload(report):
    data = report.get("payload")
    if report.get("version") != "roomeq.field-session-report/v1" or not isinstance(data, dict):
        return None
    candidate = data.get("candidate_graph")
    if not isinstance(candidate, str) or not candidate:
        return None
    expected = {"algorithm": ALGORITHM, "graph_identity": candidate, "sha256": payload_digest(data, candidate)}
    return data if expected == report.get("payload_binding") else None


def verified_field_files(root, data):
    """Resolve every archived dependency by digest after reading its current bytes."""
    items = data.get("dependencies")
    if not isinstance(items, list) or not items:
        raise ValueError("dependency inventory is missing")
    files = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("invalid dependency")
        digest = item.get("sha256")
        path = _session_file(root, item.get("path"))
        if not isinstance(digest, str) or len(digest) != 64 or _hash_file(path) != digest:
            raise ValueError(f"dependency changed or is missing: {item.get('path')}")
        files[digest] = path
    if data.get("graph_sha256") not in files or data.get("protocol_sha256") not in files:
        raise ValueError("graph or protocol is absent from dependencies")
    return files


def saved_graph_path(report_path):
    """Locate the report's frozen graph for standalone invocation."""
    root, report = _read(report_path)
    data = _bound_payload(report)
    if data is None:
        raise ValueError("The field report changed or has an unsupported format")
    digest = data.get("graph_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("The field report has no saved graph digest")
    for item in data.get("dependencies", []):
        if isinstance(item, dict) and item.get("sha256") == digest:
            path = _session_file(root, item.get("path"))
            if path is not None and _hash_file(path) == digest:
                return path
    raise ValueError("Open the session directory containing the original candidate preset")


def attach_field_report(report_path, graph):
    """Hash the actual saved graph and the current local file dependencies."""
    root, report = _read(report_path)
    data = _bound_payload(report)
    candidate = data["candidate_graph"] if data is not None else ""
    slim = dict(graph)
    slim.pop("correction_decisions", None)
    loaded = {"algorithm": ALGORITHM, "graph_identity": candidate, "sha256": payload_digest(slim, candidate)}
    files = {}
    for item in (data or {}).get("dependencies", []):
        name = item.get("path") if isinstance(item, dict) else None
        if isinstance(name, str) and name not in files:
            files[name] = _hash_file(_session_file(root, name))
    return {"report": report, "loaded_graph": loaded, "files": files}
