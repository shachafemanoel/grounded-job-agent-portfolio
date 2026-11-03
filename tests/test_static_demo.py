"""The public demo must build review packages without external connections."""

import importlib.util
import json
import shutil
import socket
from pathlib import Path


def test_static_demo_builds_checked_pdfs_without_network(monkeypatch, tmp_path):
    def reject_connection(*args, **kwargs):
        raise AssertionError("Static demo build must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("static_demo", root / "scripts/build_static_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    shutil.copytree(root / "data", tmp_path / "data")
    (tmp_path / "scripts").mkdir()
    shutil.copy(root / "scripts/static_demo.html", tmp_path / "scripts/static_demo.html")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "OUT", tmp_path / "dist/static-space")
    module.main()
    html = (module.OUT / "index.html").read_text()
    payload = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    data = json.loads(payload.replace("<\\/", "</"))
    assert data["embedder"] == "hashing"
    assert len(data["examples"]) == 4
    assert not data["fabricated"]["ok"]
    for example in data["examples"]:
        assert example["gate"]["passed"]
        assert example["status"] == "awaiting_human_review"
        assert (module.OUT / example["pdf"]).is_file()
