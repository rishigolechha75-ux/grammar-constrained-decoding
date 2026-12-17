"""CLI commands that need no model download."""

import json

from gramask.cli import main


def test_check_reports_success_and_notes(tmp_path, capsys):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"type": "string", "format": "hostname"}))
    assert main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ok:") and "hostname" in out


def test_check_reports_unsupported(tmp_path, capsys):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"not": {"type": "null"}}))
    assert main(["check", str(path)]) == 1
    assert "UnsupportedSchema" in capsys.readouterr().out


def test_ebnf_match_prefix_and_reject(tmp_path, capsys):
    path = tmp_path / "g.gbnf"
    path.write_text('root ::= "[" [0-9]+ ("," [0-9]+)* "]"\n')
    assert main(["ebnf", str(path), "[1,22]"]) == 0
    assert main(["ebnf", str(path), "[1,"]) == 1
    assert main(["ebnf", str(path), "[a"]) == 1
    assert capsys.readouterr().out.split() == ["match", "viable", "prefix", "no", "match"]
