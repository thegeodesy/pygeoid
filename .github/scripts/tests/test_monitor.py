"""Check the installed monitor boundary without contacting providers."""

import ast
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from thegeodesy.data import monitoring


def test_provider_contract():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import providers

    inventory = providers.inventory()
    monitoring.validate(inventory)
    for key, item in inventory.items():
        probe = Mock(return_value={"levels": {"L1": "passed"}})
        row = monitoring.observe(key, item, "daily", probe)
        if item["access"] == "manual":
            probe.assert_not_called()
            assert row["status"] == "manual"
        else:
            probe.assert_called_once_with(key, "daily")
            assert row["status"] == "healthy"


def test_transport_ownership():
    scripts = Path(__file__).resolve().parents[1]
    forbidden = {"pooch", "requests", "httpx", "urllib.request", "http.client"}
    for path in [*scripts.glob("*.py"), *(scripts.parents[1] / "src").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
                names.extend(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                continue
            assert not any(
                name == lib or name.startswith(lib + ".")
                for name in names
                for lib in forbidden
            ), path


def test_installed_entry_points(monkeypatch):
    """The monitor delegates to the installed foundation in this checkout."""
    import runpy
    from unittest.mock import Mock

    from thegeodesy.data import monitoring

    scripts = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(scripts))
    runner = Mock()
    monkeypatch.setattr(monitoring, "run", runner)

    runpy.run_path(str(scripts / "monitor.py"), run_name="__main__")
    runner.assert_called_once_with(
        sys.modules["providers"], scripts.parent / "workflows"
    )


def test_release_verifies_distributions_independently_of_sources():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    release = (workflows / "release.yml").read_text()
    assert "needs: [checks, verify]" in release
    assert "needs: [publish, verify]" in release
    assert release.count("needs.verify.outputs.manifest") == 2
    assert 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"' in release
    assert 'binding("dist", "pygeoid")' in release
    assert "sha256sum -c candidate.sha256" in release
    assert release.count("if: github.event_name == 'release'") == 2
    for source in (
        "monitor.py",
        "qualify.py",
        "source-review",
        "source-qualification",
        "SOURCE_",
        "data-integrity.yml",
        "data-sources.yml",
    ):
        assert source not in release
    assert "continue-on-error" not in release


def test_source_diagnostics_run_separately():
    workflows = Path(__file__).resolve().parents[2] / "workflows"
    integrity = (workflows / "data-integrity.yml").read_text()
    assert "qualify.py candidate" in integrity
    assert "source-inventory.json" in integrity and "pending-sources.json" in integrity
    assert not (workflows / "data-watchdog.yml").exists()
    assert (
        "Report overdue source checks" in (workflows / "data-sources.yml").read_text()
    )
    for job in ("data-sources", "data-integrity"):
        workflow = (workflows / (job + ".yml")).read_text()
        assert "schedule:" in workflow and "--previous" not in workflow
        assert 'monitor.py "$MODE"' in workflow


@pytest.mark.parametrize("failure", [None, "colorado.land", "icgem.static"])
def test_candidate_covers_registered_sources_and_separates_pending(
    tmp_path, monkeypatch, failure
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import providers
    import qualify

    from pygeoid.io import collections, datasets

    original = providers.inventory()
    files = {d.file.id for d in datasets()}
    pages = {key for key, item in original.items() if item["capability"] == "discovery"}
    assert len(pages) == sum(len(c.sources) for c in collections())
    visited = []

    def probe(key, mode):
        visited.append((key, mode))
        item = original[key]
        levels = dict.fromkeys(item["required"][mode], "passed")
        if key == failure:
            levels[item["required"][mode][-1]] = "failed"
        metrics = {}
        if key in files:
            metrics = dict(
                item["controls"],
                bytes=item["size_bytes"],
                sha256=item["sha256"],
                control="fixture",
            )
        return dict(levels=levels, metrics=metrics)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(providers, "probe", probe)
    for name in ("SOURCE_REVIEWS", "SOURCE_RECEIPTS"):
        monkeypatch.delenv(name, raising=False)
    bind = Mock(side_effect=AssertionError("Unexpected distribution check"))
    monkeypatch.setattr(monitoring, "binding", bind)
    monkeypatch.setattr(sys, "argv", ["qualify.py", "candidate"])
    if failure:
        with pytest.raises(SystemExit, match="Review"):
            qualify.main()
    else:
        qualify.main()

    selected = json.loads(Path("source-inventory.json").read_text())["inventory"]
    future = json.loads(Path("pending-sources.json").read_text())["inventory"]
    report = json.loads(Path("report.json").read_text())
    bind.assert_not_called()
    assert report["scope"] == "diagnostic" and "artifacts" not in report
    assert set(selected) == files | pages == set(report["resources"])
    assert sorted(visited) == sorted((key, "candidate") for key in selected)
    assert report["inventory"] == monitoring.inventory_id(selected)
    assert set(future) == {
        "GRAV-D",
        "NGS-grid",
        "GPS_LEV.PTS",
        "H_MSL_CGIAR_V3.DTM",
        "marine",
        "terrain",
    }
    assert set(selected).isdisjoint(future)
    assert selected | future == json.loads(json.dumps(original))
    assert all(row["edition"] == "pending" and row["reason"] for row in future.values())
    assert {
        key for key, row in report["resources"].items() if row["status"] != "healthy"
    } == ({failure} if failure else set())


def test_pending_cannot_hide_a_selected_or_required_edition(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import providers

    with monkeypatch.context() as local:
        local.setitem(providers._PENDING, "colorado.land", ("NGS", "collision"))
        with pytest.raises(ValueError, match="pending"):
            providers.diagnostic_inventories()

    for field, value in (("edition", "selected"), ("required", {"candidate": ["L5"]})):
        entries = providers.inventory()
        entries["terrain"][field] = value
        with monkeypatch.context() as local:
            local.setattr(providers, "inventory", lambda: entries.copy())
            with pytest.raises(ValueError, match="terrain"):
                providers.diagnostic_inventories()
