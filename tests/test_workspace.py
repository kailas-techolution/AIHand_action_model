"""Artefacts must land in a predictable place and be findable later."""

from __future__ import annotations

from cognitive_action_model.core.workspace import SECTIONS, RunWorkspace


def test_create_makes_every_section(isolated_settings):
    workspace = RunWorkspace.create("run123", isolated_settings)
    for section in SECTIONS:
        assert (workspace.root / section).is_dir()


def test_saving_registers_artefacts_and_round_trips(isolated_settings, scene_image):
    workspace = RunWorkspace.create("run456", isolated_settings)
    workspace.save_image("input", "input", "source.png", scene_image, "the scene")
    workspace.save_json("plan", "plan", "plan.json", {"steps": []}, "the plan")
    workspace.write_manifest({"run_id": "run456", "status": "done"}, "/artifacts/run456")

    manifest = workspace.read_manifest()
    assert manifest["status"] == "done"
    names = {a["name"] for a in manifest["artifacts"]}
    assert {"input", "plan"} <= names
    assert all(a["bytes"] > 0 for a in manifest["artifacts"])


def test_locate_finds_a_run_without_knowing_the_day(isolated_settings):
    RunWorkspace.create("findme", isolated_settings).write_manifest({"run_id": "findme"})
    assert RunWorkspace.locate("findme", isolated_settings) is not None
    assert RunWorkspace.locate("missing", isolated_settings) is None
