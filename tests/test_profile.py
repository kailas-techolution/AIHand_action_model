"""The shipped profile must load, validate and render into a prompt."""

from __future__ import annotations

import pytest

from cognitive_action_model.embodiment.profile import EmbodimentProfile
from cognitive_action_model.embodiment.registry import get_profile, list_profiles


def test_aihand_profile_loads_and_validates():
    profile = get_profile("aihand")
    assert profile.name == "aihand"
    assert {"primary", "secondary_left", "secondary_right"} <= set(profile.actor_ids)
    assert profile.output_adapter == "aihand"
    assert profile.holders() and profile.manipulators()


def test_sides_resolve_to_actors():
    profile = get_profile("aihand")
    assert profile.actor_for_side("left") == "secondary_left"
    assert profile.actor_for_side("right") == "secondary_right"


def test_prompt_block_carries_the_doctrine_and_tools():
    profile = get_profile("aihand")
    block = profile.prompt_block()
    assert "COORDINATION DOCTRINE" in block
    assert "left_secondary_coupled_tweezers" in block


def test_holding_skills_are_recognised():
    profile = get_profile("aihand")
    assert profile.is_holding_skill("PRIMARY_STABILIZE")
    assert not profile.is_holding_skill("SECONDARY_FOLD_FLAP")


def test_a_tool_naming_an_unknown_actor_is_rejected():
    with pytest.raises(Exception):
        EmbodimentProfile.model_validate(
            {
                "name": "broken",
                "display_name": "Broken",
                "actors": [{"id": "arm", "display": "Arm"}],
                "tools": {"gripper": {"id": "gripper", "display": "G", "arm": "nonexistent"}},
            }
        )


def test_listing_reports_the_default():
    entries = list_profiles()
    assert any(entry["name"] == "aihand" for entry in entries)
