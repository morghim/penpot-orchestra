from __future__ import annotations

from orchestra_events import EVENT_PROTOCOL_VERSION, EventType, make_event


def test_make_event_builds_versioned_envelope() -> None:
    event = make_event(
        event_type=EventType.agent_stream_delta,
        session_id="s1",
        turn_id="t1",
        actor_id="planner",
        payload={"event": "tool_planned"},
    )
    assert event["protocol_version"] == EVENT_PROTOCOL_VERSION
    assert event["event_type"] == EventType.agent_stream_delta.value
    assert event["session_id"] == "s1"
    assert event["turn_id"] == "t1"
    assert event["actor_id"] == "planner"
    assert event["payload"]["event"] == "tool_planned"


def test_mission_event_types_round_trip() -> None:
    for et in (
        EventType.mission_updated,
        EventType.mission_step_transition,
        EventType.mission_auto_iteration,
    ):
        ev = make_event(
            event_type=et,
            session_id="s",
            turn_id="t",
            actor_id="orchestrator",
            payload={"event": "test"},
        )
        assert ev["event_type"] == et.value
