"""Policy tests for the response engine.

The approval gates are the product: this is the layer that decides whether a
machine may act alone. An earlier version of the project had a destructive
action (``null_route_target``) running unapproved because the config list and
the playbook disagreed, and nothing tested it. These tests pin the rules:

* every destructive playbook step is held, whatever the config says;
* the config and shipped settings name every destructive action (no drift);
* a flow parked in ``unknown_queue`` always becomes a visible incident,
  even when the predictor called it non-malicious (inf/NaN, novelty).
"""

from __future__ import annotations

import logging

import pytest

from ai_soar.config import ResponseConfig, get_settings
from ai_soar.data.schema import BENIGN_LABEL, UNKNOWN_LABEL
from ai_soar.inference.schemas import PredictionResponse
from ai_soar.response.actuators.simulated import SimulatedResponseBackend
from ai_soar.response.backends.incident_store import IncidentStore
from ai_soar.response.engine import FALLBACK_PLAYBOOK, PLAYBOOKS, ResponseEngine
from ai_soar.response.schemas import ActionStatus, IncidentStatus, Severity

DESTRUCTIVE_ACTIONS = sorted(
    {s.action for steps in PLAYBOOKS.values() for s in steps if s.destructive}
)


def make_engine(tmp_path, require_approval_for=None) -> ResponseEngine:
    return ResponseEngine(
        backend=SimulatedResponseBackend(),
        store=IncidentStore(tmp_path / "incidents.jsonl"),
        require_approval_for=[] if require_approval_for is None else require_approval_for,
    )


def prediction(
    family="DDoS",
    decision="auto_response",
    is_malicious=True,
    confidence=0.99,
    reason="test",
) -> PredictionResponse:
    return PredictionResponse(
        is_malicious=is_malicious,
        gate_probability=0.99 if is_malicious else 0.01,
        family=family,
        confidence=confidence,
        decision=decision,
        decision_reason=reason,
        gate_threshold=0.5,
    )


# --------------------------------------------------------------------------
# Config <-> playbook agreement (the original drift bug)
# --------------------------------------------------------------------------


def test_the_destructive_set_is_what_we_think_it_is() -> None:
    """If a playbook gains a destructive step, this list (and the config) must follow."""
    assert DESTRUCTIVE_ACTIONS == [
        "firewall_block_source",
        "host_isolation",
        "null_route_target",
        "waf_block",
    ]


def test_code_default_names_every_destructive_action() -> None:
    assert set(DESTRUCTIVE_ACTIONS) <= set(ResponseConfig().require_approval_for)


def test_shipped_settings_name_every_destructive_action() -> None:
    assert set(DESTRUCTIVE_ACTIONS) <= set(get_settings().response.require_approval_for)


def test_a_typo_in_the_approval_list_is_reported(tmp_path, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        make_engine(tmp_path, require_approval_for=["firewall_block"])  # the old wrong name
    assert "firewall_block" in caplog.text
    assert "typo" in caplog.text


# --------------------------------------------------------------------------
# Gate 2: destructive steps are held inside an auto_response incident
# --------------------------------------------------------------------------


@pytest.mark.parametrize("family", sorted(PLAYBOOKS))
def test_destructive_steps_are_held_even_with_an_empty_approval_list(tmp_path, family) -> None:
    """The flag on the step is the authority, not the config list."""
    engine = make_engine(tmp_path, require_approval_for=[])
    incident = engine.handle(prediction(family=family, decision="auto_response"))

    by_action = {a.action: a for a in incident.actions}
    for step in PLAYBOOKS[family]:
        status = by_action[step.action].status
        if step.destructive:
            assert status == ActionStatus.PENDING_APPROVAL, f"{family}/{step.action} ran unapproved"
        else:
            assert status == ActionStatus.SIMULATED

    has_destructive = any(s.destructive for s in PLAYBOOKS[family])
    expected = IncidentStatus.PENDING_APPROVAL if has_destructive else IncidentStatus.AUTO_RESOLVED
    assert incident.status == expected


@pytest.mark.parametrize("family", ["DoS", "DDoS"])
def test_null_route_is_never_run_unapproved(tmp_path, family) -> None:
    """Regression: 233 DoS/DDoS incidents once null-routed with no approval."""
    incident = make_engine(tmp_path).handle(prediction(family=family))
    held = {a.action for a in incident.pending_actions()}
    assert "null_route_target" in held
    assert all(a.approved_by is None for a in incident.actions)


def test_non_destructive_steps_still_run_automatically(tmp_path) -> None:
    """Holding the dangerous step must not cripple the safe automation."""
    incident = make_engine(tmp_path).handle(prediction(family="DDoS"))
    ran = {a.action for a in incident.actions if a.status == ActionStatus.SIMULATED}
    assert ran == {"rate_limit_source", "create_ticket", "notify_soc"}


def test_config_can_hold_extra_non_destructive_actions(tmp_path) -> None:
    engine = make_engine(tmp_path, require_approval_for=["create_ticket"])
    incident = engine.handle(prediction(family="PortScan"))
    states = {a.action: a.status for a in incident.actions}
    assert states["create_ticket"] == ActionStatus.PENDING_APPROVAL
    assert states["add_to_watchlist"] == ActionStatus.SIMULATED


def test_approving_releases_exactly_the_held_actions(tmp_path) -> None:
    engine = make_engine(tmp_path)
    incident = engine.handle(prediction(family="DDoS"))

    updated = engine.approve(incident.incident_id, "analyst@soc")

    assert updated.status == IncidentStatus.AUTO_RESOLVED
    released = [a for a in updated.actions if a.approved_by == "analyst@soc"]
    assert [a.action for a in released] == ["null_route_target"]
    assert released[0].status == ActionStatus.SIMULATED
    assert not updated.pending_actions()


def test_dismissing_skips_the_held_actions(tmp_path) -> None:
    engine = make_engine(tmp_path)
    incident = engine.handle(prediction(family="DDoS"))

    updated = engine.dismiss(incident.incident_id, "analyst@soc", "false positive")

    assert updated.status == IncidentStatus.DISMISSED
    skipped = [a for a in updated.actions if a.status == ActionStatus.SKIPPED]
    assert [a.action for a in skipped] == ["null_route_target"]


# --------------------------------------------------------------------------
# Gate 1: decisions that need a human hold the WHOLE playbook
# --------------------------------------------------------------------------


@pytest.mark.parametrize("decision", ["human_approval", "unknown_queue"])
def test_held_decisions_execute_nothing(tmp_path, decision) -> None:
    incident = make_engine(tmp_path).handle(prediction(family="Botnet", decision=decision))
    assert incident.status == IncidentStatus.PENDING_APPROVAL
    assert incident.actions == []


def test_approving_a_whole_playbook_hold_runs_every_step(tmp_path) -> None:
    engine = make_engine(tmp_path)
    incident = engine.handle(prediction(family="Botnet", decision="human_approval"))

    updated = engine.approve(incident.incident_id, "analyst@soc")

    assert [a.action for a in updated.actions] == [s.action for s in PLAYBOOKS["Botnet"]]
    assert all(a.approved_by == "analyst@soc" for a in updated.actions)


# --------------------------------------------------------------------------
# unknown_queue must never be a black hole
# --------------------------------------------------------------------------


def test_plain_benign_flow_creates_no_incident(tmp_path) -> None:
    engine = make_engine(tmp_path)
    benign = prediction(family=BENIGN_LABEL, decision="log_only", is_malicious=False, confidence=0.0)
    assert engine.handle(benign) is None
    assert engine.store.read_all() == []


@pytest.mark.parametrize(
    "reason",
    ["non-finite feature values (inf/nan) in request", "novel traffic: unlike anything in training"],
)
def test_unknown_queue_for_a_non_malicious_flow_still_raises_an_incident(tmp_path, reason) -> None:
    """Regression: inf/NaN flows were routed to unknown_queue and then silently dropped."""
    engine = make_engine(tmp_path)
    flow = prediction(
        family=BENIGN_LABEL, decision="unknown_queue", is_malicious=False,
        confidence=0.0, reason=reason,
    )

    incident = engine.handle(flow)

    assert incident is not None
    assert incident.family == UNKNOWN_LABEL
    assert incident.status == IncidentStatus.PENDING_APPROVAL
    assert incident.severity == Severity.MEDIUM
    assert incident.actions == []                      # nothing executes unreviewed
    assert reason in incident.decision_reason          # the analyst can see WHY
    assert engine.summary()["pending_approval"] == [incident.incident_id]
    assert len(engine.store.read_all()) == 1           # and it is in the audit log


def test_approving_an_unknown_incident_runs_only_the_safe_fallback_playbook(tmp_path) -> None:
    engine = make_engine(tmp_path)
    flow = prediction(family=BENIGN_LABEL, decision="unknown_queue", is_malicious=False, confidence=0.0)
    incident = engine.handle(flow)

    updated = engine.approve(incident.incident_id, "analyst@soc")

    assert [a.action for a in updated.actions] == [s.action for s in FALLBACK_PLAYBOOK]
    assert not any(s.destructive for s in FALLBACK_PLAYBOOK)
