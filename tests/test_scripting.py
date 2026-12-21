import pytest

pytest.importorskip("lupa")

from dd1380.contract.reasons import Status  # noqa: E402
from dd1380.contract.results import CheckboxStageResult, Reading, StageReport  # noqa: E402
from dd1380.scripting import HookAbort, Hooks, ScriptEngine, ScriptError  # noqa: E402


def engine(source: str, **kwargs) -> ScriptEngine:
    loaded = ScriptEngine(**kwargs)
    loaded.load_source(source, "test")
    return loaded


def test_handlers_run_in_order_and_see_context():
    e = engine(
        """
        dd.state.seen = {}
        dd.on("before_scan", function(ev) table.insert(dd.state.seen, "specific:" .. ev.stage) end)
        dd.on("before_stage", function(ev) table.insert(dd.state.seen, "generic:" .. ev.stage) end)
        dd.on("before_scan", function(ev) table.insert(dd.state.seen, "second") end)
        dd.on("before_stage", function(ev) dd.emit("user.order", { seen = dd.state.seen }) end)
        """
    )
    heard = []
    e.subscribe("user.order", heard.append)
    e.fire(["before_scan", "before_stage"], context={"stage": "scan"})
    assert heard == [{"seen": ["specific:scan", "second", "generic:scan"]}]
    assert e.has_handlers("before_stage") and not e.has_handlers("after_scan")


def test_data_edits_only_come_back_for_mutable_keys():
    e = engine(
        """
        dd.on("after_checkbox", function(ev)
          ev.data.readings.a.value = true
          ev.data.stage.status = "degraded"
          ev.data.other = 1
        end)
        """
    )
    data = {"readings": {"a": {"value": False}}, "stage": {"status": "ok"}, "other": 0}
    outcome = e.fire("after_checkbox", data, mutable=("readings",))
    assert outcome.data == {"readings": {"a": {"value": True}}}
    assert data["readings"]["a"]["value"] is False


def test_empty_list_survives_a_round_trip():
    e = engine('dd.on("after_page", function(ev) ev.data.status = "failed" end)')
    outcome = e.fire("after_page", {"reasons": [], "status": "ok"}, mutable=("reasons", "status"))
    assert outcome.data == {"status": "failed"}


def test_overrides_return_only_what_changed():
    e = engine('dd.on("before_scan", function(ev) ev.overrides["scan.time_budget_s"] = 9 end)')
    outcome = e.fire("before_scan", overrides={"keep": 1}, allow=("skip",))
    assert outcome.overrides == {"scan.time_budget_s": 9}


def test_actions_respect_allow_and_abort_wins():
    e = engine(
        """
        dd.on("before_text", function(ev) ev.skip("no") ev.retry("no") end)
        dd.on("before_checkbox", function(ev) ev.skip("a") ev.abort("stop") end)
        """
    )
    skipped = e.fire("before_text", allow=("skip",))
    assert skipped.action == "skip" and skipped.reason == "no"
    assert any("ev.retry" in error for error in skipped.errors)
    aborted = e.fire("before_checkbox", allow=("skip", "abort"))
    assert aborted.action == "abort" and aborted.reason == "stop"
    with pytest.raises(HookAbort):
        aborted.raise_if_aborted()


def test_a_failing_handler_is_reported_and_the_next_still_runs():
    e = engine(
        """
        dd.on("before_job", function(ev) error("boom") end)
        dd.on("before_job", function(ev) ev.abort("second ran") end)
        """
    )
    outcome = e.fire("before_job", allow=("abort",))
    assert outcome.action == "abort"
    assert any("boom" in error for error in outcome.errors)


def test_strict_mode_raises():
    e = engine('dd.on("before_job", function(ev) error("boom") end)', strict=True)
    with pytest.raises(ScriptError):
        e.fire("before_job")


def test_sandbox_has_no_io_or_loading():
    e = engine(
        """
        dd.on("before_job", function(ev)
          if io or debug or require or load or dofile or os.execute or package then ev.abort("leaked") end
        end)
        """
    )
    assert e.fire("before_job", allow=("abort",)).action == "continue"


def test_runaway_handler_is_stopped():
    e = engine('dd.on("before_job", function(ev) while true do end end)', instruction_limit=10_000)
    outcome = e.fire("before_job")
    assert any("instruction budget" in error for error in outcome.errors)


def test_unknown_event_fails_at_load():
    with pytest.raises(ScriptError):
        engine('dd.on("before_scna", function() end)')


def test_emit_and_enqueue_run_after_the_handlers_return():
    queued = []
    e = engine(
        """
        dd.on("after_job", function(ev)
          dd.emit("user.done", { n = 1 })
          dd.enqueue({ path = "x.png" })
          dd.state.after_enqueue = true
        end)
        dd.on("user.done", function(ev) dd.state.got = ev.data.n end)
        """,
        enqueue=queued.append,
    )
    heard = []
    e.subscribe("user.done", heard.append)
    e.fire("after_job")
    assert queued == [{"path": "x.png"}]
    assert heard == [{"n": 1}]


def test_scripts_cannot_emit_builtin_events():
    e = engine('dd.on("after_job", function(ev) dd.emit("before_job", {}) end)')
    assert any("dd.emit" in error for error in e.fire("after_job").errors)


def test_fingerprint_changes_with_scripts():
    e = ScriptEngine()
    assert e.fingerprint == ""
    e.load_source("local x = 1", "one")
    first = e.fingerprint
    e.load_source("local x = 2", "two")
    assert e.fingerprint not in ("", first)


def _checkbox_result() -> CheckboxStageResult:
    stage = StageReport(stage="checkbox", status=Status.OK, reasons=["ok"], duration_s=0.1)
    reading = Reading(address="front/a", kind="checkbox", status=Status.OK, reason="ok", value=False, score=0.1)
    return CheckboxStageResult(
        status=Status.OK, reasons=["ok"], readings={"front/a": reading}, groups={}, stage=stage
    )


def test_run_stage_applies_edits_and_syncs_status():
    hooks = Hooks(
        engine(
            """
            dd.on("after_checkbox", function(ev)
              ev.data.readings["front/a"].value = true
              ev.data.stage.status = "degraded"
              ev.data.stage.reasons = { "reading_failed" }
            end)
            """
        )
    )
    result = hooks.run_stage("checkbox", lambda ov: _checkbox_result(), {})
    assert result.readings["front/a"].value is True
    assert result.status == Status.DEGRADED and result.reasons == ["reading_failed"]


def test_run_stage_rejects_an_invalid_edit_and_keeps_the_result():
    hooks = Hooks(
        engine('dd.on("after_checkbox", function(ev) ev.data.readings["front/a"].kind = "nonsense" end)')
    )
    result = hooks.run_stage("checkbox", lambda ov: _checkbox_result(), {})
    assert result.readings["front/a"].kind == "checkbox"


def test_run_stage_retries_up_to_the_limit_with_new_overrides():
    calls = []
    hooks = Hooks(
        engine(
            """
            dd.on("before_checkbox", function(ev) ev.overrides.attempt_seen = ev.attempt end)
            dd.on("after_checkbox", function(ev) ev.retry("again") end)
            """,
            max_retries=2,
        )
    )

    def run(overrides):
        calls.append(dict(overrides))
        return _checkbox_result()

    hooks.run_stage("checkbox", run, {})
    assert [call["attempt_seen"] for call in calls] == [0, 1, 2]


def test_run_stage_skip_returns_none_but_required_stages_cannot_skip():
    hooks = Hooks(
        engine(
            """
            dd.on("before_checkbox", function(ev) ev.skip("not today") end)
            dd.on("before_scan", function(ev) ev.skip("not allowed") end)
            """
        )
    )
    assert hooks.run_stage("checkbox", lambda ov: _checkbox_result(), {}) is None
    ran = []
    hooks.run_stage("scan", lambda ov: ran.append(1) or _checkbox_result(), {})
    assert ran == [1]


def test_without_an_engine_hooks_are_a_pass_through():
    hooks = Hooks()
    assert hooks.run_stage("checkbox", lambda ov: "ran", {}) == "ran"
    assert not hooks.enabled and hooks.fingerprint == ""
