"""The hook points a Lua script can attach to.

Every name here is a valid first argument to ``dd.on``. Scripts may also
attach to, and emit, their own events named ``user.<something>``.

======================  =====================================  ==================  =================
event                   when                                   editable            may call
======================  =====================================  ==================  =================
job_submit              job offered, before it is accepted     overrides           abort
before_job              worker thread starts the job           -                   abort
after_job               job published (results already out)    -                   -
before_page             page run starts                        overrides           abort
after_page              page assembled                         readings, status,   abort
                                                               reasons
before_<stage>          a stage is about to run                overrides           skip, abort
after_<stage>           a stage finished                       stage, readings     retry, abort
before_stage            every ``before_<stage>``, after it     as before_<stage>   as before_<stage>
after_stage             every ``after_<stage>``, after it      as after_<stage>    as after_<stage>
======================  =====================================  ==================  =================

``<stage>`` is one of scan, align, checkbox, diagram, text. Scan and align are
required, so they cannot be skipped.
"""

from __future__ import annotations

STAGES: tuple[str, ...] = ("scan", "align", "checkbox", "diagram", "text")
REQUIRED_STAGES: frozenset[str] = frozenset({"scan", "align"})

JOB_EVENTS: tuple[str, ...] = ("job_submit", "before_job", "after_job")
PAGE_EVENTS: tuple[str, ...] = ("before_page", "after_page")
STAGE_EVENTS: tuple[str, ...] = tuple(
    f"{phase}_{name}" for name in (*STAGES, "stage") for phase in ("before", "after")
)

BUILTIN_EVENTS: frozenset[str] = frozenset(JOB_EVENTS + PAGE_EVENTS + STAGE_EVENTS)
USER_PREFIX = "user."


def known_event(name: str) -> bool:
    """A built-in event, or a script-defined one under the ``user.`` prefix."""

    return name in BUILTIN_EVENTS or (name.startswith(USER_PREFIX) and len(name) > len(USER_PREFIX))


def stage_events(phase: str, stage: str) -> list[str]:
    """The names fired around one stage, most specific first."""

    return [f"{phase}_{stage}", f"{phase}_stage"]
