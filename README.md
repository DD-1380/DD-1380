# dd1380

## Install

```
pip install -e ".[demo,text,script]"
```

Python ≥ 3.12. Extras: `keras`, `text`, `demo`, `script`, `test`.

## Use

```python
from dd1380 import Registry, JobService, run_page
```

- A form is versioned regions (`checkbox`, `text`, `diagram`) and groups on a reference image. `Registry` publishes and pins versions.
- Stages: `scan` → `align` → `checkbox` / `diagram` / `text`. Call them alone or via `run_page` / `JobService`.
- Checkbox, text, and diagram readers are optional and passed in. Regions without a reader stay unhandled.
- Scoring against a source of truth is optional.

```
dd1380-demo --form forms/dd1380.json         # Gradio demo
python -m tccc_queue --form forms/dd1380.json --insecure 
./api/scan-cards.sh URL front.jpg back.jpg   # queue client
pytest
```

## Script hooks

Optional Lua (`script` extra). See `scripts/example_hooks.lua`.

```python
engine = ScriptEngine(); engine.load_file("scripts/example_hooks.lua")
service = JobService(registry, hooks=Hooks(engine))
```

Events: `job_submit`, `before_job`, `after_job`, `before_page`, `after_page`,
`before_<stage>`, `after_<stage>` (`scan align checkbox diagram text`),
`before_stage`, `after_stage`, `user.*`.

In a handler: `ev.overrides`, `ev.data`, `ev.skip()`, `ev.retry()`, `ev.abort()`,
`dd.log`, `dd.emit`, `dd.enqueue`, `dd.state`.

## Layout

- `src/dd1380/` library
- `api/` HTTP job queue (`PYTHONPATH=api`)
- `forms/` form definitions
- `scripts/` Lua hooks
- `tools/` form authoring (`crop_editor.py`)

# This is the rewrite. If you run into any unexepected behavior please review branch V1.

# Rewrite is mostly complete the following features from v1 (viewable as branch) are missing
- Body-diagram results from API
- Confidence scores in the HTTP API