-- Example hook script. Load it with:
--   engine = ScriptEngine(); engine.load_file("scripts/example_hooks.lua")
--   service = JobService(registry, hooks=Hooks(engine))
--
-- Handlers run one at a time, to completion, on whichever thread the pipeline
-- is using. Nothing else runs Lua while a handler does, so plain sequential
-- code is safe, and `dd.state` can be shared without locks.
--
-- ev.name        the event; ev.stage / ev.side / ev.job_id when they apply
-- ev.attempt     0 on the first run of a stage, 1.. after a retry
-- ev.data        a copy of the event's data; edit the fields the event allows
-- ev.overrides   editable parameter overrides (job_submit, before_page, before_<stage>)
-- ev.skip(why)   before_<stage> only (not scan or align): don't run the stage
-- ev.retry(why)  after_<stage> only: run the stage again
-- ev.abort(why)  stop the job
-- dd.log / dd.emit("user.x", t) / dd.enqueue{ path=..., targets=... } / dd.job(id) / dd.state

dd.state.pages = 0

-- Count pages, and note which stage is about to run.
dd.on("before_page", function(ev)
  dd.state.pages = dd.state.pages + 1
  dd.log("page " .. dd.state.pages .. " of job " .. ev.job_id)
end)

dd.on("before_stage", function(ev)
  dd.log("debug", "starting " .. ev.stage .. " (attempt " .. ev.attempt .. ")")
end)

-- Runtime interaction: a blurry capture gets a longer scan budget before it runs.
dd.on("before_scan", function(ev)
  if ev.data.size > 20 * 1024 * 1024 then
    ev.overrides["scan.time_budget_s"] = 60
  end
end)

-- Retry the checkbox stage once with the model forced to be more cautious.
dd.on("after_checkbox", function(ev)
  if ev.data.stage.status == "failed" and ev.attempt == 0 then
    ev.retry("checkbox failed; trying again")
  end
end)

-- Post-processing: a text field that came back empty is not worth a reviewer's time.
dd.on("after_text", function(ev)
  for address, reading in pairs(ev.data.readings) do
    if reading.status == "degraded" and reading.value == "" then
      reading.status = "ok"
      reading.reason = "ok"
    end
  end
end)

-- Whole-page post-processing, then tell anything listening in Python.
dd.on("after_page", function(ev)
  local flagged = 0
  for _, reading in pairs(ev.data.readings) do
    if reading.status ~= "ok" then
      flagged = flagged + 1
    end
  end
  dd.emit("user.page_done", { job_id = ev.job_id, flagged = flagged })
end)

-- Runs after results are published, so it cannot slow a waiting caller.
dd.on("after_job", function(ev)
  if ev.data.error then
    dd.log("error", "job " .. ev.job_id .. " failed: " .. ev.data.error)
  end
end)
