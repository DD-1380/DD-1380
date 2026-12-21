-- Sandbox and dispatcher for dd1380 hook scripts.
--
-- The host calls the function this chunk returns once per engine with:
--   host   a table of host callbacks (log, register, emit, enqueue, job)
--   limit  the instruction budget for one handler call
-- and gets back { run = ..., load = ... }. Scripts see only the `dd` table.
--
-- Handlers are called one at a time by the host. A handler can assume nothing
-- else is running Lua while it runs, and that it will not be interrupted.

return function(host, limit)
  local sethook = debug.sethook
  local load_chunk = load
  local clock, time, date = os.clock, os.time, os.date

  -- Scripts get no file, process, module, or debug access.
  for _, name in ipairs({
    "io", "os", "debug", "package", "require", "dofile", "loadfile", "load",
    "loadstring", "collectgarbage",
  }) do
    _G[name] = nil
  end
  os = { clock = clock, time = time, date = date }

  local dd = { state = {} }
  local handlers = {}

  local function fail(message)
    if message ~= nil then
      error(message, 3)
    end
  end

  function dd.on(event, fn)
    if type(fn) ~= "function" then
      error("dd.on expects a function", 2)
    end
    fail(host.register(event))
    local list = handlers[event]
    if list == nil then
      list = {}
      handlers[event] = list
    end
    list[#list + 1] = fn
  end

  function dd.log(a, b)
    if b == nil then
      host.log("info", tostring(a))
    else
      host.log(tostring(a), tostring(b))
    end
  end

  function dd.emit(event, data)
    fail(host.emit(event, data))
  end

  function dd.enqueue(spec)
    fail(host.enqueue(spec))
  end

  function dd.job(job_id)
    return host.job(job_id)
  end

  _G.dd = dd

  local function guarded(fn, ev)
    sethook(function()
      error("script exceeded its instruction budget", 2)
    end, "", limit)
    local ok, err = pcall(fn, ev)
    sethook()
    return ok, err
  end

  local function run(event, ev)
    local errors = {}
    for _, fn in ipairs(handlers[event] or {}) do
      if ev.aborted() then
        break
      end
      local ok, err = guarded(fn, ev)
      if not ok then
        errors[#errors + 1] = tostring(err)
      end
    end
    return errors
  end

  -- Each script gets its own globals; `dd` and the standard library are shared.
  local function load_script(source, name)
    local env = setmetatable({}, { __index = _G })
    local fn, err = load_chunk(source, "@" .. name, "t", env)
    if not fn then
      error(err, 0)
    end
    return fn
  end

  return { run = run, load = load_script }
end
