-- filters/source-meta.lua
-- Make doc.meta carry the CURRENT .qmd front matter on freeze-replayed pages.
--
-- With `execute: freeze: true` Quarto feeds pandoc the markdown stored in
-- _freeze/<page>/execute-results/html.json verbatim (quarto.js
-- defrostExecuteResult, forced thaw), and that markdown still holds the YAML
-- header from the page's last execution. Quarto's own head tags (og:/twitter:)
-- read the source file, but every Lua filter reads doc.meta: the frozen header.
-- A front-matter edit on a frozen article therefore never reached translate.lua
-- (extraction records, dictionary `en` fields) or llm-seo.lua (JSON-LD).
--
-- This filter re-reads the source header and restores the keys our filters
-- consume. It leaves keys Quarto normalizes before user filters run (author,
-- date, ...) alone, and a key deleted from the source keeps its frozen value
-- until the page is re-executed. Pages that are not frozen get the same values
-- back, so the filter is a no-op for them.
--
-- Registration: FIRST in _quarto.yml `filters`, before translate.lua, so meta
-- extraction and translation see the current English values.

local KEYS = { "title", "pagetitle", "description", "image", "image-alt", "categories", "schema-section" }

-- Identity: QUARTO_DOCUMENT_FILE/PATH are stale for replayed documents (see
-- translate.lua), but the working directory is the document's directory and the
-- output basename is the document's stem.
local function source_path()
  local ph = io.popen("pwd")
  if not ph then return nil end
  local cwd = ph:read("*l")
  ph:close()
  local out = PANDOC_STATE and PANDOC_STATE.output_file or ""
  local stem = out:match("([^/]+)%.html$")
  if not (cwd and stem) then return nil end
  return cwd .. "/" .. stem .. ".qmd"
end

local function source_meta()
  local path = source_path()
  local fh = path and io.open(path, "r")
  if not fh then return nil end
  local text = fh:read("*a")
  fh:close()
  local header = text:match("^%-%-%-[ \t]*\r?\n(.-\r?\n)%-%-%-[ \t]*\r?\n")
  if not header then return nil end
  return pandoc.read("---\n" .. header .. "---\n", "markdown").meta
end

function Meta(meta)
  local src = source_meta()
  if not src then return nil end
  for _, key in ipairs(KEYS) do
    if src[key] ~= nil then meta[key] = src[key] end
  end
  return meta
end
