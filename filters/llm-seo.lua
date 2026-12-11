-- filters/llm-seo.lua
-- Injects schema.org JSON-LD structured data and <link rel="canonical">
-- for SEO / AI-search visibility.
--   index.qmd          -> WebSite
--   about.qmd          -> Person + ProfilePage
--   articles.qmd       -> CollectionPage
--   articles/**/*.qmd  -> Article + BreadcrumbList
--   diary.qmd          -> CollectionPage
--   diary/*.qmd        -> Article + BreadcrumbList
--   preprints.qmd      -> CollectionPage
--   preprints/*.qmd    -> ScholarlyArticle + WebPage + BreadcrumbList
--   talks.qmd          -> VideoObject per embedded video
-- Google ignores llms.txt but uses structured data, so this is the
-- high-leverage move for AI Overviews / rich results.
--
-- Language-aware: each translated tree is a Quarto profile and is matched by
-- exact token on QUARTO_PROFILE. EN output is unchanged apart from the hreflang
-- alternates added to every page.

local stringify = pandoc.utils.stringify
local mtype = pandoc.utils.type
local SITE = "https://cetagostini.github.io/"

-- ── Language detection (exact token match on QUARTO_PROFILE) ──────────
-- LANGS are the profile tokens (also the URL prefix segments, in the order
-- scripts/render-all.sh renders them); HREFLANG maps a token to the BCP47 tag
-- used for `hreflang` and schema.org `inLanguage`. The base project — no
-- profile — is English.
local LANGS = { "es", "pt" }
local HREFLANG = { en = "en", es = "es", pt = "pt-PT" }

local _profile = os.getenv("QUARTO_PROFILE") or ""
local TOKENS = {}
for tok in _profile:gmatch("[^,]+") do
  TOKENS[tok:match("^%s*(.-)%s*$")] = true
end

local LANG, PREFIX = "en", ""
for _, l in ipairs(LANGS) do
  if TOKENS[l] then LANG, PREFIX = l, l .. "/" break end
end
local TAG = HREFLANG[LANG]

-- ── Localized labels ─────────────────────────────────────────────────
local LABELS = {
  en = { home = "Home", articles = "Articles", diary = "Diary", talks = "Talks",
         preprints = "Preprints", blog_name = "Marketing Science Blog" },
  es = { home = "Inicio", articles = "Artículos", diary = "Diario", talks = "Charlas",
         preprints = "Prepublicaciones", blog_name = "Blog de ciencia del marketing" },
  pt = { home = "Início", articles = "Artigos", diary = "Diário", talks = "Palestras",
         preprints = "Preprints", blog_name = "Blog de ciência do marketing" },
}
local L = LABELS[LANG]

local MONTHS = {
  january=1, february=2, march=3, april=4, may=5, june=6,
  july=7, august=8, september=9, october=10, november=11, december=12
}

local function to_iso_date(s)
  if s == nil then return nil end
  local y, m, d = s:match("^(%d%d%d%d)%-(%d%d)%-(%d%d)$")
  if y then return s end
  local mon, day, year = s:match("^(%a+)%s+(%d+),%s+(%d+)$")
  if mon and MONTHS[mon:lower()] then
    return string.format("%04d-%02d-%02d", tonumber(year), MONTHS[mon:lower()], tonumber(day))
  end
  return s
end

local function meta_str(meta, key)
  local v = meta[key]
  if v == nil then return nil end
  local t = mtype(v)
  if t == "MetaInlines" or t == "MetaString" then return stringify(v) end
  if t == "List" then
    local parts = {}
    for _, x in ipairs(v) do table.insert(parts, stringify(x)) end
    return table.concat(parts, ", ")
  end
  return stringify(v)
end

local function authors_list(meta)
  local a = meta.author
  if a == nil then return { { name = "Carlos Trujillo" } } end
  local out = {}
  if mtype(a) == "List" then
    for _, x in ipairs(a) do
      local nm = stringify(x)
      if nm and nm ~= "" then table.insert(out, { name = nm }) end
    end
  else
    local nm = stringify(a)
    if nm and nm ~= "" then table.insert(out, { name = nm }) end
  end
  if #out == 0 then return { { name = "Carlos Trujillo" } } end
  return out
end

local function first_category(meta)
  local c = meta.categories
  if c == nil then return nil end
  if mtype(c) == "List" and c[1] then return stringify(c[1]) end
  return stringify(c)
end

-- Normalize an article `image:` path to an absolute site URL. Frontmatter in
-- the repo mixes three shapes: `../images/x.jpg` (parent-dir relative),
-- `/images/x.jpg` (root absolute) and `images/x.png` (article-dir relative,
-- e.g. cross_city keeps its art under articles/<slug>/images/).
local function article_image_url(image, base)
  if image == nil or image == "" then return nil end
  local p = image
  if p:match("^%.%./") then
    p = (p:gsub("^%.%./", ""))
  elseif p:match("^/") then
    p = (p:gsub("^/", ""))
  else
    p = "articles/" .. base .. "/" .. p
  end
  return SITE .. p
end

-- schema.org `keywords` takes a list of terms; the frontmatter `categories`
-- already are exactly that, so reuse them rather than inventing a new field.
local function keywords_list(meta)
  local c = meta.categories
  if c == nil then return nil end
  local out = {}
  if mtype(c) == "List" then
    for _, x in ipairs(c) do
      local s = stringify(x)
      if s and s ~= "" then table.insert(out, s) end
    end
  else
    local s = stringify(c)
    if s and s ~= "" then table.insert(out, s) end
  end
  if #out == 0 then return nil end
  return out
end

-- Articles point at this Blog node with `isPartOf`; the node itself is emitted
-- into the same @graph so the reference resolves.
-- Stable @id shared by both languages.
local BLOG_ID = SITE .. "#blog"
local BLOG_NAME = "Marketing Science Blog"

local function build_talk_videos(doc)
  local embeds, captions, titles = {}, {}, {}
  local function walk(blocks)
    for _, b in ipairs(blocks) do
      if b.t == "RawBlock" and b.format == "html" then
        for e in b.text:gmatch('data%-embed="([^"]+)"') do table.insert(embeds, (e:gsub("&amp;", "&"))) end
        for c in b.text:gmatch('data%-caption="([^"]+)"') do table.insert(captions, (c:gsub("&amp;", "&"))) end
        for t in b.text:gmatch('video%-card%-title">([^<]*)</span>') do table.insert(titles, t) end
      elseif b.t == "Div" then
        walk(b.content or b.blocks or {})
      end
    end
  end
  walk(doc.blocks)
  local videos = {}
  for i, e in ipairs(embeds) do
    local vo = { ["@type"] = "VideoObject", embedUrl = e }
    if titles[i] then vo.name = titles[i] end
    if captions[i] then vo.description = captions[i] end
    table.insert(videos, vo)
  end
  return videos
end

local function canonical_route(base, section)
  if section == "preprint" then
    return "preprints/" .. base .. ".html"
  elseif base == "index" then
    return ""
  elseif base == "about" or base == "articles" or base == "talks"
      or base == "diary" or base == "preprints" then
    return base .. ".html"
  elseif section == "diary" then
    return "diary/" .. base .. ".html"
  else
    return "articles/" .. base .. "/" .. base .. ".html"
  end
end

function Pandoc(doc)
  local meta = doc.meta
  local out = PANDOC_STATE.output_file or ""
  -- Quarto invokes pandoc with the output basename, but normalize to the last
  -- path segment so URL building stays correct if invoked with a nested path.
  local base = (out:gsub("^docs/", ""):gsub("%.html$", "")):match("([^/]+)$") or out
  local graph = {}

  local title = meta_str(meta, "title") or meta_str(meta, "pagetitle")
  local desc = meta_str(meta, "description")
  local date_iso = to_iso_date(meta_str(meta, "date"))
  local date_mod = to_iso_date(meta_str(meta, "last-modified"))
  local image = meta_str(meta, "image")

  -- ── Language-neutral route + localized URLs ────────────────────────
  -- One route per page, then prefix for each language.
  local section = meta_str(meta, "schema-section")
  local route = canonical_route(base, section)
  local en_url = SITE .. route
  local cur_url = SITE .. PREFIX .. route

  -- ── Canonical + hreflang alternates (every page, every language) ───
  local alternates = {
    '<link rel="canonical" href="' .. cur_url .. '" />\n',
    '<link rel="alternate" hreflang="en" href="' .. en_url .. '" />\n',
  }
  for _, l in ipairs(LANGS) do
    alternates[#alternates + 1] =
      '<link rel="alternate" hreflang="' .. HREFLANG[l] .. '" href="'
      .. SITE .. l .. "/" .. route .. '" />\n'
  end
  alternates[#alternates + 1] =
    '<link rel="alternate" hreflang="x-default" href="' .. en_url .. '" />'
  table.insert(doc.blocks, 1, pandoc.RawBlock("html", table.concat(alternates)))

  -- ── JSON-LD per page type ──────────────────────────────────────────

  local blog_home = SITE .. PREFIX
  local blog_node = {
    ["@type"] = "Blog",
    ["@id"] = BLOG_ID,
    name = BLOG_NAME,
    url = blog_home,
    inLanguage = TAG
  }

  if section == "preprint" then
    local article_id = cur_url .. "#preprint"
    local manuscript_language = meta_str(meta, "manuscript-language")
    if manuscript_language and meta.title then
      meta.title = pandoc.Inlines({
        pandoc.Span(meta.title, pandoc.Attr("", {}, { lang = manuscript_language }))
      })
    end
    table.insert(graph, {
      ["@type"] = "ScholarlyArticle",
      ["@id"] = article_id,
      headline = title,
      url = cur_url,
      author = meta.author and authors_list(meta),
      description = desc,
      inLanguage = manuscript_language,
      datePublished = date_iso,
      dateModified = date_mod,
      mainEntityOfPage = { ["@id"] = cur_url }
    })
    table.insert(graph, {
      ["@type"] = "WebPage",
      ["@id"] = cur_url,
      name = title,
      url = cur_url,
      inLanguage = TAG,
      mainEntity = { ["@id"] = article_id }
    })
    table.insert(graph, {
      ["@type"] = "BreadcrumbList",
      itemListElement = {
        { ["@type"] = "ListItem", position = 1, name = L.home, item = SITE .. PREFIX },
        { ["@type"] = "ListItem", position = 2, name = L.preprints,
          item = SITE .. PREFIX .. "preprints.html" },
        { ["@type"] = "ListItem", position = 3, name = title, item = cur_url }
      }
    })

  elseif base == "index" then
    table.insert(graph, {
      ["@type"] = "WebSite",
      name = (LANG ~= "en" and L.blog_name) or (title or "Marketing Science Blog"),
      url = cur_url,
      description = desc,
      inLanguage = TAG,
      author = { { ["@type"] = "Person", name = "Carlos Trujillo" } },
      publisher = { ["@type"] = "Person", name = "Carlos Trujillo" }
    })

  elseif base == "about" then
    local person = {
      ["@type"] = "Person",
      -- Stable @id (English URL) so other nodes (ProfilePage, article authors)
      -- can reference this one entity regardless of language.
      ["@id"] = SITE .. "about.html#person",
      name = "Carlos Trujillo",
      jobTitle = "Principal Data Scientist",
      url = cur_url,
      inLanguage = TAG,
      image = SITE .. "images/profile.jpg",
      sameAs = {
        "https://github.com/cetagostini",
        "https://twitter.com/cetagostini",
        "https://linkedin.com/in/cetagostini",
        "https://instagram.com/cetagostini"
      },
      worksFor = { { name = "PyMC Labs" } },
      alumniOf = {
        { ["@type"] = "EducationalOrganization", name = "Universidad José Antonio Páez" },
        { ["@type"] = "EducationalOrganization", name = "Acámica" }
      },
      email = "carlos.trujillo.agostini@gmail.com"
    }
    if desc then person.description = desc end
    table.insert(graph, person)
    table.insert(graph, {
      ["@type"] = "ProfilePage",
      url = cur_url,
      ["@id"] = cur_url,
      inLanguage = TAG,
      mainEntity = { ["@id"] = SITE .. "about.html#person" }
    })

  elseif base == "articles" then
    table.insert(graph, {
      ["@type"] = "CollectionPage",
      name = L.articles,
      url = cur_url,
      description = desc,
      inLanguage = TAG,
      publisher = { ["@type"] = "Person", name = "Carlos Trujillo" }
    })

  elseif section == "diary" then
    local url = cur_url
    local article = {
      ["@type"] = "Article", headline = title, url = url,
      inLanguage = TAG
    }
    if date_iso then article.datePublished = date_iso end
    if date_mod then article.dateModified = date_mod end
    article.author = authors_list(meta)
    if desc then article.description = desc end
    local cat = first_category(meta)
    if cat then article.articleSection = cat end
    local kws = keywords_list(meta)
    if kws then article.keywords = kws end
    article.publisher = { ["@type"] = "Person", name = "Carlos Trujillo" }
    article.mainEntityOfPage = url
    table.insert(graph, article)
    table.insert(graph, {
      ["@type"] = "BreadcrumbList",
      itemListElement = {
        { ["@type"] = "ListItem", position = 1, name = L.home, item = SITE },
        { ["@type"] = "ListItem", position = 2, name = L.diary,
          item = SITE .. PREFIX .. "diary.html" },
        { ["@type"] = "ListItem", position = 3, name = title, item = url }
      }
    })

  elseif base == "diary" or base == "preprints" then
    table.insert(graph, {
      ["@type"] = "CollectionPage",
      name = L[base],
      url = cur_url,
      description = desc,
      inLanguage = TAG
    })

  elseif base == "talks" then
    for _, vo in ipairs(build_talk_videos(doc)) do
      vo.inLanguage = TAG
      table.insert(graph, vo)
    end

  else
    -- Fallback: anything that is not a known top-level page, diary entry, or
    -- preprint is an article. Quarto invokes pandoc with the output *basename*,
    -- so `base` is the bare slug while the served path is
    -- articles/<slug>/<slug>.html (the canonical fallback above relies on the
    -- same shape). Do not test for an "articles/" prefix here — it never
    -- matches, which silently dropped the schema for every article.
    local url = cur_url
    local article = { ["@type"] = "Article", headline = title, url = url, inLanguage = TAG }
    if date_iso then article.datePublished = date_iso end
    if date_mod then article.dateModified = date_mod end
    article.author = authors_list(meta)
    if desc then article.description = desc end
    local image_url = article_image_url(image, base)
    if image_url then article.image = image_url end
    local cat = first_category(meta)
    if cat then article.articleSection = cat end
    local kws = keywords_list(meta)
    if kws then article.keywords = kws end
    article.isPartOf = { ["@id"] = BLOG_ID }
    article.publisher = { ["@type"] = "Person", name = "Carlos Trujillo" }
    article.mainEntityOfPage = url
    table.insert(graph, article)
    table.insert(graph, blog_node)
    table.insert(graph, {
      ["@type"] = "BreadcrumbList",
      itemListElement = {
        { ["@type"] = "ListItem", position = 1, name = L.home, item = SITE },
        { ["@type"] = "ListItem", position = 2, name = L.articles,
          item = SITE .. PREFIX .. "articles.html" },
        { ["@type"] = "ListItem", position = 3, name = title, item = url }
      }
    })
  end

  if #graph == 0 then return doc end

  local payload = { ["@context"] = "https://schema.org", ["@graph"] = graph }
  local ok, json_str = pcall(pandoc.json.encode, payload)
  if not ok then return doc end
  local script = '<script type="application/ld+json">\n' .. json_str .. '\n</script>'
  table.insert(doc.blocks, pandoc.RawBlock("html", script))
  return doc
end