const ASSETS = new URL("../vendor/pdfjs/", import.meta.url).href;
const FIT_WIDTH = "page-width";

function translate(key, fallback, vars) {
  const text = window.siteI18n?.t(key, vars);
  return text && text !== key ? text : fallback;
}

function rawPdfUrl(source) {
  const url = new URL(source);
  const path = /^\/([^/]+\/[^/]+)\/blob\/(.+\/[^/]+\.pdf)$/i.exec(url.pathname);
  if (url.origin !== "https://github.com" || url.username || url.password || !path) {
    throw new Error("Expected a GitHub PDF source link.");
  }
  return `https://raw.githubusercontent.com/${path[1]}/${path[2]}`;
}

function bindNavigation(select, viewer, linkService, eventBus, signal) {
  const previous = select("prev");
  const next = select("next");
  const input = select("page");
  const scroll = select("scroll");
  const count = viewer.pagesCount;
  const listeners = { signal };

  input.max = count;
  select("total").textContent = count;

  function updatePage(page) {
    input.value = page;
    previous.disabled = page === 1;
    next.disabled = page === count;
  }

  eventBus.on("pagechanging", ({ pageNumber }) => updatePage(pageNumber), listeners);

  function jumpTo(page, remember = false) {
    if (!Number.isInteger(page) || page < 1 || page > count) {
      updatePage(viewer.currentPageNumber);
      return;
    }
    const hash = `#page=${page}`;
    if (remember && page !== viewer.currentPageNumber) {
      if (!location.hash || /^#page=\d+$/.test(location.hash)) {
        history.replaceState(history.state, "", `#page=${viewer.currentPageNumber}`);
      }
      history.pushState(history.state, "", hash);
    } else if (location.hash !== hash) {
      history.replaceState(history.state, "", hash);
    }
    linkService.goToPage(page);
    updatePage(page);
  }

  function followHash() {
    const hash = location.hash;
    const match = /^#page=(\d+)$/.exec(hash);
    if (match || !hash) {
      const page = match ? Math.min(count, Math.max(1, Number(match[1]))) : 1;
      linkService.goToPage(page);
    }
  }

  // Only typed jumps add entries. Leafing through the paper never fills the Back stack.
  previous.addEventListener("click", () => jumpTo(viewer.currentPageNumber - 1), listeners);
  next.addEventListener("click", () => jumpTo(viewer.currentPageNumber + 1), listeners);
  select("jump").addEventListener("submit", event => {
    event.preventDefault();
    jumpTo(input.valueAsNumber, true);
  }, listeners);
  window.addEventListener("hashchange", followHash, listeners);

  const fit = () => { viewer.currentScaleValue = FIT_WIDTH; };
  select("out").addEventListener("click", () => viewer.decreaseScale(), listeners);
  select("in").addEventListener("click", () => viewer.increaseScale(), listeners);
  select("fit").addEventListener("click", fit, listeners);

  fit();
  followHash();
  updatePage(viewer.currentPageNumber);

  let width = scroll.clientWidth;
  const resize = new ResizeObserver(() => {
    const newWidth = scroll.clientWidth;
    if (newWidth === width) return;
    width = newWidth;
    if (width > 0 && viewer.currentScaleValue === FIT_WIDTH) fit();
  });
  resize.observe(scroll);
  signal.addEventListener("abort", () => resize.disconnect(), { once: true });
}

function bindSearch(select, eventBus, findController, FindState, signal) {
  const form = select("find");
  const input = select("query");
  const previous = select("find-prev");
  const next = select("find-next");
  const matches = select("matches");
  const listeners = { signal };
  let submitted = "";

  function clearSearch() {
    if (submitted) {
      submitted = "";
      eventBus.dispatch("findbarclose", { source: form });
    }
    matches.textContent = "";
  }

  function find(findPrevious) {
    const query = input.value.trim();
    if (!query) {
      clearSearch();
      return;
    }
    const type = query === submitted ? "again" : "";
    submitted = query;
    eventBus.dispatch("find", {
      source: form,
      type,
      query,
      caseSensitive: false,
      entireWord: false,
      highlightAll: true,
      findPrevious,
      matchDiacritics: false,
    });
  }

  function updateMatches({ current, total }) {
    if (!submitted || submitted !== findController.state?.query || !total) return;
    matches.textContent = translate("pdf.matches", `${current} of ${total} matches`, { current, total });
  }

  eventBus.on("updatefindmatchescount", ({ matchesCount }) => updateMatches(matchesCount), listeners);
  eventBus.on("updatefindcontrolstate", ({ matchesCount, rawQuery, state }) => {
    if (!submitted || rawQuery !== submitted) return;
    if (state === FindState.NOT_FOUND) {
      matches.textContent = translate("pdf.noMatches", "No matches");
    } else if (state === FindState.PENDING) {
      matches.textContent = "";
    } else {
      updateMatches(matchesCount);
    }
  }, listeners);

  input.addEventListener("input", () => {
    if (input.value.trim() !== submitted) clearSearch();
  }, listeners);
  previous.addEventListener("click", () => find(true), listeners);
  if (next.type !== "submit") next.addEventListener("click", () => find(false), listeners);
  form.addEventListener("submit", event => {
    event.preventDefault();
    find(false);
  }, listeners);
}

async function initReader(root) {
  const select = name => root.querySelector(`[data-pdf-${name}]`);
  const status = select("status");
  const frame = select("frame");
  const download = select("download");
  const lifecycle = new AbortController();
  const { signal } = lifecycle;
  let loadingTask, viewer;

  status.hidden = false;
  status.textContent = translate("pdf.loading", "Loading PDF…");

  try {
    for (const element of root.querySelectorAll("[data-pdf-label]")) {
      const label = translate(`pdf.${element.dataset.pdfLabel}`, element.getAttribute("aria-label"));
      if (!label) continue;
      element.setAttribute("aria-label", label);
      if (element.hasAttribute("title")) element.setAttribute("title", label);
      if (element.hasAttribute("placeholder")) element.setAttribute("placeholder", label);
    }

    const source = root.querySelector("a[data-pdf-source], a.preprint-source");
    const url = rawPdfUrl(source?.href);
    source.target = "_blank";
    source.relList.add("noopener", "noreferrer");

    // The viewer bundle reads globalThis.pdfjsLib, set by the core bundle.
    const pdfjs = await import(`${ASSETS}legacy/build/pdf.min.mjs`);
    pdfjs.GlobalWorkerOptions.workerSrc = `${ASSETS}legacy/build/pdf.worker.min.mjs`;
    loadingTask = pdfjs.getDocument({
      url,
      docBaseUrl: url,
      cMapUrl: `${ASSETS}cmaps/`,
      standardFontDataUrl: `${ASSETS}standard_fonts/`,
      iccUrl: `${ASSETS}iccs/`,
      wasmUrl: `${ASSETS}wasm/`,
      enableXfa: false,
    });
    let announced = 0;
    loadingTask.onProgress = ({ loaded, total }) => {
      if (!(total > 0)) return;
      const percent = Math.min(100, Math.floor(loaded / total * 4) * 25);
      if (percent <= announced) return;
      announced = percent;
      status.textContent = translate("pdf.loadingProgress", `Loading PDF… ${percent}%`, { percent });
    };
    const [{ EventBus, FindState, LinkTarget, PDFFindController, PDFLinkService, PDFViewer }, pdf] =
      await Promise.all([import(`${ASSETS}legacy/web/pdf_viewer.mjs`), loadingTask.promise]);

    const eventBus = new EventBus();
    const linkService = new PDFLinkService({
      eventBus,
      externalLinkTarget: LinkTarget.BLANK,
      externalLinkRel: "noopener noreferrer",
      ignoreDestinationZoom: true,
    });
    const findController = new PDFFindController({ eventBus, linkService });
    const scroll = select("scroll");
    const pages = scroll.querySelector(".pdfViewer");
    viewer = new PDFViewer({
      container: scroll,
      viewer: pages,
      eventBus,
      linkService,
      findController,
      imageResourcesPath: `${ASSETS}legacy/web/images/`,
      annotationMode: pdfjs.AnnotationMode.ENABLE,
      annotationEditorMode: pdfjs.AnnotationEditorType.DISABLE,
      abortSignal: signal,
    });
    linkService.setViewer(viewer);

    const pagesReady = new Promise(resolve => {
      eventBus.on("pagesinit", resolve, { once: true, signal });
    });
    linkService.setDocument(pdf);
    viewer.setDocument(pdf);
    await Promise.race([pagesReady, viewer.pagesPromise]);
    const title = root.closest("main")?.querySelector(".quarto-title .title [lang]");
    if (title && !pages.lang) pages.lang = title.lang;

    let rendered = false;
    let failedPages;
    function updateRenderStatus() {
      if (!rendered) return;
      if (failedPages?.has(viewer.currentPageNumber)) {
        status.hidden = false;
        status.textContent = translate("pdf.renderError", "This page could not be displayed. Open the PDF on GitHub.");
      } else if (!status.hidden) {
        status.hidden = true;
        status.textContent = "";
      }
    }
    eventBus.on("pagechanging", updateRenderStatus, { signal });
    eventBus.on("pagerendered", ({ cssTransform, isDetailView, error, pageNumber }) => {
      if (cssTransform || isDetailView) return;
      if (error) {
        (failedPages ??= new Set()).add(pageNumber);
      } else {
        failedPages?.delete(pageNumber);
      }
      rendered = true;
      updateRenderStatus();
    }, { signal });

    frame.hidden = false;
    bindNavigation(select, viewer, linkService, eventBus, signal);
    bindSearch(select, eventBus, findController, FindState, signal);

    download.href = url;
    download.download = "";
    download.target = "_blank";
    download.rel = "noopener noreferrer";
    download.hidden = false;
  } catch (error) {
    frame.hidden = true;
    status.hidden = false;
    status.textContent = translate("pdf.error", "The PDF could not load here. Open it on GitHub.");
    lifecycle.abort();
    viewer?.setDocument(null);
    console.error("Could not load the preprint reader.", error);
    await loadingTask?.destroy().catch(reason => console.error("Could not release the PDF.", reason));
  }
}

const reader = document.querySelector("[data-pdf-reader]");
if (reader) void initReader(reader);
