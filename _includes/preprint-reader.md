```{=html}
<link rel="stylesheet" href="/vendor/pdfjs/legacy/web/pdf_viewer.css">
<script type="module" src="/js/preprint-reader.mjs"></script>
<p class="preprint-status" data-pdf-status role="status" hidden></p>
<div class="preprint-frame" data-pdf-frame hidden>
  <div class="preprint-toolbar">
    <form class="preprint-pages" data-pdf-jump data-pdf-label="goToPage" aria-label="Go to page">
      <button type="button" data-pdf-prev data-pdf-label="previousPage" aria-label="Previous page" title="Previous page">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m12 5-5 5 5 5"/></svg>
      </button>
      <input type="number" min="1" value="1" enterkeyhint="go" data-pdf-page data-pdf-label="pageNumber" aria-label="Page number">
      <span class="preprint-page-count" aria-hidden="true">/ <span data-pdf-total></span></span>
      <button type="button" data-pdf-next data-pdf-label="nextPage" aria-label="Next page" title="Next page">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m8 5 5 5-5 5"/></svg>
      </button>
    </form>
    <div class="preprint-zoom" role="group" data-pdf-label="zoom" aria-label="Zoom">
      <button type="button" data-pdf-out data-pdf-label="zoomOut" aria-label="Zoom out" title="Zoom out">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="M5 10h10"/></svg>
      </button>
      <button type="button" data-pdf-fit data-pdf-label="fitWidth" aria-label="Fit width" title="Fit width">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="M3 5v10M17 5v10M6 10h8m-6-2-2 2 2 2m4-4 2 2-2 2"/></svg>
        <span data-i18n="pdf.fitWidth">Fit width</span>
      </button>
      <button type="button" data-pdf-in data-pdf-label="zoomIn" aria-label="Zoom in" title="Zoom in">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="M5 10h10m-5-5v10"/></svg>
      </button>
    </div>
    <form class="preprint-find" data-pdf-find data-pdf-label="search" role="search" aria-label="Search the PDF">
      <input type="search" data-pdf-query data-pdf-label="findInPaper" aria-label="Find in paper" placeholder="Find in paper">
      <button type="button" data-pdf-find-prev data-pdf-label="previousMatch" aria-label="Previous match" title="Previous match">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m5 12 5-5 5 5"/></svg>
      </button>
      <button type="submit" data-pdf-find-next data-pdf-label="nextMatch" aria-label="Next match" title="Next match">
        <svg aria-hidden="true" viewBox="0 0 20 20"><path d="m5 8 5 5 5-5"/></svg>
      </button>
      <span class="preprint-matches" data-pdf-matches role="status"></span>
    </form>
  </div>
  <div class="preprint-stage">
    <div class="preprint-scroll" data-pdf-scroll data-pdf-label="pages" tabindex="0" role="region" aria-label="PDF pages">
      <div class="pdfViewer"></div>
    </div>
  </div>
</div>
```
