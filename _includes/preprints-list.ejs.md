```{=html}
<ul class="preprints-list quarto-listing-preprints">
<% for (const paper of items) { %>
  <li>
    <a class="preprint-entry" href="<%= paper.path %>">
      <svg class="preprint-entry-icon" aria-hidden="true" viewBox="0 0 32 40" fill="none" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round">
        <path d="M5 2h15l7 7v29H5zM20 2v7h7M10 15h12m-12 5h12m-12 5h12m-12 5h7"/>
      </svg>
      <span>
        <span class="preprint-entry-title" lang="<%= paper['manuscript-language'] %>"><%= paper.title %></span>
        <span class="preprint-entry-authors"><%= paper.author %></span>
      </span>
      <svg class="preprint-entry-arrow" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
        <path d="M5 12h14m-6-6 6 6-6 6"/>
      </svg>
    </a>
  </li>
<% } %>
</ul>
```
