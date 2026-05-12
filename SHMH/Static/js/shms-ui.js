/**
 * SHMS — light UI helpers: loading overlay and optional client-side hints.
 * Keeps behavior simple for coursework projects.
 */
(function () {
  "use strict";

  function showLoading() {
    var el = document.getElementById("shms-loading-overlay");
    if (el) el.classList.add("is-visible");
  }

  document.querySelectorAll("form.shms-loading-form").forEach(function (form) {
    form.addEventListener("submit", function () {
      if (form.checkValidity()) showLoading();
    });
  });

  window.SHMS = window.SHMS || {};
  window.SHMS.showLoading = showLoading;
})();
