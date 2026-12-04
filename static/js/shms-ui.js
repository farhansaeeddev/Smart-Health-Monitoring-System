/**
 * SHMS — UI helpers: loading overlay, password toggle, live BMI preview, and table filter.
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

  // Password show/hide toggles on auth forms
  document.querySelectorAll("[data-pw-toggle]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var targetId = btn.getAttribute("data-pw-toggle");
      var input = document.getElementById(targetId);
      if (!input) return;
      var icon = btn.querySelector("i");
      if (input.type === "password") {
        input.type = "text";
        if (icon) icon.className = "fa-regular fa-eye-slash";
      } else {
        input.type = "password";
        if (icon) icon.className = "fa-regular fa-eye";
      }
    });
  });

  // Live BMI preview on Add/Edit record page (purely visual helper)
  var weightInput = document.getElementById("weight");
  var heightInput = document.getElementById("height_cm");
  var bmiPreview = document.getElementById("shms-bmi-preview");
  if (weightInput && heightInput && bmiPreview) {
    var updateBmiPreview = function () {
      var w = parseFloat(weightInput.value);
      var hCm = parseFloat(heightInput.value);
      if (w > 0 && hCm > 0) {
        var hM = hCm / 100.0;
        var bmi = w / (hM * hM);
        bmiPreview.textContent = bmi.toFixed(1);
      } else {
        bmiPreview.textContent = "—";
      }
    };
    weightInput.addEventListener("input", updateBmiPreview);
    heightInput.addEventListener("input", updateBmiPreview);
    updateBmiPreview();
  }

  // Client-side filter for admin user table
  var adminSearch = document.getElementById("shms-admin-search");
  if (adminSearch) {
    adminSearch.addEventListener("input", function () {
      var term = adminSearch.value.trim().toLowerCase();
      document.querySelectorAll("[data-admin-user-row]").forEach(function (row) {
        var text = row.textContent.toLowerCase();
        row.style.display = text.indexOf(term) !== -1 ? "" : "none";
      });
    });
  }

  window.SHMS = window.SHMS || {};
  window.SHMS.showLoading = showLoading;
})();
