const form = document.querySelector("#estimate-form");
const citySelect = document.querySelector("#city-select");
const zipSelect = document.querySelector("#zip-select");
const button = document.querySelector("#submit-button");
const errorBox = document.querySelector("#form-error");
const apiStatus = document.querySelector("#api-status");

async function loadOptions() {
  const [optionsResponse, modelResponse] = await Promise.all([
    fetch("/api/options"),
    fetch("/api/model-info"),
  ]);
  if (!optionsResponse.ok || !modelResponse.ok) throw new Error("The model details could not be loaded.");
  const [options, modelInfo] = await Promise.all([optionsResponse.json(), modelResponse.json()]);

  citySelect.replaceChildren(...options.cities.map((city) => new Option(city, city)));
  zipSelect.replaceChildren(...options.statezips.map((zip) => new Option(zip, zip)));
  citySelect.value = options.cities.includes("Seattle") ? "Seattle" : options.cities[0];
  zipSelect.value = options.statezips.includes("WA 98103") ? "WA 98103" : options.statezips[0];
  const r2 = modelInfo.holdout_metrics?.test_r2;
  document.querySelector("#holdout-r2").textContent = Number.isFinite(r2) ? r2.toFixed(3) : "unavailable";
  apiStatus.textContent = "API ready";
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

loadOptions().catch((error) => {
  apiStatus.textContent = "API unavailable";
  citySelect.replaceChildren(new Option("Options unavailable", ""));
  zipSelect.replaceChildren(new Option("Options unavailable", ""));
  showError(error.message);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
