const form = document.querySelector("#prediction-form");
const statusBox = document.querySelector("#status");
const probabilityBox = document.querySelector("#risk-probability");
const labelBox = document.querySelector("#risk-label");
const contributorsList = document.querySelector("#contributors");
const exampleButton = document.querySelector("#load-example");

const examplePattern = {
  assumed_sleep_mean: 500,
  actigraph_sleep_mean: 420,
  waso_mean: 72,
  fragmentation_mean: 24,
  percent_sleep_mean: 84,
  assumed_sleep_std: 85,
  actigraph_sleep_std: 90,
  waso_std: 42,
  fragmentation_std: 10,
  percent_sleep_std: 8
};

function formPayload() {
  const data = new FormData(form);
  const payload = {};
  for (const [key, value] of data.entries()) {
    payload[key] = value === "" ? null : Number(value);
  }
  return payload;
}

function updateContributors(items) {
  contributorsList.innerHTML = "";
  for (const item of items || []) {
    const li = document.createElement("li");
    li.innerHTML = `<strong>${item.label}</strong>: value ${formatValue(item.input_value)}, reference median ${formatValue(item.reference_median)}, profile score ${formatValue(item.heuristic_contribution)}`;
    contributorsList.appendChild(li);
  }
}

function formatValue(value) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "missing";
  }
  return Number(value).toFixed(3).replace(/\.?0+$/, "");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  statusBox.textContent = "Running prototype prediction...";
  probabilityBox.textContent = "--";
  labelBox.textContent = "--";
  contributorsList.innerHTML = "";

  try {
    const response = await fetch("/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formPayload())
    });
    const result = await response.json();
    if (!response.ok) {
      statusBox.textContent = result.errors ? result.errors.join(" ") : "Validation failed.";
      return;
    }
    probabilityBox.textContent = `${(result.risk_probability * 100).toFixed(1)}%`;
    labelBox.textContent = result.risk_label_text;
    statusBox.textContent = result.warning;
    updateContributors(result.top_contributors);
  } catch (error) {
    statusBox.textContent = "The prototype API is not responding.";
  }
});

exampleButton.addEventListener("click", () => {
  for (const [key, value] of Object.entries(examplePattern)) {
    const input = form.elements[key];
    if (input) {
      input.value = value;
    }
  }
});

