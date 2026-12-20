const form = document.getElementById("prediction-form");
const submitButton = form.querySelector("button");
const emptyResult = document.getElementById("empty-result");
const output = document.getElementById("prediction-output");

async function loadStats() {
  try {
    const response = await fetch("/api/stats");
    const data = await response.json();
    document.getElementById("mae").textContent = data.metrics.mae ?? "—";
    document.getElementById("r2").textContent = data.metrics.r2 ?? "—";
    document.getElementById("samples").textContent = data.metrics.training_rows ?? "—";
  } catch {
    document.querySelector(".top-right").innerHTML = "● API unavailable";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submitButton.disabled = true;
  submitButton.querySelector("span").textContent = "Predicting...";
  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());
  Object.keys(payload).forEach(key => payload[key] = Number(payload[key]));

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed.");

    emptyResult.classList.add("hidden");
    output.classList.remove("hidden");
    document.getElementById("score").textContent = result.predicted_score;
    document.getElementById("category").textContent = result.category;
    document.getElementById("advice").textContent = result.advice;
    document.getElementById("disclaimer").textContent = result.disclaimer;
    document.getElementById("progress-fill").style.width = `${result.predicted_score}%`;
  } catch (error) {
    alert(error.message);
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector("span").textContent = "Generate prediction";
  }
});

loadStats();
