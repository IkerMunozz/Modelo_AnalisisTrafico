let idx = 0;

const JSON_FILE = "../backend/results/complete.json";

async function loadFrame() {
  const res = await fetch(JSON_FILE);
  const data = await res.json();

  const scene = data.results[idx];

  document.getElementById("total").innerText = scene.metrics.total_vehicles;
  document.getElementById("density").innerText = scene.metrics.density;
  document.getElementById("occupancy").innerText = scene.metrics["occupancy_%"];
  document.getElementById("risk").innerText = scene.metrics.risk_level;

  const countsEl = document.getElementById("counts");
  countsEl.innerHTML = "";
  for (const [k, v] of Object.entries(scene.metrics.counts)) {
    countsEl.innerHTML += `<li>${k}: ${v}</li>`;
  }

  const risksEl = document.getElementById("risks");
  risksEl.innerHTML = "";
  scene.metrics.risks.forEach(r => {
    risksEl.innerHTML += `<li>⚠️ ${r}</li>`;
  });

  const riskEl = document.getElementById("risk");
  riskEl.className = "";

  if (scene.metrics.risk_level === "ALTO") {
    riskEl.classList.add("risk-high");
  } else if (scene.metrics.risk_level === "MEDIO") {
    riskEl.classList.add("risk-medium");
  } else {
    riskEl.classList.add("risk-low");
  }

  // Siguiente escena
  idx = (idx + 1) % data.results.length;
}

setInterval(loadFrame, 2000);
loadFrame();


