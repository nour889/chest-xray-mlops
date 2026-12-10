// Toutes les requêtes passent par /api : Nginx les transmet au backend
const API = "/api";
const $ = (id) => document.getElementById(id);
let selectedFile = null;

// --- État de l'API (pastille en haut à droite) ---
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`);
    const h = await r.json();
    $("health").textContent = h.model_loaded ? "API OK · modèle chargé" : "API OK · modèle absent";
    $("health").className = "pill " + (h.model_loaded ? "pill-ok" : "pill-warn");
  } catch {
    $("health").textContent = "API injoignable";
    $("health").className = "pill pill-err";
  }
}

// --- Carte « Modèle en production » ---
async function loadModelInfo() {
  try {
    const r = await fetch(`${API}/model/info`);
    if (!r.ok) throw new Error();
    const m = await r.json();
    const rec = m.metrics.recall;
    $("model-info").className = "";
    $("model-info").innerHTML = `
      <p><b>Version :</b> ${m.model_version} · <b>Commit :</b> ${m.git_commit}</p>
      <p><b>Algorithme :</b> ${m.algorithm}</p>
      <p><b>Accuracy :</b> ${m.metrics.accuracy} · <b>F1 macro :</b> ${m.metrics.f1_macro}</p>
      <p><b>Rappel :</b> COVID19 ${rec.COVID19} · NORMAL ${rec.NORMAL} · PNEUMONIA ${rec.PNEUMONIA}</p>`;
  } catch {
    $("model-info").textContent = "Informations du modèle indisponibles.";
  }
}

// --- Choix de l'image (clic ou glisser-déposer) ---
function setFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    alertResult("Veuillez choisir une image JPEG ou PNG.");
    return;
  }
  selectedFile = file;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("drop-text").hidden = true;
  $("predict").disabled = false;
}

$("file").addEventListener("change", (e) => setFile(e.target.files[0]));
const dz = $("dropzone");
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("over"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  dz.classList.remove("over");
  setFile(e.dataTransfer.files[0]);
});

// --- Envoi à l'API et affichage du résultat ---
function alertResult(msg) {
  $("result").className = "error";
  $("result").textContent = msg;
}

$("predict").addEventListener("click", async () => {
  if (!selectedFile) return;
  $("predict").disabled = true;
  $("result").className = "muted";
  $("result").textContent = "Analyse en cours…";

  const form = new FormData();
  form.append("file", selectedFile);
  try {
    const r = await fetch(`${API}/predict`, { method: "POST", body: form });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || `Erreur ${r.status}`);

    const bars = Object.entries(body.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([cls, p]) => `
        <div class="bar-row">
          <span class="bar-label">${cls}</span>
          <div class="bar"><div class="bar-fill ${cls === body.predicted_class ? "top" : ""}"
               style="width:${(p * 100).toFixed(1)}%"></div></div>
          <span class="bar-value">${(p * 100).toFixed(1)} %</span>
        </div>`).join("");

    $("result").className = "";
    $("result").innerHTML = `
      <p class="prediction">Prédiction : <b>${body.predicted_class}</b>
         (${(body.confidence * 100).toFixed(1)} %)</p>${bars}`;
  } catch (err) {
    alertResult(`Erreur : ${err.message}`);
  } finally {
    $("predict").disabled = false;
  }
});

checkHealth();
loadModelInfo();
