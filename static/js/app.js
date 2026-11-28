document.addEventListener("DOMContentLoaded", () => {
  const { optimalThreshold, sampleCases, featureStats } = window.APP_CONFIG;

  // Tab switching
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      tabPanels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Sync range sliders and number inputs
  document.querySelectorAll(".feature-range").forEach((range) => {
    const numInput = document.getElementById(range.dataset.target);
    range.addEventListener("input", () => {
      numInput.value = range.value;
    });
    numInput.addEventListener("input", () => {
      range.value = numInput.value;
    });
  });

  // Threshold slider sync
  const thresholdSlider = document.getElementById("threshold-slider");
  const thresholdDisplay = document.getElementById("threshold-display");
  const restoreThresholdBtn = document.getElementById("restore-threshold-btn");

  const updateThresholdUI = (val) => {
    const num = parseFloat(val);
    thresholdDisplay.textContent = num.toFixed(2);
    document.getElementById("result-threshold-tag").textContent = `Threshold: ${num.toFixed(2)}`;
    document.getElementById("cutoff-text").textContent = `${(num * 100).toFixed(1)}%`;
    document.getElementById("prob-threshold-marker").style.left = `${num * 100}%`;
  };

  thresholdSlider.addEventListener("input", (e) => {
    updateThresholdUI(e.target.value);
  });

  thresholdSlider.addEventListener("change", () => {
    runPrediction();
  });

  restoreThresholdBtn.addEventListener("click", () => {
    thresholdSlider.value = optimalThreshold;
    updateThresholdUI(optimalThreshold);
    runPrediction();
  });

  // Preset buttons
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.dataset.group;
      const idx = parseInt(btn.dataset.index, 10);
      const sample = sampleCases[group][idx];
      if (!sample) return;

      Object.entries(sample.features).forEach(([feat, val]) => {
        const numInput = document.getElementById(`input-${feat}`);
        if (numInput) {
          numInput.value = val;
          const range = document.querySelector(`.feature-range[data-target="input-${feat}"]`);
          if (range) range.value = val;
        }
      });
      runPrediction();
    });
  });

  // Reset to median
  document.getElementById("reset-btn").addEventListener("click", () => {
    Object.entries(featureStats).forEach(([feat, st]) => {
      const numInput = document.getElementById(`input-${feat}`);
      if (numInput) {
        numInput.value = st.median;
        const range = document.querySelector(`.feature-range[data-target="input-${feat}"]`);
        if (range) range.value = st.median;
      }
    });
    runPrediction();
  });

  // Form submit
  const form = document.getElementById("predict-form");
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  async function runPrediction() {
    const features = {};
    document.querySelectorAll(".feature-num").forEach((input) => {
      features[input.name] = parseFloat(input.value);
    });

    const threshold = parseFloat(thresholdSlider.value);

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features, threshold }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        alert(data.error || "Prediction error");
        return;
      }
      renderResult(data);
    } catch (err) {
      console.error(err);
      alert("Failed to connect to diagnostic API.");
    }
  }

  function renderResult(data) {
    const banner = document.getElementById("diagnosis-banner");
    const diagValue = document.getElementById("diagnosis-value");
    const riskTier = document.getElementById("risk-tier");

    banner.classList.remove("benign", "malignant");
    banner.classList.add(data.is_malignant ? "malignant" : "benign");
    diagValue.textContent = data.diagnosis;
    riskTier.textContent = data.risk_tier;

    const maligPct = (data.malignancy_probability * 100).toFixed(1);
    const benignPct = (data.benign_probability * 100).toFixed(1);
    document.getElementById("malig-prob-text").textContent = `${maligPct}%`;
    document.getElementById("benign-prob-text").textContent = `${benignPct}%`;
    document.getElementById("malig-prob-bar").style.width = `${maligPct}%`;

    updateThresholdUI(data.threshold_used);

    const tbody = document.querySelector("#breakdown-table tbody");
    tbody.innerHTML = data.biomarker_breakdown
      .map((item) => {
        const tagClass = item.leaning === "Malignant-leaning" ? "tag-malig" : "tag-benign";
        return `
          <tr>
            <td class="mono">${item.feature}</td>
            <td class="mono">${item.value}</td>
            <td class="mono">${(item.gini_importance * 100).toFixed(1)}%</td>
            <td class="mono muted">${item.benign_mean}</td>
            <td class="mono muted">${item.malignant_mean}</td>
            <td><span class="${tagClass}">${item.leaning}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  // Run initial prediction on load
  runPrediction();
});
