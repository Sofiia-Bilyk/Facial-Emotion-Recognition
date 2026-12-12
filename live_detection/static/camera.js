const preview = document.querySelector("#preview");
const startButton = document.querySelector("#start-camera");
const stopButton = document.querySelector("#stop-camera");
const cameraStatus = document.querySelector("#camera-status");
const expressionLabel = document.querySelector("#expression");
const bunnyArt = document.querySelector("#bunny-art");
const predictionPanel = document.querySelector("#prediction-panel");
const processingTime = document.querySelector("#processing-time");
const intervalSlider = document.querySelector("#evaluation-interval");
const intervalValue = document.querySelector("#evaluation-interval-value");

function updateIntervalLabel() {
  const seconds = Number(intervalSlider.value);
  const label = `${seconds} ${seconds === 1 ? "second" : "seconds"}`;
  intervalValue.textContent = label;
  intervalSlider.setAttribute("aria-valuetext", label);
}

intervalSlider.addEventListener("input", updateIntervalLabel);
updateIntervalLabel();

const bunnyByExpression = {
  angry:    { file: "anger.png",     background: "#fdf1d7" },
  disgust:  { file: "disgust.png",   background: "#fdf2d8" },
  fear:     { file: "fear.png",      background: "#fdefd5" },
  happy:    { file: "happiness.png", background: "#fdf2da" },
  neutral:  { file: "neutral.png",   background: "#fdf1d7" },
  sad:      { file: "sadness.png",   background: "#fdf0d4" },
  surprise: { file: "surprise.png",  background: "#fdf1d6" },
};

const snapshot = document.createElement("canvas");
const snapshotContext = snapshot.getContext("2d");

async function requestPrediction(signal) {
  snapshot.width = preview.videoWidth;
  snapshot.height = preview.videoHeight;

  const startedAt = performance.now();
  snapshotContext.drawImage(preview, 0, 0);

  const jpeg = await new Promise((resolve, reject) => {
    snapshot.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Could not encode the snapshot."));
    }, "image/jpeg", 0.85);
  });

  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "image/jpeg" },
    body: jpeg,
    signal,
  });

  if (!response.ok) {
    throw new Error(`Prediction request failed (${response.status}).`);
  }

  const { expression } = await response.json();
  return { expression, startedAt };
}

function clearBunny() {
  bunnyArt.replaceChildren();
  predictionPanel.style.removeProperty("--bunny-background");
}

async function showBunny(expression, signal) {
  const bunny = bunnyByExpression[expression];

  if (!bunny) {
    clearBunny();
    return;
  }

  const src = `/bunny/${bunny.file}`;
  if (bunnyArt.firstElementChild?.getAttribute("src") === src) return;

  const image = new Image();
  image.alt = `${expression} bunny illustration`;
  image.src = src;
  await image.decode();

  if (signal.aborted) return;

  bunnyArt.replaceChildren(image);
  predictionPanel.style.setProperty("--bunny-background", bunny.background);
}

async function showPrediction({ expression, startedAt }, signal) {
  await showBunny(expression, signal);
  if (signal.aborted) return;

  expressionLabel.textContent = expression ?? "No face detected";

  return new Promise((resolve) => {
    requestAnimationFrame(() => {
      if (!signal.aborted) {
        const elapsed = performance.now() - startedAt;
        processingTime.textContent = `${elapsed.toFixed(1)} ms`;
      }
      resolve();
    });
  });
}

let predictionController;
// Schedule from capture start; a changed slider immediately reschedules the wait.
function waitForNextPrediction(startedAt, signal) {
  return new Promise((resolve) => {
    let timer;
    function finish() {
      clearTimeout(timer);
      intervalSlider.removeEventListener("input", schedule);
      signal.removeEventListener("abort", finish);
      resolve();
    }
    function schedule() {
      clearTimeout(timer);
      const remaining = Number(intervalSlider.value) * 1000 - (performance.now() - startedAt);
      if (signal.aborted || remaining <= 0) finish();
      else timer = setTimeout(finish, remaining);
    }
    intervalSlider.addEventListener("input", schedule);
    signal.addEventListener("abort", finish, { once: true });
    schedule();
  });
}

async function runPredictions(signal) {
  while (!signal.aborted) {
    const cycleStartedAt = performance.now();
    try {
      const prediction = await requestPrediction(signal);
      if (signal.aborted) return;

      await showPrediction(prediction, signal);
    } catch (error) {
      if (signal.aborted) return;

      expressionLabel.textContent = error.message;
      clearBunny();
      processingTime.textContent = "—";
    }

    if (signal.aborted) return;
    await waitForNextPrediction(cycleStartedAt, signal);
  }
}

function stopCamera() {
  predictionController?.abort();
  predictionController = undefined;
  expressionLabel.textContent = "Waiting for camera";
  clearBunny();
  processingTime.textContent = "—";

  const stream = preview.srcObject;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    preview.srcObject = null;
  }

  startButton.disabled = false;
  stopButton.disabled = true;
  cameraStatus.textContent = "Camera is off";
}

async function startCamera() {
  startButton.disabled = true;
  cameraStatus.textContent = "Starting camera…";

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: true,
      audio: false,
    });
    preview.srcObject = stream;
    await preview.play();

    stopButton.disabled = false;
    cameraStatus.textContent = "Camera is on";
    expressionLabel.textContent = "Waiting for prediction…";
    predictionController = new AbortController();
    void runPredictions(predictionController.signal);
  } catch (error) {
    stopCamera();
    cameraStatus.textContent = `Could not start camera: ${error.message}`;
  }
}

startButton.addEventListener("click", startCamera);
stopButton.addEventListener("click", stopCamera);
