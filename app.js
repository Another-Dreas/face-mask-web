import { FaceDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const UKURAN = 160;
const MARGIN = 0.10;
const AMBANG = 0.60;

const LABEL = {
  masked_face: "Bermasker benar",
  incorrectly_masked_face: "Masker tidak benar",
  unmasked_face: "Tidak bermasker",
};

const WARNA = {
  masked_face: "#22c55e",
  incorrectly_masked_face: "#f59e0b",
  unmasked_face: "#ef4444",
};
const WARNA_TIDAK_PASTI = "#94a3b8";

const video = document.getElementById("video");
const kanvas = document.getElementById("kanvas");
const ctx = kanvas.getContext("2d");
const layarAwal = document.getElementById("layar-awal");
const tombolMulai = document.getElementById("tombol-mulai");
const tombolHenti = document.getElementById("tombol-henti");
const statusTeks = document.getElementById("status");
const jumlahWajah = document.getElementById("jumlah-wajah");

const kanvasPotong = document.createElement("canvas");
kanvasPotong.width = UKURAN;
kanvasPotong.height = UKURAN;
const ctxPotong = kanvasPotong.getContext("2d");

let model = null;
let kelas = null;
let detektor = null;
let aliran = null;
let idAnimasi = null;
let berjalan = false;
let jumlahFrame = 0;
let waktuFps = performance.now();

function setStatus(teks) {
  statusTeks.textContent = teks;
}

async function mulaiKamera() {
  aliran = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = aliran;
  await new Promise((selesai) => {
    video.onloadedmetadata = selesai;
  });
  await video.play();
  kanvas.width = video.videoWidth;
  kanvas.height = video.videoHeight;
}

async function muatModel() {
  if (model) return;
  model = await tf.loadGraphModel("model/model.json");
  kelas = await (await fetch("model/class_names.json")).json();
}

async function muatDetektor() {
  if (detektor) return;
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  detektor = await FaceDetector.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    },
    runningMode: "VIDEO",
    minDetectionConfidence: 0.5,
  });
}

function hentikanKamera() {
  berjalan = false;
  cancelAnimationFrame(idAnimasi);
  if (aliran) {
    aliran.getTracks().forEach((track) => track.stop());
  }
  aliran = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, kanvas.width, kanvas.height);
  layarAwal.classList.remove("tersembunyi");
  jumlahWajah.textContent = "0 wajah";
  tombolHenti.disabled = true;
  tombolMulai.disabled = false;
  setStatus("Dihentikan");
}

function hitungPotong(b) {
  const sisi = Math.max(b.width, b.height) * (1 + MARGIN);
  const cx = b.originX + b.width / 2;
  const cy = b.originY + b.height / 2;
  const x = Math.max(0, Math.round(cx - sisi / 2));
  const y = Math.max(0, Math.round(cy - sisi / 2));
  const s = Math.round(Math.min(sisi, video.videoWidth - x, video.videoHeight - y));
  return s > 0 ? { x, y, s } : null;
}

function klasifikasi() {
  const peluang = tf.tidy(() => {
    const gambar = tf.browser.fromPixels(kanvasPotong).toFloat();
    const normal = gambar.div(127.5).sub(1).expandDims(0);
    const keluaran = model.predict(normal);
    return keluaran instanceof tf.Tensor ? keluaran : Object.values(keluaran)[0];
  });
  const data = peluang.dataSync();
  peluang.dispose();

  let idx = 0;
  for (let i = 1; i < data.length; i++) {
    if (data[i] > data[idx]) idx = i;
  }
  return { nama: kelas[idx], skor: data[idx] };
}

function gambarKotak(b, nama, skor) {
  const yakin = skor >= AMBANG;
  const warna = yakin ? WARNA[nama] : WARNA_TIDAK_PASTI;
  const teks = yakin ? `${LABEL[nama]} ${Math.round(skor * 100)}%` : "Tidak pasti";

  ctx.lineWidth = Math.max(3, kanvas.width / 200);
  ctx.strokeStyle = warna;
  ctx.strokeRect(b.originX, b.originY, b.width, b.height);

  const ukuranFont = Math.max(16, kanvas.width / 40);
  const tinggiLabel = ukuranFont + 10;
  ctx.font = `600 ${ukuranFont}px sans-serif`;
  const lebarLabel = ctx.measureText(teks).width + 16;
  const atas = b.originY - tinggiLabel - 4;
  const y = atas > 0 ? atas : b.originY + b.height + 4;

  ctx.fillStyle = warna;
  ctx.fillRect(b.originX, y, lebarLabel, tinggiLabel);
  ctx.fillStyle = "#0b1a33";
  ctx.textBaseline = "top";
  ctx.fillText(teks, b.originX + 8, y + 5);
}

function deteksiFrame() {
  if (video.readyState < 2) return;

  const hasil = detektor.detectForVideo(video, performance.now());
  ctx.clearRect(0, 0, kanvas.width, kanvas.height);
  jumlahWajah.textContent = `${hasil.detections.length} wajah`;

  for (const deteksi of hasil.detections) {
    const b = deteksi.boundingBox;
    const potong = hitungPotong(b);
    if (!potong) continue;

    ctxPotong.drawImage(video, potong.x, potong.y, potong.s, potong.s, 0, 0, UKURAN, UKURAN);
    const { nama, skor } = klasifikasi();
    gambarKotak(b, nama, skor);
  }
}

function hitungFps() {
  jumlahFrame++;
  const sekarang = performance.now();
  if (sekarang - waktuFps >= 1000) {
    setStatus(`Mendeteksi • ${jumlahFrame} FPS`);
    jumlahFrame = 0;
    waktuFps = sekarang;
  }
}

function loop() {
  if (!berjalan) return;
  deteksiFrame();
  hitungFps();
  idAnimasi = requestAnimationFrame(loop);
}

tombolMulai.addEventListener("click", async () => {
  tombolMulai.disabled = true;
  try {
    await mulaiKamera();
    layarAwal.classList.add("tersembunyi");

    setStatus("Memuat model...");
    await muatModel();
    await muatDetektor();

    berjalan = true;
    tombolHenti.disabled = false;
    setStatus("Mendeteksi");
    loop();
  } catch (e) {
    console.error(e);
    hentikanKamera();
    setStatus(
      e.name === "NotAllowedError"
        ? "Izin kamera ditolak. Izinkan kamera di pengaturan browser."
        : "Gagal: " + e.message
    );
    tombolMulai.disabled = false;
  }
});

tombolHenti.addEventListener("click", hentikanKamera);