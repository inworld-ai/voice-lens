#!/usr/bin/env node
// demo-node.js — score one audio file from the command line.
//
//   node demo-node.js [path/to/audio]      (defaults to the bundled demo.mp3)
//
// The analysis itself (AudioMetrics.analyzeExpressiveness) is pure JS and runs
// anywhere; only decoding needs help outside the browser. This demo shells out
// to ffmpeg to turn any audio format into 16 kHz mono float32 samples.

const { spawnSync } = require("child_process");
const path = require("path");
const AudioMetrics = require("./audio-metrics.js");

const file = process.argv[2] || path.join(__dirname, "demo.mp3");

// decode: any format -> raw 32-bit float PCM, mono, 16 kHz, on stdout
const ff = spawnSync("ffmpeg", [
  "-v", "error",
  "-i", file,
  "-f", "f32le", "-acodec", "pcm_f32le",
  "-ac", "1", "-ar", String(AudioMetrics.TARGET_SR),
  "pipe:1",
], { maxBuffer: 1 << 30 });

if (ff.error) {
  console.error("ffmpeg not found — install it first (e.g. `brew install ffmpeg`)");
  process.exit(1);
}
if (ff.status !== 0) {
  console.error(ff.stderr.toString().trim());
  process.exit(1);
}

const raw = ff.stdout;
const samples = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));

const r = AudioMetrics.analyzeExpressiveness(samples, AudioMetrics.TARGET_SR);

const bar = (v) => "█".repeat(Math.round(v * 20)).padEnd(20, "░");
const row = (k, v) => console.log("  " + k.padEnd(28) + v);

console.log(`\n${path.basename(file)} — ${(samples.length / AudioMetrics.TARGET_SR).toFixed(2)} s @ 16 kHz\n`);
row("arousal", `${r.arousal.toFixed(3)}  ${bar(r.arousal)}`);
row("expressiveness", `${r.expressiveness.toFixed(3)}  ${bar(r.expressiveness)}`);
console.log();
row("f0 mean ± std", `${r.f0mean.toFixed(1)} ± ${r.f0std.toFixed(1)} Hz`);
row("f0 range", `${r.f0min.toFixed(1)} – ${r.f0max.toFixed(1)} Hz`);
row("pitch dynamic quotient", r.pdq.toFixed(3));
row("pitch CV (f0cv)", r.f0cv.toFixed(3));
row("loudness (rmsMean)", r.rmsMean.toFixed(4));
row("loudness CV (intensityCV)", r.intensityCV.toFixed(3));
row("speaking rate", `${r.rate.toFixed(2)} onsets/s`);
row("voiced frames", `${r.nVoiced} / ${r.nFrames}`);
console.log();
