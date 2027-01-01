// The microphone and the spoken answer, shared by the Live translation and Talk pages.
const MIC = `registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(640); this.n = 0; }
  process([input]) {
    const x = input[0];
    if (x) for (const v of x) { this.b[this.n++] = v; if (this.n === 640) { this.port.postMessage(this.b.slice()); this.n = 0; } }
    return true;
  }
});`;
const names = new Intl.DisplayNames(["en"], { type: "language" });
const languageName = c => { try { return names.of(c) } catch { return c } };

const voice = {
  mic: null, ear: null, out: null, playAt: 0, playing: new Set(),

  /** Asks for the microphone. Returns a message if there is none. Call it from a click, so that sound may be played. */
  async open() {
    this.out ??= new AudioContext(); this.out.resume();
    try {
      this.mic = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (e) {
      return e.name === "NotAllowedError" ? "Allow the microphone for this page, then press Start again." : "No microphone was found. Connect one, then press Start again.";
    }
  },

  /** Sends the microphone to ws as 16 kHz f32le, 40 ms at a time. */
  async listen(ws, bar) {
    this.ear = new AudioContext({ sampleRate: 16000 });
    const url = URL.createObjectURL(new Blob([MIC], { type: "text/javascript" }));
    await this.ear.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    const node = new AudioWorkletNode(this.ear, "mic", { numberOfOutputs: 0 });
    node.port.onmessage = ({ data: x }) => {
      if (ws.readyState === 1 && this.mic) ws.send(x);
      bar.style.width = Math.min(100, 300 * Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length)) + "%";
    };
    this.ear.createMediaStreamSource(this.mic).connect(node);
  },

  mute() { this.mic?.getTracks().forEach(t => t.stop()); this.mic = null; },
  close() { this.mute(); this.ear?.close(); this.ear = null; },

  /** 16-bit mono at 24 kHz, after what is already playing. */
  play(buf) {
    const pcm = new Int16Array(buf), b = this.out.createBuffer(1, pcm.length, 24000), d = b.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) d[i] = pcm[i] / 32768;
    const s = this.out.createBufferSource(); s.buffer = b; s.connect(this.out.destination);
    this.playing.add(s); s.onended = () => this.playing.delete(s);
    this.playAt = Math.max(this.playAt, this.out.currentTime + 0.03); s.start(this.playAt); this.playAt += b.duration;
  },
  hush() { for (const s of this.playing) s.stop(); this.playing.clear(); this.playAt = 0; },
};

/** Fills the "You speak" and language menus from /api/options. */
function languageMenus(opts, source, target) {
  const src = opts.asr.flatMap(m => m.langs.map(l => [m.model + "|" + l, languageName(l)])).sort((a, b) => a[1].localeCompare(b[1]));
  source.append(...src.map(([v, t]) => new Option(t, v)));
  target.append(...opts.offline.libra.langs.map(l => new Option(opts.targets[l] || languageName(l), l)));
}
