class ScoutVoiceProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Float32Array(2048);
    this.length = 0;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (let offset = 0; offset < channel.length;) {
      const count = Math.min(this.chunk.length - this.length, channel.length - offset);
      this.chunk.set(channel.subarray(offset, offset + count), this.length);
      offset += count;
      this.length += count;
      if (this.length === this.chunk.length) {
        this.port.postMessage(this.chunk, [this.chunk.buffer]);
        this.chunk = new Float32Array(2048);
        this.length = 0;
      }
    }
    return true;
  }
}

registerProcessor('scout-voice', ScoutVoiceProcessor);
