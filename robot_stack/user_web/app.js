async function api(path, body, contentType = 'application/json') {
  const options = body === undefined ? {} : {
    method: 'POST',
    headers: { 'Content-Type': contentType },
    body: contentType === 'application/json' ? JSON.stringify(body) : body,
  };
  const response = await fetch(path, options);
  if (response.status === 401) window.location.reload();
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '서버와 연결하지 못했어요.');
  return data;
}

const requestForm = document.querySelector('#request-form');
if (requestForm) startConsole();

const deliveryForm = document.querySelector('#delivery-form');
if (deliveryForm) startDelivery();

function startDelivery() {
  const prepare = document.querySelector('#delivery-prepare');
  const confirm = document.querySelector('#delivery-confirm');
  const destination = document.querySelector('#destination');
  const start = document.querySelector('#delivery-start');
  const status = document.querySelector('#delivery-status');
  const prepared = ['ready', 'loaded', 'starting', 'running', 'done'];
  const handedOver = ['loaded', 'starting', 'running', 'done'];
  const canPrepare = ['idle', 'failed', 'stopped', 'done'];
  let current = null;
  let posting = false;
  let revision = 0;
  let error = '';

  function render() {
    const state = current?.state;
    const blocked = !current || posting || current.busy;
    prepare.disabled = blocked || !canPrepare.includes(state);
    confirm.disabled = blocked || state !== 'ready';
    start.disabled = blocked || state !== 'loaded' || !destination.value.trim();
    destination.readOnly = ['starting', 'running', 'done'].includes(state);
    prepare.textContent = state === 'done' ? '새 배달 준비' : prepared.includes(state) ? '배달 모드 켜짐' : '배달 모드 켜기';
    confirm.textContent = handedOver.includes(state) ? '물건 전달 완료' : '물건 전달 확인';
    status.textContent = error || current?.message || (current?.busy ? '이미 로봇이 작업 중이에요.' : '');
    status.dataset.tone = error || state === 'failed' ? 'error' : state === 'done' ? 'success' : '';
  }

  async function refresh() {
    const version = revision;
    if (!posting) {
      try {
        const data = await api('/api/delivery');
        if (version === revision && !posting) {
          if (!current && data.destination) destination.value = data.destination;
          if (data.state !== current?.state || error === '서버 연결을 확인해 주세요.') error = '';
          current = data;
          render();
        }
      } catch (failure) {
        if (version === revision) {
          error = '서버 연결을 확인해 주세요.';
          render();
        }
      }
    }
    window.setTimeout(refresh, 850);
  }

  async function act(action, fields = {}) {
    if (posting) return;
    ++revision;
    posting = true;
    error = '';
    render();
    try {
      const wasDone = current?.state === 'done';
      current = await api('/api/delivery', { action, ...fields });
      if (action === 'prepare' && wasDone) destination.value = '';
    } catch (failure) {
      error = failure.message;
    } finally {
      posting = false;
      render();
    }
  }

  prepare.addEventListener('click', () => act('prepare'));
  confirm.addEventListener('click', () => act('confirm'));
  destination.addEventListener('input', render);
  deliveryForm.addEventListener('submit', (event) => {
    event.preventDefault();
    if (!start.disabled) act('start', { destination: destination.value.trim() });
  });
  refresh();
}

function startConsole() {
  const input = document.querySelector('#request');
  const send = document.querySelector('#send');
  const voice = document.querySelector('#voice');
  const collect = document.querySelector('#collect');
  const collectionDialog = document.querySelector('#collection-dialog');
  const collectionConfirm = document.querySelector('#collection-confirm');
  const stop = document.querySelector('#stop');
  const heardRequest = document.querySelector('#heard-request');
  const heard = document.querySelector('#heard');
  const feedback = document.querySelector('#feedback');
  const status = document.querySelector('#status');
  let recorder = null;
  let openingMic = false;
  let posting = false;
  let revision = 0;
  let localError = '';
  let current = { state: 'idle', busy: false };

  function render() {
    const pending = ['receiving', 'starting', 'stopping'].includes(current.state);
    const recording = recorder !== null;
    const message = localError || (recording ? '듣고 있어요. 다 말하면 마이크를 다시 누르세요.' : current.notice || current.message || '');
    heardRequest.hidden = !current.text;
    heard.textContent = current.text || '';
    status.textContent = message;
    stop.hidden = !(current.busy || pending);
    stop.disabled = current.state === 'stopping';
    feedback.hidden = !message && heardRequest.hidden && stop.hidden;
    feedback.dataset.tone = localError || current.state === 'failed' ? 'error' : 'default';
    collect.disabled = current.busy || pending || posting || recording || openingMic;
    collectionConfirm.disabled = collect.disabled;
    voice.disabled = pending || posting || openingMic;
    voice.setAttribute('aria-pressed', String(recording));
    voice.setAttribute('aria-label', recording ? '녹음 끝내고 보내기' : '음성으로 부탁하기');
    send.disabled = posting || recording || openingMic || !input.value.trim();
  }

  async function refresh() {
    const version = revision;
    if (!posting) {
      try {
        const data = await api('/api/request');
        if (version === revision && !posting) {
          const stateChanged = data.state !== current.state || data.text !== current.text || data.message !== current.message;
          if (stateChanged) localError = '';
          current = data;
          render();
        }
      } catch (failure) {
        if (version === revision) {
          localError = '서버 연결을 확인해 주세요.';
          render();
        }
      }
    }
    window.setTimeout(refresh, 850);
  }

  async function submit(path, body, contentType) {
    const version = ++revision;
    localError = '';
    posting = true;
    render();
    try {
      const data = await api(path, body, contentType);
      if (version !== revision) return false;
      current = data;
      if (data.notice) localError = data.notice;
      return !data.notice;
    } catch (failure) {
      if (version === revision) localError = failure.message;
      return false;
    } finally {
      if (version === revision) {
        posting = false;
        render();
      }
    }
  }

  input.addEventListener('input', render);
  requestForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (text && await submit('/api/text', { text }) && input.value.trim() === text) {
      input.value = '';
      render();
    }
  });
  collect.addEventListener('click', () => collectionDialog.showModal());
  collectionDialog.addEventListener('submit', (event) => {
    if (event.submitter !== collectionConfirm) return;
    event.preventDefault();
    if (!collectionDialog.open || collectionConfirm.disabled) return;
    collectionDialog.close();
    submit('/api/collection', {});
  });
  stop.addEventListener('click', () => {
    if (recorder) {
      const audio = recorder;
      recorder = null;
      audio.close();
    }
    submit('/api/cancel', {});
  });

  async function finishRecording() {
    if (!recorder) return;
    const audio = recorder;
    recorder = null;
    const pcm = audio.pcm();
    await audio.close();
    if (pcm.byteLength < 8000) {
      localError = '말소리를 듣지 못했어요. 다시 말해 주세요.';
      render();
      return;
    }
    await submit('/api/audio', pcm, 'application/octet-stream');
  }

  voice.addEventListener('click', async () => {
    if (recorder) return finishRecording();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      localError = '마이크는 HTTPS로 접속하면 사용할 수 있어요.';
      render();
      return;
    }
    const version = revision;
    openingMic = true;
    localError = '';
    render();
    try {
      const audio = await openMicrophone(finishRecording);
      if (revision === version) recorder = audio;
      else await audio.close();
    } catch (failure) {
      localError = failure.name === 'NotAllowedError' ? '브라우저에서 마이크 사용을 허용해 주세요.' : '마이크를 연결할 수 없어요.';
    } finally {
      openingMic = false;
      render();
    }
  });

  window.addEventListener('pagehide', () => recorder?.close());
  render();
  refresh();
}

async function openMicrophone(onLimit) {
  const Context = window.AudioContext || window.webkitAudioContext;
  const context = new Context();
  let stream;
  let timer;
  let processor;
  try {
    await context.resume();
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    const source = context.createMediaStreamSource(stream);
    await context.audioWorklet.addModule('voice-processor.js');
    processor = new AudioWorkletNode(context, 'scout-voice');
    const mute = context.createGain();
    mute.gain.value = 0;
    const chunks = [];
    processor.port.onmessage = ({ data }) => chunks.push(data);
    source.connect(processor);
    processor.connect(mute);
    mute.connect(context.destination);
    timer = window.setTimeout(onLimit, 29000);
    return {
      pcm: () => resample(chunks, context.sampleRate),
      close: async () => {
        window.clearTimeout(timer);
        processor.port.close();
        stream.getTracks().forEach((track) => track.stop());
        await context.close();
      },
    };
  } catch (failure) {
    stream?.getTracks().forEach((track) => track.stop());
    await context.close();
    throw failure;
  }
}

function resample(chunks, rate) {
  const samples = new Float32Array(chunks.reduce((size, chunk) => size + chunk.length, 0));
  let offset = 0;
  for (const chunk of chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }
  const ratio = rate / 16000;
  const count = Math.min(480000, Math.floor(samples.length / ratio));
  const pcm = new DataView(new ArrayBuffer(count * 2));
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.max(start + 1, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += samples[j];
    const sample = Math.max(-1, Math.min(1, sum / (end - start)));
    pcm.setInt16(i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return pcm.buffer;
}
