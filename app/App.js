// v3-demo-dev
// 사용자 화면(기본): 깔끔한 채팅 UI만 보여준다.  개발자 화면: 주소 끝에 ?mode=dev
import { useState, useEffect, useRef } from "react";
import { db } from "./firebase";
import { collection, addDoc, serverTimestamp } from "firebase/firestore";

const USER_ID = "jaeyoung";

// 감정분류 + 응답 서버 (py -m uvicorn server:app --port 8000)
// OpenAI 키는 이 앱에 없다. 서버가 .env 에서만 읽는다.
const SERVER_URL = "http://127.0.0.1:8000";

// 주소 끝이 ?mode=dev 이면 개발자 화면, 그 외에는 사용자(시연) 화면
const IS_DEV = new URLSearchParams(window.location.search).get("mode") === "dev";

const SUGGESTIONS = ["요즘 많이 힘들어", "오늘 기분이 좋아", "조금 무서운 일이 있었어", "급하게 도움이 필요해"];

// ---------- 녹음 → WAV 변환 (live_test.html에서 검증한 방식) ----------
// 브라우저에서 16kHz로 줄이지 않고, 원본(48kHz) 샘플레이트 그대로 모노 16bit WAV로 만들어 서버에 보낸다.
// 16kHz 변환은 서버가 학습 때와 같은 코드로 처리한다.
function encodeWav(float32, sampleRate) {
  const buffer = new ArrayBuffer(44 + float32.length * 2);
  const view = new DataView(buffer);
  function writeStr(offset, s) {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  }
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + float32.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, float32.length * 2, true);
  let offset = 44;
  for (let i = 0; i < float32.length; i++, offset += 2) {
    let v = Math.round(float32[i] * 32768);
    v = Math.max(-32768, Math.min(32767, v));
    view.setInt16(offset, v, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

async function toWavMono(blob) {
  const arrayBuf = await blob.arrayBuffer();
  // 48kHz로 디코딩한다. 브라우저 녹음(Opus)이 48kHz라서 여기서는 샘플레이트 변환이 일어나지 않는다.
  const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000 });
  const decoded = await ctx.decodeAudioData(arrayBuf);
  await ctx.close();
  const n = decoded.length;
  const ch = decoded.numberOfChannels;
  const mono = new Float32Array(n);
  for (let c = 0; c < ch; c++) {
    const d = decoded.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += d[i] / ch; // 다채널은 평균으로 모노화
  }
  let sum = 0;
  for (let i = 0; i < n; i++) sum += mono[i] * mono[i];
  const rms = Math.sqrt(sum / Math.max(1, n));
  return { wav: encodeWav(mono, decoded.sampleRate), rms: rms, seconds: decoded.duration };
}

// ---------- 서버 호출: 한 번의 발화 = /converse 한 번 ----------
async function callConverse(text, wavBlob, history) {
  const form = new FormData();
  form.append("text", text);
  form.append("history", JSON.stringify(history));
  form.append("user_id", USER_ID);
  if (wavBlob) form.append("file", wavBlob, "utterance.wav");
  const t0 = performance.now();
  const res = await fetch(`${SERVER_URL}/converse`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`서버 응답 오류 (HTTP ${res.status})`);
  const data = await res.json();
  data.ms = Math.round(performance.now() - t0);
  return data;
}

function friendlyError(e) {
  return e instanceof TypeError
    ? "서버에 연결하지 못했어요. 서버가 켜져 있는지 확인하세요. (" + SERVER_URL + ")"
    : e.message;
}

function toResult(source, userText, data, extra) {
  return {
    source: source,
    text: userText,
    emotion: data.emotion,
    confidence: data.confidence,
    probabilities: data.probabilities,
    emotionError: data.emotion_error,
    grade: data.grade,
    threshold: data.threshold,
    applied: data.applied,
    responseMode: data.response_mode,
    reason: data.reason,
    crisis: data.crisis,
    crisisSource: data.crisis_source,
    gptReply: data.gpt_reply,
    gptError: data.gpt_error,
    modelUsed: data.model_used,
    userUtts: data.user_utts,
    nWindows: data.n_windows,
    audioSeconds: data.audio_seconds,
    windowMode: data.window_mode,
    ms: data.ms,
    ...extra
  };
}

// 서버가 답변 앞뒤에 붙이는 내부 태그(예: [위기감지])는 사용자에게 보이지 않게 제거한다
function cleanReply(s) {
  return String(s || "")
    .replace(/^\s*\[[^\]\n]{1,12}\]\s*/, "")
    .replace(/\s*\[[^\]\n]{1,12}\]\s*$/, "")
    .trim();
}

function csvCell(v) {
  const s = v === undefined || v === null ? "" : String(v);
  return '"' + s.replace(/"/g, '""') + '"';
}

const CSS = `
.ah-root { height: 100vh; display: flex; flex-direction: column; background: #ffffff; color: #1f2328;
  font-family: Pretendard, "Noto Sans KR", "Malgun Gothic", -apple-system, "Segoe UI", sans-serif; }
.ah-header { height: 56px; flex: 0 0 56px; display: flex; align-items: center; justify-content: space-between;
  padding: 0 20px; border-bottom: 1px solid #eef0f2; }
.ah-brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; letter-spacing: -0.2px; }
.ah-logo { width: 26px; height: 26px; border-radius: 8px; background: linear-gradient(135deg, #2f6fed, #7b5cf0);
  display: inline-flex; align-items: center; justify-content: center; color: #fff; font-size: 14px; font-weight: 800; }
.ah-badge { font-size: 11px; font-weight: 700; color: #b54708; background: #fff4e5; border: 1px solid #fed7a1;
  padding: 3px 8px; border-radius: 999px; }
.ah-body { flex: 1; min-height: 0; display: flex; }
.ah-chat { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.ah-scroll { flex: 1; overflow-y: auto; padding: 24px 16px 8px; }
.ah-col { max-width: 720px; margin: 0 auto; }
.ah-hero { height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; padding-bottom: 40px; }
.ah-hero h1 { font-size: 28px; font-weight: 700; margin: 14px 0 6px; letter-spacing: -0.5px; }
.ah-hero p { margin: 0 0 22px; color: #6b7280; font-size: 15px; }
.ah-hero .ah-logo { width: 48px; height: 48px; border-radius: 14px; font-size: 24px; }
.ah-chips { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; max-width: 560px; }
.ah-chip { padding: 9px 15px; border-radius: 999px; background: #fff; border: 1px solid #e3e6ea; color: #374151;
  font-size: 14px; cursor: pointer; transition: all .15s; font-family: inherit; }
.ah-chip:hover { background: #f6f8fb; border-color: #cfd6df; }
.ah-row { display: flex; margin-bottom: 22px; }
.ah-row.user { justify-content: flex-end; }
.ah-row.ai { gap: 12px; align-items: flex-start; }
.ah-avatar { flex: 0 0 30px; width: 30px; height: 30px; border-radius: 9px; background: linear-gradient(135deg, #2f6fed, #7b5cf0);
  color: #fff; display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; margin-top: 1px; }
.ah-user-bubble { max-width: 78%; background: #f1f3f6; padding: 11px 16px; border-radius: 20px; font-size: 15.5px;
  line-height: 1.6; white-space: pre-wrap; word-break: break-word; }
.ah-ai-text { max-width: calc(100% - 44px); font-size: 15.5px; line-height: 1.75; white-space: pre-wrap; word-break: break-word; padding-top: 3px; }
.ah-dots { display: inline-flex; gap: 5px; padding-top: 10px; }
.ah-dots span { width: 7px; height: 7px; border-radius: 50%; background: #9aa3af; animation: ahdot 1.2s infinite ease-in-out; }
.ah-dots span:nth-child(2) { animation-delay: .15s; }
.ah-dots span:nth-child(3) { animation-delay: .3s; }
@keyframes ahdot { 0%, 80%, 100% { opacity: .25; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }
@keyframes ahpulse { 0% { box-shadow: 0 0 0 0 rgba(239,68,68,.45); } 70% { box-shadow: 0 0 0 12px rgba(239,68,68,0); } 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); } }
.ah-notice { max-width: 720px; margin: 0 auto 10px; padding: 11px 15px; border-radius: 14px; background: #fff5f5;
  border: 1px solid #fcd5d5; color: #b42318; font-size: 14px; line-height: 1.5; }
.ah-dock { flex: 0 0 auto; padding: 8px 16px 18px; }
.ah-bar { max-width: 720px; margin: 0 auto; display: flex; align-items: center; gap: 8px; background: #fff;
  border: 1px solid #dfe3e8; border-radius: 30px; padding: 7px 8px 7px 20px; box-shadow: 0 2px 10px rgba(16,24,40,.06); }
.ah-bar.rec { border-color: #fca5a5; }
.ah-input { flex: 1; border: none; outline: none; font-size: 15.5px; padding: 9px 0; background: transparent;
  font-family: inherit; color: inherit; min-width: 0; }
.ah-listening { flex: 1; font-size: 15px; color: #6b7280; padding: 9px 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ah-icon-btn { flex: 0 0 40px; width: 40px; height: 40px; border-radius: 50%; border: none; cursor: pointer;
  display: flex; align-items: center; justify-content: center; transition: all .15s; }
.ah-mic { background: #f1f3f6; color: #374151; }
.ah-mic:hover { background: #e7eaef; }
.ah-mic.rec { background: #ef4444; color: #fff; animation: ahpulse 1.4s infinite; }
.ah-mic:disabled { opacity: .5; cursor: default; }
.ah-send { background: #1f2328; color: #fff; }
.ah-send:disabled { background: #d5d9df; cursor: default; }
.ah-foot { text-align: center; font-size: 12px; color: #9aa3af; margin-top: 10px; }
.ah-dev { flex: 0 0 440px; border-left: 1px solid #eef0f2; background: #fafbfc; overflow-y: auto; padding: 16px; font-size: 13px; }
.ah-dev h3 { margin: 0 0 8px; font-size: 14px; }
.ah-card { background: #fff; border: 1px solid #e5e8ec; border-radius: 12px; padding: 12px 14px; margin-bottom: 14px; }
.ah-kv { display: flex; justify-content: space-between; gap: 10px; padding: 3px 0; }
.ah-kv span:first-child { color: #6b7280; }
.ah-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.ah-table th, .ah-table td { text-align: left; padding: 5px 6px; border-bottom: 1px solid #eef0f2; }
.ah-table th { color: #6b7280; font-weight: 600; }
.ah-btn { padding: 7px 12px; border-radius: 8px; border: 1px solid #d5d9df; background: #fff; cursor: pointer; font-size: 12px; font-family: inherit; }
`;

function MicIcon() {
  return (
    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="3" width="6" height="12" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0" />
      <path d="M12 18v3" />
    </svg>
  );
}
function StopIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="3" /></svg>
  );
}
function SendIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 19V5" />
      <path d="M5 12l7-7 7 7" />
    </svg>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [crisis, setCrisis] = useState(false);
  const [recording, setRecording] = useState(false);   // 녹음 중 여부
  const [processing, setProcessing] = useState(false); // 종료 후 분석·답변 생성 중 여부
  const [liveText, setLiveText] = useState("");        // 녹음 중 실시간 STT
  const [result, setResult] = useState(null);          // 마지막 발화의 결과(개발자 화면용)
  const [devLog, setDevLog] = useState([]);            // 이번 세션의 발화별 기록(개발자 화면용)
  const messagesEndRef = useRef(null);
  const messagesRef = useRef(messages);

  const recognitionRef = useRef(null);
  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const finalTextRef = useRef("");
  const interimTextRef = useRef("");
  const recordingRef = useRef(false);
  const sttFatalRef = useRef(null);
  const sttDoneResolveRef = useRef(null);
  const sttDonePromiseRef = useRef(null);
  const recordStartRef = useRef(0);

  useEffect(() => {
    messagesRef.current = messages;
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
      alert("이 브라우저는 음성 인식을 지원하지 않아요. Chrome을 사용해주세요!");
    }
  }, []);

  // 화면을 벗어날 때 마이크가 켜진 채로 남지 않게 정리
  useEffect(() => {
    return () => {
      recordingRef.current = false;
      try { recognitionRef.current && recognitionRef.current.abort(); } catch (e) { /* 무시 */ }
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
    };
  }, []);

  function showCrisisBanner() {
    setCrisis(true);
    setTimeout(() => setCrisis(false), 10000);
  }

  // Firebase 저장: emotion/confidence/responseMode는 서버가 돌려준 결과 (타이핑이면 null)
  // 감정 데이터는 사용자 화면에 보이지 않고 여기와 개발자 화면에만 남는다.
  async function saveToFirebase(userText, aiText, meta) {
    try {
      await addDoc(collection(db, "conversations"), {
        userId: USER_ID,
        userMessage: userText,
        aiResponse: aiText,
        emotion: meta.emotion,
        confidence: meta.confidence,
        responseMode: meta.responseMode,
        timestamp: serverTimestamp()
      });
    } catch (e) {
      console.error("저장 오류:", e);
    }
  }

  // 결과를 저장하고 개발자 화면용 기록에 쌓는다
  function commitResult(r) {
    setResult(r);
    if (!r.error) {
      setDevLog((prev) => [
        ...prev,
        {
          time: new Date().toLocaleTimeString("ko-KR", { hour12: false }),
          source: r.source,
          text: r.text,
          emotion: r.emotion || "",
          confidence: r.confidence !== undefined && r.confidence !== null ? Number(r.confidence).toFixed(3) : "",
          grade: r.grade || "",
          mode: r.responseMode || "",
          model: r.modelUsed || "",
          utts: r.userUtts !== undefined && r.userUtts !== null ? r.userUtts : "",
          crisis: r.crisis ? "Y" : "",
          ms: r.ms,
          reply: cleanReply(r.gptReply)
        }
      ]);
    }
  }

  // 서버가 돌려준 결과를 채팅/배너/Firebase에 반영
  async function handleReply(data, userText) {
    if (data.crisis) showCrisisBanner();
    if (data.gpt_reply) {
      setMessages((prev) => [...prev, { role: "assistant", content: cleanReply(data.gpt_reply) }]);
      await saveToFirebase(userText, data.gpt_reply, {
        emotion: data.emotion ?? null,
        confidence: data.confidence ?? null,
        responseMode: data.response_mode ?? null
      });
    } else if (userText) {
      setMessages((prev) => [...prev, { role: "assistant", content: "답변을 만들지 못했어요. 잠시 후 다시 시도해 주세요." }]);
    }
  }

  // ---------- 발화 단위 녹음: 한 번 누르면 시작, 다시 누르면 종료(자동 전송) ----------
  async function startRecording() {
    setResult(null);
    setLiveText("");
    finalTextRef.current = "";
    interimTextRef.current = "";
    sttFatalRef.current = null;
    chunksRef.current = [];

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      });
    } catch (e) {
      setMessages((prev) => [...prev, { role: "assistant", content: "마이크를 사용할 수 없어요. 브라우저의 마이크 권한을 확인해 주세요." }]);
      commitResult({ source: "voice", error: "마이크를 사용할 수 없어요: " + e.message });
      return;
    }
    streamRef.current = stream;
    recordingRef.current = true;

    // 1) 녹음 시작
    const recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };
    recorderRef.current = recorder;
    recorder.start();

    // 2) 같은 시점에 음성인식(STT) 시작: 기존 Web Speech API 한국어 인식
    sttDonePromiseRef.current = new Promise((resolve) => { sttDoneResolveRef.current = resolve; });
    const SR = window.webkitSpeechRecognition || window.SpeechRecognition;
    if (SR) {
      const recognition = new SR();
      recognition.continuous = true;
      recognition.lang = 'ko-KR';
      recognition.interimResults = true;

      recognition.onresult = (event) => {
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const r = event.results[i];
          if (r.isFinal) finalTextRef.current += r[0].transcript;
          else interim += r[0].transcript;
        }
        interimTextRef.current = interim;
        setLiveText((finalTextRef.current + interim).trim());
      };

      recognition.onerror = (e) => {
        console.error("음성 인식 오류:", e.error);
        // 계속 재시도해도 소용없는 오류는 재시작하지 않는다
        if (['not-allowed', 'service-not-allowed', 'audio-capture', 'network'].includes(e.error)) {
          sttFatalRef.current = e.error;
        }
      };

      // 크롬은 잠깐 조용하면 인식이 끝나버리므로, 녹음 중이면 다시 시작한다
      recognition.onend = () => {
        if (recordingRef.current && !sttFatalRef.current) {
          setTimeout(() => {
            if (recordingRef.current) {
              try { recognition.start(); } catch (err) { /* 이미 시작됨 */ }
            } else if (sttDoneResolveRef.current) {
              sttDoneResolveRef.current();
            }
          }, 150);
        } else if (sttDoneResolveRef.current) {
          sttDoneResolveRef.current();
        }
      };

      recognitionRef.current = recognition;
      try { recognition.start(); } catch (err) { console.error(err); }
    } else {
      recognitionRef.current = null;
      sttDoneResolveRef.current();
    }

    recordStartRef.current = Date.now();
    setRecording(true);
  }

  async function stopRecording() {
    recordingRef.current = false;
    setRecording(false);
    setProcessing(true);
    const durationSec = (Date.now() - recordStartRef.current) / 1000;

    const recorder = recorderRef.current;
    const recDone = new Promise((resolve) => {
      if (!recorder || recorder.state === 'inactive') { resolve(); return; }
      recorder.onstop = resolve;
      try { recorder.stop(); } catch (e) { resolve(); }
    });
    try { recognitionRef.current && recognitionRef.current.stop(); } catch (e) { /* 무시 */ }

    // STT의 마지막 결과가 도착하길 최대 2.5초 기다린다
    const sttWait = Promise.race([
      sttDonePromiseRef.current,
      new Promise((resolve) => setTimeout(resolve, 2500))
    ]);
    await Promise.all([recDone, sttWait]);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }

    const sttText = (finalTextRef.current + interimTextRef.current).trim();
    const sttError = sttFatalRef.current;

    // 녹음 → WAV (실패하면 음성 없이 텍스트만 보내고, 실패 이유는 개발자 화면에 표시한다)
    let wav = null;
    let audioError = null;
    try {
      const blob = new Blob(chunksRef.current, { type: (recorder && recorder.mimeType) || 'audio/webm' });
      if (blob.size === 0) throw new Error("녹음된 소리가 없어요");
      const conv = await toWavMono(blob);
      wav = conv.wav;
    } catch (e) {
      audioError = e.message;
    }

    // 이전 대화(이번 발화는 포함하지 않음)를 서버에 보낸다
    const history = messagesRef.current.map(({ role, content }) => ({ role, content }));
    if (sttText) setMessages((prev) => [...prev, { role: "user", content: sttText }]);
    setLoading(true);

    try {
      const data = await callConverse(sttText, wav, history);
      commitResult(toResult("voice", sttText, data, { durationSec, sttError, audioError }));
      await handleReply(data, sttText);
    } catch (e) {
      commitResult({ source: "voice", text: sttText, durationSec, sttError, audioError, error: friendlyError(e) });
      setMessages((prev) => [...prev, { role: "assistant", content: "연결에 문제가 생겼어요. 잠시 후 다시 시도해 주세요." }]);
    }
    setLoading(false);
    setProcessing(false);
  }

  function toggleRecording() {
    if (processing) return;
    if (recording) stopRecording();
    else startRecording();
  }

  // ---------- 타이핑 전송: 음성이 없으므로 감정 없이(NEUTRAL_ASSISTANT) 보낸다 ----------
  async function sendMessage(overrideText) {
    const text = (typeof overrideText === "string" ? overrideText : input).trim();
    if (!text || loading || processing || recording) return;

    const history = messagesRef.current.map(({ role, content }) => ({ role, content }));
    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setInput("");
    setLoading(true);

    try {
      const data = await callConverse(text, null, history);
      commitResult(toResult("typing", text, data, {}));
      await handleReply(data, text);
    } catch (e) {
      commitResult({ source: "typing", text: text, error: friendlyError(e) });
      setMessages((prev) => [...prev, { role: "assistant", content: "연결에 문제가 생겼어요. 잠시 후 다시 시도해 주세요." }]);
    }
    setLoading(false);
  }

  function downloadCsv() {
    const head = ["time", "source", "text", "emotion", "confidence", "grade", "response_mode", "model_used", "user_utts", "crisis", "ms", "reply"];
    const lines = [head.map(csvCell).join(",")];
    devLog.forEach((r) => {
      lines.push([r.time, r.source, r.text, r.emotion, r.confidence, r.grade, r.mode, r.model, r.utts, r.crisis, r.ms, r.reply].map(csvCell).join(","));
    });
    const blob = new Blob(["﻿" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ablehub_session_log.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  const top3 = result && result.probabilities
    ? Object.entries(result.probabilities)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, v]) => `${k} ${(v * 100).toFixed(1)}%`)
        .join(", ")
    : "";

  const busy = loading || processing;
  const showHero = messages.length === 0 && !recording && !busy;

  return (
    <div className="ah-root">
      <style>{CSS}</style>

      <div className="ah-header">
        <div className="ah-brand">
          <span className="ah-logo">A</span>
          <span>에이블허브</span>
        </div>
        {IS_DEV && <span className="ah-badge">개발자 화면</span>}
      </div>

      <div className="ah-body">
        <div className="ah-chat">
          <div className="ah-scroll">
            {showHero ? (
              <div className="ah-hero">
                <span className="ah-logo">A</span>
                <h1>무엇을 도와드릴까요?</h1>
                <p>말씀하시거나 입력해 주세요. 목소리에 맞춰 답해드려요.</p>
                <div className="ah-chips">
                  {SUGGESTIONS.map((q) => (
                    <button key={q} className="ah-chip" onClick={() => sendMessage(q)}>{q}</button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="ah-col">
                {messages.map((msg, i) =>
                  msg.role === "user" ? (
                    <div key={i} className="ah-row user">
                      <div className="ah-user-bubble">{msg.content}</div>
                    </div>
                  ) : (
                    <div key={i} className="ah-row ai">
                      <div className="ah-avatar">A</div>
                      <div className="ah-ai-text">{msg.content}</div>
                    </div>
                  )
                )}
                {busy && (
                  <div className="ah-row ai">
                    <div className="ah-avatar">A</div>
                    <div className="ah-dots"><span /><span /><span /></div>
                  </div>
                )}
                <div ref={messagesEndRef} />
              </div>
            )}
          </div>

          {crisis && (
            <div className="ah-notice">
              도움이 필요할 수 있는 표현이 감지되었어요. 혼자 힘들어하지 말고 주변 사람이나 전문 상담 기관에 이야기해 보세요.
            </div>
          )}

          <div className="ah-dock">
            <div className={"ah-bar" + (recording ? " rec" : "")}>
              {recording ? (
                <div className="ah-listening">{liveText || "듣고 있어요…"}</div>
              ) : (
                <input
                  className="ah-input"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && sendMessage()}
                  placeholder={processing ? "목소리를 분석하고 있어요…" : "메시지를 입력하세요"}
                  disabled={processing}
                />
              )}
              <button
                className={"ah-icon-btn ah-mic" + (recording ? " rec" : "")}
                onClick={toggleRecording}
                disabled={processing}
                title={recording ? "녹음 끝내고 보내기" : "음성으로 말하기"}
                aria-label={recording ? "녹음 끝내고 보내기" : "음성으로 말하기"}
              >
                {recording ? <StopIcon /> : <MicIcon />}
              </button>
              {!recording && (
                <button
                  className="ah-icon-btn ah-send"
                  onClick={() => sendMessage()}
                  disabled={!input.trim() || busy}
                  aria-label="보내기"
                >
                  <SendIcon />
                </button>
              )}
            </div>
            <div className="ah-foot">
              {recording ? "말씀이 끝나면 정지 버튼을 눌러 주세요" : "에이블허브는 실수할 수 있어요. 중요한 내용은 다시 확인해 주세요."}
            </div>
          </div>
        </div>

        {IS_DEV && (
          <div className="ah-dev">
            <h3>마지막 발화</h3>
            {!result ? (
              <div className="ah-card" style={{ color: "#6b7280" }}>아직 발화가 없어요.</div>
            ) : (
              <div className="ah-card">
                <div className="ah-kv"><span>입력</span><span>{result.source === "voice" ? "음성" : "타이핑"}</span></div>
                <div style={{ margin: "4px 0 8px" }}>
                  {result.text ? `"${result.text}"` : "(인식된 말이 없어요)"}
                  {!result.text && result.sttError && <span style={{ color: "#c62828" }}> STT 오류: {result.sttError}</span>}
                </div>
                {result.error ? (
                  <div style={{ color: "#c62828" }}>요청 실패: {result.error}</div>
                ) : (
                  <>
                    <div className="ah-kv"><span>예측 감정</span><b>{result.emotion || (result.source === "typing" ? "없음(타이핑)" : "없음")}</b></div>
                    <div className="ah-kv"><span>확신도</span><b>{result.confidence !== undefined && result.confidence !== null ? (result.confidence * 100).toFixed(1) + "%" : "-"}</b></div>
                    <div className="ah-kv"><span>상위 3개</span><span>{top3 || "-"}</span></div>
                    <div className="ah-kv"><span>확신 등급</span><span>{result.grade || "-"}{result.threshold ? ` (기준 ${(result.threshold * 100).toFixed(0)}%)` : ""}</span></div>
                    <div className="ah-kv"><span>응답 정책</span><b>{result.responseMode || "-"}</b></div>
                    <div style={{ fontSize: 12, color: "#6b7280", margin: "2px 0 6px" }}>{result.reason}</div>
                    {result.crisis && (
                      <div style={{ fontSize: 12, color: "#c62828" }}>
                        위기 규칙 작동: {result.crisisSource === "keyword" ? "키워드 감지" : "GPT 태그"}
                      </div>
                    )}
                    <div className="ah-kv"><span>녹음 길이</span><span>{result.durationSec !== undefined ? result.durationSec.toFixed(1) + "초" : "-"}</span></div>
                    <div className="ah-kv"><span>사용 모델</span><b>{result.modelUsed === "nat" ? "nat (사용자 정규화 적용)" : result.modelUsed === "base" ? "base (정규화 없음)" : "-"}</b></div>
                    <div className="ah-kv"><span>누적 발화 수</span><span>{result.userUtts !== undefined && result.userUtts !== null ? result.userUtts + " (30개 이상이면 정규화)" : "-"}</span></div>
                    <div className="ah-kv"><span>분석 구간 수</span><span>{result.nWindows !== undefined && result.nWindows !== null ? result.nWindows + (result.windowMode ? " (창 결합 켜짐)" : " (앞 3초만)") : "-"}</span></div>
                    <div className="ah-kv"><span>서버 처리</span><span>{result.ms !== undefined ? result.ms + " ms" : "-"}</span></div>
                    {(result.audioError || result.emotionError) && (
                      <div style={{ fontSize: 12, color: "#c62828" }}>{result.audioError || ""} {result.emotionError || ""}</div>
                    )}
                    {result.gptError && <div style={{ fontSize: 12, color: "#c62828" }}>GPT 오류: {result.gptError}</div>}
                  </>
                )}
              </div>
            )}

            <h3>
              이번 세션 기록 ({devLog.length})
              <button className="ah-btn" style={{ marginLeft: 10 }} onClick={downloadCsv} disabled={devLog.length === 0}>CSV 저장</button>
            </h3>
            <div className="ah-card" style={{ padding: 6 }}>
              <table className="ah-table">
                <thead>
                  <tr><th>시각</th><th>감정</th><th>확신</th><th>정책</th><th>모델</th></tr>
                </thead>
                <tbody>
                  {devLog.length === 0 && (
                    <tr><td colSpan={5} style={{ color: "#6b7280" }}>기록 없음</td></tr>
                  )}
                  {devLog.map((r, i) => (
                    <tr key={i} title={r.text}>
                      <td>{r.time}</td>
                      <td>{r.emotion || "-"}</td>
                      <td>{r.confidence || "-"}</td>
                      <td>{r.mode || "-"}</td>
                      <td>{r.model || "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div style={{ fontSize: 12, color: "#6b7280", lineHeight: 1.5 }}>
              모든 발화의 감정·확신도·응답 정책은 Firebase(conversations)에도 저장돼요. 사용자 화면에는 표시되지 않아요.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
