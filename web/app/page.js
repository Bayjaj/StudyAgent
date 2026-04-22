"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const DEFAULT_STATE = {
  camera_source: "starting",
  camera_error: "",
  connected_clients: 0,
  paused: false,
  muted: false,
  alarm_active: false,
  attention_state: "booting",
  face_present: false,
  face_center_y_ratio: 0,
  head_pitch_degrees: 0,
  head_pose_score: 0,
  head_pitch_delta: 0,
  head_ratio_delta: 0,
  head_center_delta: 0,
  head_eye_delta: 0,
  head_down_reason: "none",
  head_down: false,
  eye_down_ratio: 0.5,
  face_inferred: false,
  phone_detected: false,
  phone_confidence: 0,
  baseline_ready: false,
  baseline_pitch: null,
  baseline_ratio: null,
  baseline_center_y: null,
  baseline_eye_ratio: null,
  face_detector_mode: "unknown",
  yunet_ready: false,
  yunet_error: "",
  phone_detector_ready: false,
  phone_detector_error: "",
  head_down_mode: "hybrid_pose_eye",
  distraction_seconds: 0,
  frame_timestamp: 0,
};

const RECONNECT_DELAY_MS = 1500;
const ALARM_INTERVAL_MS = 700;

function sanitizeHttpBase(value) {
  if (!value) {
    return "";
  }
  return value.endsWith("/") ? value.slice(0, -1) : value;
}

function ensureWebSocketPath(value) {
  if (!value) {
    return "";
  }

  try {
    const url = new URL(value);
    if (!url.pathname || url.pathname === "/") {
      url.pathname = "/ws";
    }
    return url.toString();
  } catch {
    return value;
  }
}

function resolveBackendHttpBase() {
  if (process.env.NEXT_PUBLIC_BACKEND_HTTP_URL) {
    return sanitizeHttpBase(process.env.NEXT_PUBLIC_BACKEND_HTTP_URL);
  }

  if (typeof window === "undefined") {
    return "";
  }

  return `${window.location.protocol}//${window.location.hostname}:8080`;
}

function resolveBackendWsUrl() {
  if (process.env.NEXT_PUBLIC_CAMERA_WS_URL) {
    return ensureWebSocketPath(process.env.NEXT_PUBLIC_CAMERA_WS_URL);
  }

  if (typeof window === "undefined") {
    return "";
  }

  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  return `${protocol}://${window.location.hostname}:8080/ws`;
}

function connectionLabel(status) {
  switch (status) {
    case "connected":
      return "Connected";
    case "disconnected":
      return "Disconnected";
    case "connection_error":
      return "Connection Error";
    default:
      return "Connecting";
  }
}

function attentionLabel(value) {
  switch (value) {
    case "focused":
      return "Focused";
    case "distracted":
      return "Distracted";
    case "looking_down":
      return "Looking Down";
    case "phone_visible":
      return "Phone Visible";
    case "no_face":
      return "No Face";
    case "paused":
      return "Paused";
    default:
      return "Starting";
  }
}

export default function Home() {
  const [connectionStatus, setConnectionStatus] = useState("connecting");
  const [frameSrc, setFrameSrc] = useState("");
  const [agentState, setAgentState] = useState(DEFAULT_STATE);
  const [audioEnabled, setAudioEnabled] = useState(false);
  const [controlBusy, setControlBusy] = useState(false);

  const socketRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const audioContextRef = useRef(null);
  const alarmIntervalRef = useRef(null);

  const backendHttpBase = useMemo(resolveBackendHttpBase, []);
  const backendWsUrl = useMemo(resolveBackendWsUrl, []);

  const clearAlarmInterval = useCallback(() => {
    if (alarmIntervalRef.current) {
      clearInterval(alarmIntervalRef.current);
      alarmIntervalRef.current = null;
    }
  }, []);

  const playAlarmBurst = useCallback(() => {
    const ctx = audioContextRef.current;
    if (!ctx || ctx.state !== "running") {
      return;
    }

    const now = ctx.currentTime;
    const masterGain = ctx.createGain();
    masterGain.gain.setValueAtTime(0.0001, now);
    masterGain.gain.exponentialRampToValueAtTime(0.14, now + 0.03);
    masterGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.48);
    masterGain.connect(ctx.destination);

    const burstTones = [
      { start: now, f0: 960, f1: 720 },
      { start: now + 0.19, f0: 840, f1: 620 },
    ];

    for (const tone of burstTones) {
      const oscillator = ctx.createOscillator();
      const toneGain = ctx.createGain();
      oscillator.type = "square";
      oscillator.frequency.setValueAtTime(tone.f0, tone.start);
      oscillator.frequency.exponentialRampToValueAtTime(
        tone.f1,
        tone.start + 0.14
      );

      toneGain.gain.setValueAtTime(0.001, tone.start);
      toneGain.gain.exponentialRampToValueAtTime(0.24, tone.start + 0.02);
      toneGain.gain.exponentialRampToValueAtTime(0.001, tone.start + 0.14);

      oscillator.connect(toneGain);
      toneGain.connect(masterGain);
      oscillator.start(tone.start);
      oscillator.stop(tone.start + 0.145);
    }
  }, []);

  const enableAudio = useCallback(async () => {
    try {
      if (!audioContextRef.current) {
        audioContextRef.current = new window.AudioContext();
      }
      if (audioContextRef.current.state !== "running") {
        await audioContextRef.current.resume();
      }
      setAudioEnabled(true);
    } catch (error) {
      console.error("Failed to initialize audio:", error);
    }
  }, []);

  const sendControl = useCallback(
    async (action) => {
      if (!backendHttpBase) {
        return;
      }

      setControlBusy(true);
      try {
        const response = await fetch(`${backendHttpBase}/control`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action }),
        });

        if (!response.ok) {
          throw new Error(`Control request failed: ${response.status}`);
        }

        const nextState = await response.json();
        setAgentState(nextState);
      } catch (error) {
        console.error("Control request error:", error);
      } finally {
        setControlBusy(false);
      }
    },
    [backendHttpBase]
  );

  useEffect(() => {
    if (!backendWsUrl) {
      return;
    }

    let disposed = false;

    const connect = () => {
      if (disposed) {
        return;
      }

      const socket = new WebSocket(backendWsUrl);
      socketRef.current = socket;

      socket.onopen = () => {
        setConnectionStatus("connected");
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          if (payload.type !== "frame") {
            return;
          }

          if (payload.jpeg) {
            setFrameSrc(`data:image/jpeg;base64,${payload.jpeg}`);
          }

          if (payload.state) {
            setAgentState(payload.state);
          }
        } catch (error) {
          console.error("Frame parse error:", error);
        }
      };

      socket.onerror = () => {
        setConnectionStatus("connection_error");
      };

      socket.onclose = () => {
        if (disposed) {
          return;
        }
        setConnectionStatus("disconnected");
        reconnectTimerRef.current = setTimeout(connect, RECONNECT_DELAY_MS);
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
      }
      if (socketRef.current) {
        socketRef.current.close();
        socketRef.current = null;
      }
    };
  }, [backendWsUrl]);

  useEffect(() => {
    const shouldAlarm =
      audioEnabled &&
      agentState.alarm_active &&
      !agentState.paused &&
      !agentState.muted;

    if (shouldAlarm) {
      playAlarmBurst();
      if (!alarmIntervalRef.current) {
        alarmIntervalRef.current = setInterval(playAlarmBurst, ALARM_INTERVAL_MS);
      }
      return;
    }

    clearAlarmInterval();
  }, [
    audioEnabled,
    agentState.alarm_active,
    agentState.paused,
    agentState.muted,
    playAlarmBurst,
    clearAlarmInterval,
  ]);

  useEffect(() => {
    return () => {
      clearAlarmInterval();
      if (audioContextRef.current) {
        audioContextRef.current.close();
      }
    };
  }, [clearAlarmInterval]);

  return (
    <main className="app-shell">
      <section className="panel">
        <h1 className="title">StudyAgent</h1>
        <p className="subtitle">Face tracking and focus alarm (MVP)</p>

        <div className="status-grid">
          <div className="status-item">
            <span className="label">Connection</span>
            <span className="value">{connectionLabel(connectionStatus)}</span>
          </div>
          <div className="status-item">
            <span className="label">Attention</span>
            <span className="value">{attentionLabel(agentState.attention_state)}</span>
          </div>
          <div className="status-item">
            <span className="label">Alarm</span>
            <span className="value">{agentState.alarm_active ? "Active" : "Idle"}</span>
          </div>
          <div className="status-item">
            <span className="label">Camera Source</span>
            <span className="value">{agentState.camera_source}</span>
          </div>
          <div className="status-item">
            <span className="label">Head Pose</span>
            <span className="value">
              {agentState.head_down ? "Down" : "Not Down"} ({agentState.head_pitch_degrees} deg, eye{" "}
              {agentState.eye_down_ratio})
            </span>
          </div>
          <div className="status-item">
            <span className="label">Phone Detector</span>
            <span className="value">
              {agentState.phone_detected
                ? `Detected (${agentState.phone_confidence})`
                : "Not detected"}
            </span>
          </div>
          <div className="status-item">
            <span className="label">Head Reason</span>
            <span className="value">
              {agentState.head_down_reason} (dp {agentState.head_pitch_delta}, dr{" "}
              {agentState.head_ratio_delta}, de {agentState.head_eye_delta}, dc{" "}
              {agentState.head_center_delta})
            </span>
          </div>
          <div className="status-item">
            <span className="label">Baseline</span>
            <span className="value">
              {agentState.baseline_ready
                ? `p ${agentState.baseline_pitch}, r ${agentState.baseline_ratio}, e ${agentState.baseline_eye_ratio}`
                : "warming"}
            </span>
          </div>
          <div className="status-item">
            <span className="label">Face Tracking</span>
            <span className="value">
              {agentState.face_inferred ? "Grace Hold" : "Live Detection"}
            </span>
          </div>
        </div>

        <div className="controls">
          <button type="button" onClick={enableAudio} className="button secondary">
            {audioEnabled ? "Audio Enabled" : "Enable Audio"}
          </button>

          <button
            type="button"
            onClick={() => sendControl(agentState.paused ? "resume" : "pause")}
            className="button"
            disabled={controlBusy}
          >
            {agentState.paused ? "Resume Study" : "Pause Study"}
          </button>

          <button
            type="button"
            onClick={() => sendControl(agentState.muted ? "unmute" : "mute")}
            className="button"
            disabled={controlBusy}
          >
            {agentState.muted ? "Unmute Alarm" : "Mute Alarm"}
          </button>

          <button
            type="button"
            onClick={() => sendControl("recalibrate")}
            className="button secondary"
            disabled={controlBusy}
          >
            Recalibrate
          </button>
        </div>

        <p className="socket">Socket: {backendWsUrl || "ws://localhost:8080/ws"}</p>
        <p className="socket">
          Detector: {agentState.face_detector_mode} /{" "}
          {agentState.yunet_ready ? "yunet-ready" : "yunet-missing"} /{" "}
          {agentState.phone_detector_ready ? "yolo-ready" : "yolo-missing"} / mode{" "}
          {agentState.head_down_mode}
        </p>
        {agentState.camera_error ? (
          <p className="error">Camera error: {agentState.camera_error}</p>
        ) : null}
        {agentState.yunet_error ? (
          <p className="error">YuNet: {agentState.yunet_error}</p>
        ) : null}
        {agentState.phone_detector_error ? (
          <p className="error">Phone detector: {agentState.phone_detector_error}</p>
        ) : null}

        <div className="camera-frame">
          {frameSrc ? (
            // Data URL video frames update rapidly; next/image is not suitable here.
            // eslint-disable-next-line @next/next/no-img-element
            <img src={frameSrc} alt="Live camera feed" className="camera-image" />
          ) : (
            <span className="placeholder">Waiting for camera frames...</span>
          )}
        </div>
      </section>
    </main>
  );
}
