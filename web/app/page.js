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
  distraction_seconds: 0,
  frame_timestamp: 0,
};

const RECONNECT_DELAY_MS = 1500;
const ALARM_INTERVAL_MS = 1200;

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
    case "looking_down":
      return "Looking Down";
    case "no_face":
      return "No Face";
    case "paused":
      return "Paused";
    default:
      return "Starting";
  }
}

function getCameraWebSocketUrl() {
  // Allow manual override when needed (e.g., remote camera host)
  if (process.env.NEXT_PUBLIC_CAMERA_WS_URL) {
    return process.env.NEXT_PUBLIC_CAMERA_WS_URL;
  }

  if (typeof window === "undefined") {
    return "";
  }

  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  const host = window.location.hostname;
  return `${protocol}://${host}:8080`;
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

  const playSubtleBeep = useCallback(() => {
    const ctx = audioContextRef.current;
    if (!ctx || ctx.state !== "running") {
      return;
    }

    const now = ctx.currentTime;
    const oscillator = ctx.createOscillator();
    const gain = ctx.createGain();

    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(760, now);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.035, now + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.23);

    oscillator.connect(gain);
    gain.connect(ctx.destination);

    oscillator.start(now);
    oscillator.stop(now + 0.25);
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
      playSubtleBeep();
      if (!alarmIntervalRef.current) {
        alarmIntervalRef.current = setInterval(playSubtleBeep, ALARM_INTERVAL_MS);
      }
      return;
    }

    clearAlarmInterval();
  }, [
    audioEnabled,
    agentState.alarm_active,
    agentState.paused,
    agentState.muted,
    playSubtleBeep,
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
        </div>

        <p className="socket">Socket: {backendWsUrl || "ws://localhost:8080/ws"}</p>
        {agentState.camera_error ? (
          <p className="error">Camera error: {agentState.camera_error}</p>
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
