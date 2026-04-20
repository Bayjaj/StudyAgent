"use client";

import { useEffect, useState } from "react";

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
  const [status, setStatus] = useState("Not connected");
  const [frame, setFrame] = useState("");

  useEffect(() => {
    const resolvedSocketUrl = getCameraWebSocketUrl();
    const socket = new WebSocket(resolvedSocketUrl);

    socket.onopen = () => {
      setStatus("Connected");
    };

    socket.onmessage = (event) => {
      setFrame(`data:image/jpeg;base64,${event.data}`);
    };

    socket.onclose = () => {
      setStatus("Disconnected");
    };

    socket.onerror = (error) => {
      console.error("WebSocket error:", error, "URL:", resolvedSocketUrl);
      setStatus("Connection error");
    };

    return () => {
      socket.close();
    };
  }, []);

  return (
    <main className="min-h-screen bg-neutral-950 text-white flex items-center justify-center">
      <div className="flex flex-col items-center gap-6">
        <h1 className="text-3xl font-bold">StudyAgent</h1>
        <p>Status: {status}</p>
        <p className="text-sm text-neutral-400">
          Camera socket:{" "}
          {process.env.NEXT_PUBLIC_CAMERA_WS_URL || "ws://<current-host>:8080"}
        </p>

        <div className="w-[800px] h-[450px] border border-neutral-700 bg-black flex items-center justify-center overflow-hidden">
          {frame ? (
            <img
              src={frame}
              alt="Camera feed"
              className="w-full h-full object-cover"
            />
          ) : (
            <span>Camera feed will appear here</span>
          )}
        </div>
      </div>
    </main>
  );
}
