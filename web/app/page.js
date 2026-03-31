"use client";

import { useEffect, useState } from "react";

export default function Home() {
  const [status, setStatus] = useState("Not connected");
  const [frame, setFrame] = useState("");

  useEffect(() => {
    const socket = new WebSocket("ws://10.130.1.186:8080");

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
      console.error("WebSocket error:", error);
      setStatus("Error");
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