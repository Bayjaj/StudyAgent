/** @type {import('next').NextConfig} */
function splitCsv(value) {
  return (value ?? "")
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

function cameraHostFromEnv() {
  const cameraWsUrl = process.env.NEXT_PUBLIC_CAMERA_WS_URL;
  if (!cameraWsUrl) {
    return null;
  }

  try {
    return new URL(cameraWsUrl).hostname;
  } catch {
    return null;
  }
}

const dynamicOrigins = [
  ...splitCsv(process.env.NEXT_ALLOWED_DEV_ORIGINS),
  cameraHostFromEnv(),
].filter(Boolean);

const nextConfig = {
  allowedDevOrigins: Array.from(
    new Set(["localhost", "127.0.0.1", ...dynamicOrigins])
  ),
};

export default nextConfig;
