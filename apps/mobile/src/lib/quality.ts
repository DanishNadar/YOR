// Capture-time hints derived from EXIF metadata only; pixel-level quality is scored server-side by the anomaly stage
export function qualityHintsFromExif(exif: Record<string, unknown> | undefined, width: number, height: number): string[] {
  const hints: string[] = [];
  if (Math.max(width, height) < 1280) hints.push(`low resolution (${width}×${height})`);
  if (!exif) return hints;
  const exposure = Number(exif.ExposureTime ?? exif.exposureTime);
  const iso = Number(exif.ISOSpeedRatings ?? exif.ISO ?? exif.iso);
  if (exposure > 1 / 30) hints.push(`slow shutter 1/${Math.round(1 / exposure)} s: motion blur likely, hold still`);
  if (iso >= 1600) hints.push(`high ISO ${iso}: sensor noise likely, add light`);
  const brightness = Number(exif.BrightnessValue);
  if (Number.isFinite(brightness) && brightness < -1) hints.push("scene is dark");
  return hints;
}
