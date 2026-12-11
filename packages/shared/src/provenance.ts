// Mirrors yor.core.representation.Provenance; colours shared by web and mobile viewers
export const provenanceClasses = [
  { code: 0, name: "TRIANGULATED", label: "Triangulated", color: "#2f7fd8", observed: true },
  { code: 1, name: "MULTIVIEW_ESTIMATED", label: "Multi-view estimated", color: "#2bb3c0", observed: true },
  { code: 2, name: "MONOCULAR_ESTIMATED", label: "Monocular estimated", color: "#8e7cc3", observed: false },
  { code: 3, name: "FIDUCIAL_CONSTRAINED", label: "Fiducial constrained", color: "#3fa66b", observed: true },
  { code: 4, name: "GENERATIVE", label: "Generative", color: "#e0563b", observed: false },
  { code: 5, name: "INTERPOLATED", label: "Interpolated", color: "#d9a23a", observed: false },
  { code: 6, name: "EXTRAPOLATED", label: "Extrapolated", color: "#c46fb0", observed: false },
  { code: 7, name: "REPAIR_GENERATED", label: "Repair generated", color: "#b5b5b5", observed: false },
  { code: 255, name: "UNKNOWN", label: "Unknown", color: "#606060", observed: false },
] as const;

export function provenanceColor(code: number): [number, number, number] {
  const entry = provenanceClasses.find((c) => c.code === code) ?? provenanceClasses[provenanceClasses.length - 1];
  const hex = parseInt(entry.color.slice(1), 16);
  return [((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255];
}

// Confidence ramp: amber (uncertain) → cyan (confident)
export function confidenceColor(value: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, value));
  return [0.95 * (1 - t) + 0.17 * t, 0.62 * (1 - t) + 0.7 * t, 0.15 * (1 - t) + 0.75 * t];
}

export const reconstructionModes = [
  { id: "auto", label: "Automatic", description: "Recommend a pipeline from the inputs" },
  { id: "single-view", label: "One-shot object", description: "TripoSR image-to-mesh; unseen surfaces are generative" },
  { id: "scene", label: "Single-image scene", description: "MoGe-2 monocular geometry; visible surfaces only" },
  { id: "multi-image", label: "Multi-image", description: "COLMAP SfM + dense stereo + weighted TSDF" },
  { id: "video", label: "Video", description: "Timestamp-sampled frames, adaptive keyframes, SfM + dense" },
  { id: "face", label: "Face / head", description: "MediaPipe-masked multi-view scan, metric bust with fiducials" },
  { id: "dynamic", label: "Dynamic", description: "Per-frame geometry, camera motion and motion segmentation" },
  { id: "progressive", label: "Progressive", description: "Refine the latest version with new observations" },
] as const;
