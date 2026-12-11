import { useMutation, useQuery } from "@tanstack/react-query";
import { provenanceClasses, unwrap, type Job } from "@yor/shared";
import { Directory, File, Paths } from "expo-file-system";
import * as Sharing from "expo-sharing";
import { useLocalSearchParams } from "expo-router";
import { useState } from "react";
import { Alert, ScrollView, Text, View } from "react-native";
import Svg, { Rect } from "react-native-svg";
import { MeshViewer, type ColorMode } from "@/components/viewer";
import { Button, Chips, colors, Panel, ProgressBar, statusColors, styles } from "@/components/ui";
import { api } from "@/lib/api";

interface StageRecord {
  name: string;
  status: string;
  progress: number | null;
  runtimeSeconds: number | null;
}

interface FrameScore {
  id: string;
  combinedScore: number;
  weight: number;
  hardRejected: boolean;
  explanations: string[];
}

const terminal = ["completed", "failed", "cancelled"];

async function shareUrl(url: string, filename: string) {
  const target = new File(new Directory(Paths.cache, "exports"), filename);
  new Directory(Paths.cache, "exports").create({ intermediates: true, idempotent: true });
  if (target.exists) target.delete();
  await File.downloadFileAsync(url, target);
  await Sharing.shareAsync(target.uri);
}

export default function JobScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const [colorMode, setColorMode] = useState<ColorMode>("vertex");
  const [wireframe, setWireframe] = useState(false);
  const [selectedFrame, setSelectedFrame] = useState<FrameScore | null>(null);

  // React Native fetch cannot stream SSE bodies, so mobile polls job state
  const job = useQuery({
    queryKey: ["job", id],
    queryFn: async () => unwrap(await api().GET("/reconstructions/{jobId}", { params: { path: { jobId: id } } })) as Job,
    refetchInterval: (query) => (query.state.data && terminal.includes(query.state.data.status) ? false : 2500),
  });
  const finished = job.data?.status === "completed";
  const artifacts = useQuery({ queryKey: ["artifacts", id, job.data?.status], enabled: finished, queryFn: async () => unwrap(await api().GET("/reconstructions/{jobId}/artifacts", { params: { path: { jobId: id }, query: {} } })) });
  const metrics = useQuery({ queryKey: ["metrics", id], enabled: finished, queryFn: async () => unwrap(await api().GET("/reconstructions/{jobId}/metrics", { params: { path: { jobId: id } } })) });
  const hasScores = artifacts.data?.some((a) => a.relativePath === "anomaly/frame_scores.json") ?? false;
  const scores = useQuery({
    queryKey: ["scores", id],
    enabled: hasScores,
    queryFn: async () => unwrap(await api().GET("/reconstructions/{jobId}/files/{path}", { params: { path: { jobId: id, path: "anomaly/frame_scores.json" } } })) as unknown as { frames: FrameScore[] },
  });

  const cancel = useMutation({ mutationFn: async () => unwrap(await api().POST("/reconstructions/{jobId}/cancel", { params: { path: { jobId: id } } })), onSuccess: () => job.refetch() });
  const retry = useMutation({ mutationFn: async () => unwrap(await api().POST("/reconstructions/{jobId}/retry", { params: { path: { jobId: id } } })), onSuccess: () => job.refetch() });
  const archive = useMutation({
    mutationFn: async () => {
      const result = unwrap(await api().GET("/reconstructions/{jobId}/archive", { params: { path: { jobId: id } } })) as unknown as { url: string };
      await shareUrl(result.url, `${id}.yor`);
    },
    onError: (error) => Alert.alert("Archive failed", (error as Error).message),
  });

  const glb = artifacts.data?.find((a) => a.kind === "mesh" && (a.meta as { format?: string }).format === "glb");
  const cloud = artifacts.data?.find((a) => a.kind === "pointcloud");
  const viewUrl = glb?.url ?? cloud?.url ?? null;
  const shareable = artifacts.data?.filter((a) => a.kind === "mesh" && ["stl", "3mf", "obj", "glb", "ply"].includes((a.meta as { format?: string }).format ?? "")) ?? [];
  const data = job.data;
  const frames = scores.data?.frames ?? [];
  const maxScore = Math.max(1, ...frames.map((f) => f.combinedScore));

  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }}>
      {data && (
        <Panel title={`${data.mode} · ${data.profile} / ${data.objective}`} right={<Text style={{ color: statusColors[data.status] ?? colors.muted, fontSize: 12 }}>{data.status}</Text>}>
          {data.status === "running" && (
            <View style={{ marginBottom: 8 }}>
              <Text style={styles.muted}>{data.currentStage}{data.progress != null ? ` · ${Math.round(data.progress * 100)}%` : ""}</Text>
              <ProgressBar value={data.progress ?? null} />
            </View>
          )}
          {data.error && <Text style={{ color: colors.danger, marginBottom: 8 }}>{data.actionableError ?? data.error}</Text>}
          {(data.stages as StageRecord[]).map((stage) => (
            <View key={stage.name} style={styles.row}>
              <Text style={styles.mono}>{stage.name}</Text>
              <Text style={styles.muted}>{stage.status}{stage.runtimeSeconds != null ? ` · ${stage.runtimeSeconds.toFixed(1)} s` : ""}</Text>
            </View>
          ))}
          <View style={{ marginTop: 10 }}>
            {!terminal.includes(data.status) && <Button label="Cancel" onPress={() => cancel.mutate()} busy={cancel.isPending} />}
            {(data.status === "failed" || data.status === "cancelled") && <Button label="Retry from checkpoint" primary onPress={() => retry.mutate()} busy={retry.isPending} />}
          </View>
        </Panel>
      )}

      {finished && (
        <Panel title="Viewer">
          <View style={{ height: 320, marginBottom: 8 }}>
            <MeshViewer url={viewUrl} colorMode={colorMode} wireframe={wireframe} />
          </View>
          <Chips options={["vertex", "confidence", "provenance"] as const} value={colorMode} onChange={setColorMode} />
          <Chips options={["solid", "wireframe"] as const} value={wireframe ? "wireframe" : "solid"} onChange={(v) => setWireframe(v === "wireframe")} />
          {colorMode === "provenance" && provenanceClasses.slice(0, 8).map((c) => (
            <Text key={c.code} style={{ color: c.color, fontSize: 11 }}>■ <Text style={styles.muted}>{c.label}{c.observed ? " (observed)" : " (not observed)"}</Text></Text>
          ))}
          {colorMode === "confidence" && <Text style={styles.muted}>amber = low confidence → cyan = high</Text>}
        </Panel>
      )}

      {frames.length > 0 && (
        <Panel title={`Frame timeline · ${frames.length} frames`}>
          <ScrollView horizontal>
            <Svg width={Math.max(frames.length * 8, 200)} height={64}>
              {frames.map((frame, index) => {
                const height = Math.max(1, (frame.combinedScore / maxScore) * 60);
                return <Rect key={frame.id} x={index * 8} y={62 - height} width={6} height={height} rx={1} fill={frame.hardRejected ? colors.danger : frame.id === selectedFrame?.id ? "#ffffff" : colors.accent} onPress={() => setSelectedFrame(frame)} />;
              })}
            </Svg>
          </ScrollView>
          <Text style={styles.muted}>Bar height: combined anomaly score. Tap a bar for details.</Text>
          {selectedFrame && (
            <View style={{ marginTop: 6 }}>
              <Text style={styles.mono}>{selectedFrame.id}</Text>
              <Text style={styles.muted}>score {selectedFrame.combinedScore.toFixed(2)} · weight {selectedFrame.weight.toFixed(3)}{selectedFrame.hardRejected ? " · rejected" : ""}</Text>
              {selectedFrame.explanations.map((reason) => <Text key={reason} style={styles.muted}>• {reason}</Text>)}
            </View>
          )}
        </Panel>
      )}

      {finished && (
        <Panel title="Metrics">
          {metrics.data?.filter((m) => !m.name.startsWith("runtime.")).map((metric) => (
            <View key={metric.name} style={styles.row}>
              <Text style={styles.mono}>{metric.name}{metric.isProxy ? " (proxy)" : ""}</Text>
              <Text style={styles.text}>{metric.value != null ? Number(metric.value.toPrecision(4)) : "—"} {metric.unit ?? ""}</Text>
            </View>
          ))}
        </Panel>
      )}

      {finished && (
        <Panel title="Share">
          {shareable.map((artifact) => (
            <Button key={artifact.id} label={`Share ${artifact.relativePath.split("/").pop()}`} onPress={() => artifact.url && shareUrl(artifact.url, artifact.relativePath.split("/").pop()!).catch((e) => Alert.alert("Share failed", (e as Error).message))} />
          ))}
          <Button label="Share .yor project archive" onPress={() => archive.mutate()} busy={archive.isPending} />
        </Panel>
      )}
    </ScrollView>
  );
}
