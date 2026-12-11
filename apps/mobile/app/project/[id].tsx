import { useMutation, useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { Link, Stack, useLocalSearchParams, useRouter } from "expo-router";
import { Alert, Pressable, ScrollView, Text, View } from "react-native";
import { Button, colors, Panel, statusColors, styles } from "@/components/ui";
import { api, formatBytes } from "@/lib/api";

export default function ProjectScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const router = useRouter();
  const path = { params: { path: { projectId: id } } };
  const project = useQuery({ queryKey: ["project", id], queryFn: async () => unwrap(await api().GET("/projects/{projectId}", path)) });
  const jobs = useQuery({ queryKey: ["jobs", id], refetchInterval: 5000, queryFn: async () => unwrap(await api().GET("/projects/{projectId}/reconstructions", path)) });
  const versions = useQuery({ queryKey: ["versions", id], queryFn: async () => unwrap(await api().GET("/projects/{projectId}/versions", path)) });
  const observations = useQuery({ queryKey: ["observations", id], queryFn: async () => unwrap(await api().GET("/projects/{projectId}/observations", path)) });

  // Progressive refinement fuses every observation so far against the latest version as prior
  const refine = useMutation({
    mutationFn: async () => unwrap(await api().POST("/projects/{projectId}/refine", { ...path, body: { captureSessionIds: null, profile: "balanced", objective: "visual" } })),
    onSuccess: (job) => router.push(`/job/${job.id}`),
    onError: (error) => Alert.alert("Refinement failed", (error as Error).message),
  });
  const remove = useMutation({
    mutationFn: async () => {
      await api().DELETE("/projects/{projectId}", path);
    },
    onSuccess: () => router.back(),
  });

  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }}>
      <Stack.Screen options={{ title: project.data?.name ?? "Project" }} />
      <Panel title="Reconstructions">
        {jobs.data?.map((job) => (
          <Link key={job.id} href={`/job/${job.id}`} asChild>
            <Pressable style={styles.row}>
              <Text style={styles.text}>{job.mode} · {job.profile}</Text>
              <Text style={{ color: statusColors[job.status] ?? colors.muted, fontSize: 12 }}>{job.status}</Text>
            </Pressable>
          </Link>
        ))}
        <View style={{ marginTop: 10 }}>
          <Button label="Progressive refine with all observations" onPress={() => refine.mutate()} busy={refine.isPending} disabled={!versions.data?.length} />
        </View>
      </Panel>
      <Panel title="Versions">
        {versions.data?.map((version) => (
          <View key={version.id} style={styles.row}>
            <Text style={styles.mono}>v{version.number}</Text>
            <Text style={styles.muted}>{version.observationCount} observations · {version.note}</Text>
          </View>
        ))}
        {versions.data?.length === 0 && <Text style={styles.muted}>No completed versions yet.</Text>}
      </Panel>
      <Panel title={`Observations (${observations.data?.length ?? 0})`}>
        {observations.data?.slice(0, 50).map((observation) => (
          <View key={observation.id} style={styles.row}>
            <Text style={styles.mono} numberOfLines={1}>{observation.filename}</Text>
            <Text style={styles.muted}>{formatBytes(observation.sizeBytes)}</Text>
          </View>
        ))}
      </Panel>
      <Button label="Delete project" danger onPress={() => Alert.alert("Delete project?", "Observations and reconstructions are removed permanently.", [{ text: "Cancel" }, { text: "Delete", style: "destructive", onPress: () => remove.mutate() }])} />
    </ScrollView>
  );
}
