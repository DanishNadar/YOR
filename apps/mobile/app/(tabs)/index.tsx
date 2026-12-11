import { useQuery } from "@tanstack/react-query";
import { unwrap, type Job } from "@yor/shared";
import { Link, useFocusEffect } from "expo-router";
import { useCallback, useState } from "react";
import { Pressable, RefreshControl, ScrollView, Text, View } from "react-native";
import { Button, colors, Panel, ProgressBar, statusColors, styles } from "@/components/ui";
import { api } from "@/lib/api";
import { listDrafts, type Draft } from "@/lib/drafts";

export default function HomeScreen() {
  const [drafts, setDrafts] = useState<Draft[]>([]);
  useFocusEffect(useCallback(() => setDrafts(listDrafts()), []));
  const jobs = useQuery({
    queryKey: ["home-jobs"],
    refetchInterval: 5000,
    queryFn: async () => {
      const projects = unwrap(await api().GET("/projects"));
      const lists = await Promise.all(projects.slice(0, 10).map(async (project) => (unwrap(await api().GET("/projects/{projectId}/reconstructions", { params: { path: { projectId: project.id } } })) as Job[]).map((job) => ({ ...job, projectName: project.name }))));
      return lists.flat().sort((a, b) => b.createdAt.localeCompare(a.createdAt)).slice(0, 12);
    },
  });

  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }} refreshControl={<RefreshControl refreshing={jobs.isFetching} onRefresh={() => void jobs.refetch()} tintColor={colors.accent} />}>
      <Link href="/capture" asChild>
        <Pressable style={[styles.button, styles.buttonPrimary]}>
          <Text style={styles.buttonText}>New capture</Text>
        </Pressable>
      </Link>
      {drafts.some((d) => d.items.some((item) => !item.observationId)) && (
        <Panel title="Offline drafts">
          {drafts.filter((d) => d.items.some((item) => !item.observationId)).map((draft) => (
            <View key={draft.id} style={styles.row}>
              <Text style={styles.text}>{draft.projectName}</Text>
              <Text style={styles.muted}>{draft.items.filter((i) => !i.observationId).length} pending</Text>
            </View>
          ))}
          <Text style={[styles.muted, { marginTop: 6 }]}>Open Capture to upload pending drafts.</Text>
        </Panel>
      )}
      <Panel title="Recent reconstructions">
        {jobs.isError && <Text style={{ color: colors.danger }}>{(jobs.error as Error).message}</Text>}
        {jobs.data?.length === 0 && <Text style={styles.muted}>No reconstructions yet.</Text>}
        {jobs.data?.map((job) => (
          <Link key={job.id} href={`/job/${job.id}`} asChild>
            <Pressable style={{ paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: colors.border }}>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Text style={styles.text}>{job.projectName}</Text>
                <Text style={{ color: statusColors[job.status] ?? colors.muted, fontSize: 12 }}>{job.status}</Text>
              </View>
              <Text style={styles.muted}>{job.mode} · {job.currentStage ?? "queued"}</Text>
              {job.status === "running" && <ProgressBar value={job.progress ?? null} />}
            </Pressable>
          </Link>
        ))}
      </Panel>
      <Button label="Refresh" onPress={() => jobs.refetch()} />
    </ScrollView>
  );
}
