import { useQuery } from "@tanstack/react-query";
import { unwrap, type Job } from "@yor/shared";
import { Link } from "expo-router";
import { Pressable, RefreshControl, ScrollView, Text } from "react-native";
import { colors, Panel, styles } from "@/components/ui";
import { api } from "@/lib/api";

export default function StudioScreen() {
  const completed = useQuery({
    queryKey: ["completed-jobs"],
    queryFn: async () => {
      const projects = unwrap(await api().GET("/projects"));
      const lists = await Promise.all(projects.map(async (project) => (unwrap(await api().GET("/projects/{projectId}/reconstructions", { params: { path: { projectId: project.id } } })) as Job[]).map((job) => ({ ...job, projectName: project.name }))));
      return lists.flat().filter((job) => job.status === "completed").sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    },
  });
  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }} refreshControl={<RefreshControl refreshing={completed.isFetching} onRefresh={() => void completed.refetch()} tintColor={colors.accent} />}>
      <Panel title="Completed reconstructions">
        {completed.data?.length === 0 && <Text style={styles.muted}>Nothing to view yet.</Text>}
        {completed.data?.map((job) => (
          <Link key={job.id} href={`/job/${job.id}`} asChild>
            <Pressable style={styles.row}>
              <Text style={styles.text}>{job.projectName}</Text>
              <Text style={styles.muted}>{job.mode} · {new Date(job.createdAt).toLocaleDateString()}</Text>
            </Pressable>
          </Link>
        ))}
      </Panel>
    </ScrollView>
  );
}
