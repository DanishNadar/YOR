import { useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { Link } from "expo-router";
import { Pressable, RefreshControl, ScrollView, Text } from "react-native";
import { colors, Panel, styles } from "@/components/ui";
import { api } from "@/lib/api";

export default function ProjectsScreen() {
  const projects = useQuery({ queryKey: ["projects"], queryFn: async () => unwrap(await api().GET("/projects")) });
  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }} refreshControl={<RefreshControl refreshing={projects.isFetching} onRefresh={() => void projects.refetch()} tintColor={colors.accent} />}>
      <Panel title="Projects">
        {projects.isError && <Text style={{ color: colors.danger }}>{(projects.error as Error).message}</Text>}
        {projects.data?.length === 0 && <Text style={styles.muted}>No projects yet. Start one from Capture.</Text>}
        {projects.data?.map((project) => (
          <Link key={project.id} href={`/project/${project.id}`} asChild>
            <Pressable style={styles.row}>
              <Text style={styles.text}>{project.name}</Text>
              <Text style={styles.muted}>{project.subjectType}</Text>
            </Pressable>
          </Link>
        ))}
      </Panel>
    </ScrollView>
  );
}
