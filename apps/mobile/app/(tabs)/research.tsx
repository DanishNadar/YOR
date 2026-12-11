import { useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { RefreshControl, ScrollView, Text, View } from "react-native";
import { colors, Panel, statusColors, styles } from "@/components/ui";
import { api } from "@/lib/api";

interface ExperimentEntry {
  id: string;
  name: string;
  status: string;
  results: { rows?: Record<string, unknown>[]; error?: string } | null;
}

// Experiments are configured from the web Research page or the CLI; mobile shows their results
export default function ResearchScreen() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: async () => unwrap(await api().GET("/experiments")) as unknown as ExperimentEntry[] });
  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }} refreshControl={<RefreshControl refreshing={experiments.isFetching} onRefresh={() => void experiments.refetch()} tintColor={colors.accent} />}>
      {experiments.data?.length === 0 && <Text style={styles.muted}>No experiments. Create one from the web Research page or `yor ablate`.</Text>}
      {experiments.data?.map((experiment) => (
        <Panel key={experiment.id} title={experiment.name} right={<Text style={{ color: statusColors[experiment.status] ?? colors.muted, fontSize: 12 }}>{experiment.status}</Text>}>
          {experiment.results?.error && <Text style={{ color: colors.danger }}>{experiment.results.error}</Text>}
          {experiment.results?.rows?.map((row) => (
            <View key={`${row.variant}-${row.seed}`} style={styles.row}>
              <Text style={styles.mono}>{String(row.variant)} · seed {String(row.seed)}</Text>
              <Text style={styles.muted}>
                {String(row.status)}
                {typeof row["sfm.meanReprojectionErrorPx"] === "number" ? ` · ${(row["sfm.meanReprojectionErrorPx"] as number).toFixed(3)} px` : ""}
                {typeof row.giyProxy === "number" ? ` · GIY proxy ${(row.giyProxy as number).toFixed(3)}` : ""}
              </Text>
            </View>
          ))}
        </Panel>
      ))}
    </ScrollView>
  );
}
