import { useMutation, useQuery } from "@tanstack/react-query";
import { unwrap } from "@yor/shared";
import { useRouter } from "expo-router";
import { useState } from "react";
import { Alert, ScrollView, Switch, Text, View } from "react-native";
import { Button, colors, Field, Panel, styles } from "@/components/ui";
import { api, apiBaseUrl, setApiUrl, tokenStore } from "@/lib/api";

export default function SettingsScreen() {
  const router = useRouter();
  const [server, setServer] = useState(apiBaseUrl());
  const me = useQuery({ queryKey: ["me"], queryFn: async () => unwrap(await api().GET("/auth/me")) });
  const consent = useMutation({ mutationFn: async (trainingConsent: boolean) => unwrap(await api().PATCH("/auth/me/consent", { body: { trainingConsent } })), onSuccess: () => me.refetch() });
  const deleteAccount = useMutation({
    mutationFn: async () => {
      await api().DELETE("/auth/me");
      tokenStore.clear();
    },
    onSuccess: () => router.replace("/login"),
  });

  async function signOut() {
    const refreshToken = tokenStore.getRefreshToken();
    if (refreshToken) await api().POST("/auth/logout", { body: { refreshToken } });
    tokenStore.clear();
    router.replace("/login");
  }

  return (
    <ScrollView style={styles.screen} contentContainerStyle={{ padding: 12 }}>
      <Panel title="Account">
        {me.data && <Text style={[styles.text, { marginBottom: 10 }]}>{me.data.displayName ?? me.data.email}</Text>}
        <Button label="Sign out" onPress={signOut} />
      </Panel>
      <Panel title="Privacy">
        <View style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
          <Text style={[styles.text, { flex: 1 }]}>Allow uploads to be used for model training</Text>
          <Switch value={me.data?.trainingConsent ?? false} onValueChange={(value) => consent.mutate(value)} trackColor={{ true: colors.accent, false: colors.border }} />
        </View>
        <Text style={[styles.muted, { marginBottom: 10 }]}>Off by default. Captures are never used for training or sent to external services without this consent. Facial processing is for geometric reconstruction, not identity recognition.</Text>
        <Button label="Delete account and all data" danger onPress={() => Alert.alert("Delete account?", "All projects, observations and reconstructions are removed permanently.", [{ text: "Cancel" }, { text: "Delete", style: "destructive", onPress: () => deleteAccount.mutate() }])} />
      </Panel>
      <Panel title="Server">
        <Field label="API URL" value={server} onChangeText={setServer} autoCapitalize="none" keyboardType="url" />
        <Button label="Save" onPress={() => setApiUrl(server)} />
      </Panel>
    </ScrollView>
  );
}
