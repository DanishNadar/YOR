import { unwrap } from "@yor/shared";
import { useRouter } from "expo-router";
import { useState } from "react";
import { KeyboardAvoidingView, Platform, Text, View } from "react-native";
import { Button, colors, Field, styles } from "@/components/ui";
import { api, apiBaseUrl, setApiUrl, tokenStore } from "@/lib/api";

export default function LoginScreen() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [server, setServer] = useState(apiBaseUrl());
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      if (server !== apiBaseUrl()) setApiUrl(server);
      if (mode === "register") unwrap(await api().POST("/auth/register", { body: { email, password, displayName: null } }));
      const tokens = unwrap(await api().POST("/auth/login", { body: { email, password } }));
      tokenStore.setTokens(tokens.accessToken, tokens.refreshToken);
      router.replace("/");
    } catch (caught) {
      setError((caught as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined} style={[styles.screen, { justifyContent: "center", padding: 24 }]}>
      <View>
        <Text style={{ color: colors.text, fontFamily: "monospace", fontSize: 20, fontWeight: "600", marginBottom: 4 }}>YOR</Text>
        <Text style={[styles.muted, { marginBottom: 24 }]}>{mode === "login" ? "Sign in to your workspace" : "Create an account"}</Text>
        <Field label="Server" value={server} onChangeText={setServer} autoCapitalize="none" autoCorrect={false} keyboardType="url" />
        <Field label="Email" value={email} onChangeText={setEmail} autoCapitalize="none" keyboardType="email-address" autoComplete="email" />
        <Field label="Password" value={password} onChangeText={setPassword} secureTextEntry autoComplete={mode === "login" ? "current-password" : "new-password"} />
        {error && <Text style={{ color: colors.danger, marginBottom: 10 }}>{error}</Text>}
        <Button label={mode === "login" ? "Sign in" : "Register and sign in"} primary busy={busy} disabled={!email || password.length < (mode === "register" ? 10 : 1)} onPress={submit} />
        <Button label={mode === "login" ? "Create an account" : "I already have an account"} onPress={() => setMode(mode === "login" ? "register" : "login")} />
      </View>
    </KeyboardAvoidingView>
  );
}
