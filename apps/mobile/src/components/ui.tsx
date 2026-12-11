import type { ReactNode } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View, type TextInputProps, type ViewStyle } from "react-native";

export const colors = {
  background: "#121417",
  surface: "#181b1f",
  surfaceRaised: "#1f2328",
  border: "#2f353d",
  text: "#e3e6ea",
  muted: "#8a93a0",
  accent: "#2f7fd8",
  cyan: "#2bb3c0",
  amber: "#e0a030",
  danger: "#d4533b",
  ok: "#3fa66b",
};

export const statusColors: Record<string, string> = { completed: colors.ok, running: colors.accent, queued: colors.muted, failed: colors.danger, cancelled: colors.amber };

export function Panel({ title, right, children, style }: { title?: string; right?: ReactNode; children: ReactNode; style?: ViewStyle }) {
  return (
    <View style={[styles.panel, style]}>
      {title && (
        <View style={styles.panelHeader}>
          <Text style={styles.panelTitle}>{title.toUpperCase()}</Text>
          {right}
        </View>
      )}
      <View style={{ padding: 12 }}>{children}</View>
    </View>
  );
}

export function Button({ label, onPress, primary, danger, disabled, busy }: { label: string; onPress: () => void; primary?: boolean; danger?: boolean; disabled?: boolean; busy?: boolean }) {
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled || busy}
      style={({ pressed }) => [styles.button, primary && styles.buttonPrimary, (disabled || busy) && { opacity: 0.45 }, pressed && { opacity: 0.7 }]}
      accessibilityRole="button"
    >
      {busy ? <ActivityIndicator color={colors.text} size="small" /> : <Text style={[styles.buttonText, danger && { color: colors.danger }]}>{label}</Text>}
    </Pressable>
  );
}

export function Field(props: TextInputProps & { label: string }) {
  return (
    <View style={{ marginBottom: 10 }}>
      <Text style={styles.label}>{props.label}</Text>
      <TextInput placeholderTextColor={colors.muted} {...props} style={[styles.input, props.style]} />
    </View>
  );
}

export function Chips<T extends string>({ options, value, onChange }: { options: readonly T[]; value: T; onChange: (value: T) => void }) {
  return (
    <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 6, marginBottom: 10 }}>
      {options.map((option) => (
        <Pressable key={option} onPress={() => onChange(option)} style={[styles.chip, option === value && { borderColor: colors.accent, backgroundColor: "#1d3550" }]}>
          <Text style={{ color: option === value ? colors.text : colors.muted, fontSize: 12 }}>{option}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export function ProgressBar({ value, color = colors.accent }: { value: number | null; color?: string }) {
  return (
    <View style={{ height: 4, borderRadius: 2, backgroundColor: colors.border, overflow: "hidden" }}>
      {value == null ? <View style={{ width: "30%", height: 4, backgroundColor: color, opacity: 0.5 }} /> : <View style={{ width: `${Math.round(value * 100)}%`, height: 4, backgroundColor: color }} />}
    </View>
  );
}

export const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  panel: { backgroundColor: colors.surface, borderColor: colors.border, borderWidth: 1, borderRadius: 6, marginBottom: 12 },
  panelHeader: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", paddingHorizontal: 12, paddingVertical: 8, borderBottomWidth: 1, borderBottomColor: colors.border },
  panelTitle: { color: colors.muted, fontSize: 11, letterSpacing: 0.8 },
  button: { flexDirection: "row", justifyContent: "center", alignItems: "center", borderWidth: 1, borderColor: colors.border, backgroundColor: colors.surfaceRaised, borderRadius: 4, paddingVertical: 10, paddingHorizontal: 14, marginBottom: 8 },
  buttonPrimary: { backgroundColor: colors.accent, borderColor: "#1f63b3" },
  buttonText: { color: colors.text, fontSize: 14, fontWeight: "500" },
  label: { color: colors.muted, fontSize: 12, marginBottom: 4 },
  input: { backgroundColor: colors.surfaceRaised, borderColor: colors.border, borderWidth: 1, borderRadius: 4, color: colors.text, paddingHorizontal: 10, paddingVertical: 8, fontSize: 14 },
  chip: { borderWidth: 1, borderColor: colors.border, borderRadius: 4, paddingHorizontal: 10, paddingVertical: 6 },
  text: { color: colors.text, fontSize: 14 },
  muted: { color: colors.muted, fontSize: 12 },
  mono: { color: colors.text, fontFamily: "monospace", fontSize: 12 },
  row: { flexDirection: "row", justifyContent: "space-between", alignItems: "center", paddingVertical: 6, borderBottomWidth: StyleSheet.hairlineWidth, borderBottomColor: colors.border },
});
