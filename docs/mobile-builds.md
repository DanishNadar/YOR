# Mobile builds

The app is Expo SDK 58 with Expo Router, in `apps/mobile`.

## Development

```bash
cd packages/shared && npm install
cd ../../apps/mobile && npm install
npx expo start
```

Expo Go may not contain every native module this app uses (expo-gl with R3F, expo-camera recording). Use a development build:

```bash
npx expo run:android      # needs Android Studio + SDK + JDK 17
npx expo run:ios          # needs macOS + Xcode
```

On the login screen, set the server URL:
- Android emulator: `http://10.0.2.2:8000`
- iOS simulator: `http://localhost:8000`
- Physical device: your machine's LAN IP

Add the URL your device uses to `YOR_CORSORIGINS` only if you also run the web build. Native requests are not subject to CORS.

## Installable builds with EAS

```bash
npm install -g eas-cli
eas login
eas build -p android --profile preview      # APK for side-loading (eas.json: buildType apk)
eas build -p android --profile production   # AAB for Play Store
eas build -p ios --profile production       # needs an Apple Developer account
```

## Checks run on the build machine

| Check | Result |
|---|---|
| `npx tsc --noEmit` | passes |
| `npx expo-doctor` | 20/20 checks pass |
| `npx expo export --platform android` | Hermes bytecode bundle (5.8 MB) builds |
| `npx expo export --platform ios` | bundle builds |
| APK build | **BLOCKED** here: no Java/Android SDK on the Windows ARM64 machine, and EAS needs an Expo account login |

The app has **not** been run on a device or emulator. Camera capture, the expo-gl R3F viewer, disk-backed chunk uploads and sharing are therefore unverified at runtime.

## Features

- **Capture:** photos (EXIF-based blur, noise and resolution hints) and video, with an oval head guide in face mode. Gallery import supports multiple selection.
- **Offline drafts:** files are copied into `documentDirectory/drafts/<id>`. Upload state, including `uploadId`, is saved after each part, so uploads resume after an app restart.
- **Upload and plan:** resumable chunks read from disk, then the server recommendation. Mode, profile, objective and video sampling are chosen before launch.
- **Jobs:** status polling, stage list, cancel, and retry from checkpoint.
- **Viewer:** GLB/PLY via R3F native, with vertex, confidence and provenance colouring, wireframe, drag to rotate and pinch to zoom.
- **Timeline:** anomaly bars with tap-for-details. Metrics are shown with proxy labels.
- **Sharing:** exported meshes and `.yor` archives through the system share sheet.
- **Projects:** versions, observation list and progressive refinement.
- **Settings:** server URL, training consent (off by default), sign-out, and account deletion.
