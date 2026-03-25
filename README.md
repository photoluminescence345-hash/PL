# Thin Film Area Android App (Kivy)

This project packages the thin-film area workflow as a touch-friendly Android app built with Kivy.

## What it does

- loads one image from phone storage
- asks for the number of calibration sets first
- lets you place all calibration points on the same image
- lets you draw a rough film polygon
- refines the film mask using local color/background logic
- asks for film mass in grams
- computes:
  - area in mm²
  - area in cm²
  - areal thickness in µg/cm²
- saves an annotated PNG and a text report

## Touch workflow

- Pan / zoom: normal gestures
- Add point: double-tap while in Calibration or Polygon mode
- Calibration order per set: Origin, Right (10 boxes), Down (10 boxes)

## GitHub Actions auto-build

This repository includes `.github/workflows/android-build.yml`, which builds the Android package on GitHub-hosted Ubuntu runners using Buildozer and uploads the generated files from `bin/` as workflow artifacts.

### How to use the workflow

1. Create a new GitHub repository.
2. Upload all files from this project, including the `.github/workflows` folder.
3. Push to `main` or `master`, or run the workflow manually from the **Actions** tab.
4. Open the workflow run and download the `thinfilm-android-build` artifact.
5. Inside that artifact you will get the generated APK, and possibly an AAB if your Buildozer configuration produces one.

## Build locally instead

Typical local build command:

```bash
buildozer -v android debug
```

## Notes

- The app uses **Kivy + NumPy + Pillow**, not Tkinter or Matplotlib.
- Results are saved into the app's `user_data_dir`.
- The reported value in µg/cm² is an areal mass density. Converting that to physical thickness also requires the film density.
