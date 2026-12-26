# Fenix

*How fast can you scan drill cores before mineral identification suffers?*  
In collaboration with **TerraCore**.

> **Impact of variable frame rate on downstream hyperspectral tasks: denoising and clustering.**

Scanning faster raises throughput and cuts cost, but it usually lowers mineral identification accuracy. This project measures that trade-off.

## Data

Four scans of the **same core tray**, each at a higher frame rate, taken with Specim's **AisaFENIX** hyperspectral camera on a SisuROCK scanning workstation.

| Scan | Frame rate |
|---|---|
| Core 30 | 26.5 Hz |
| Core 40 | 35.2 Hz |
| Core 50 | 43.9 Hz |
| Core 60 | 52.6 Hz |

The frame rate is set in proportion to the scanning speed, so the pixels stay square.  
AisaFENIX is a single-optics, dual-spectrograph camera covering 448 bands:

- **VNIR** (bands 0–173): CMOS detector
- **SWIR** (bands 174–447): Stirling-cooled MCT detector

## Pipeline

```mermaid
flowchart LR
    A[Raw scans] --> B[1 Pre-processing] --> C[2 Noise and blur estimation] --> D[3 Synthetic noise] --> E[4 Denoising] --> F[5 Clustering] --> G[Minerals]
```

1. **Pre-processing** built for the single-optics, dual-detector design.
2. **Noise and blur estimation**, the two quantities expected to grow with frame rate.
3. **Synthetic noise modelling**, from dark and white calibration frames and image estimators, following the physics of each detector (CMOS and MCT).
4. **Denoising** with model-based and hybrid denoisers.
5. **Unsupervised clustering** to find the minerals.

## Result

Frame rate does not limit mineral identification: **noise stays flat** and **blur stays under one pixel**, so the same minerals are found at every frame rate (within ±&lt;x&gt; %).

**Recommendation:** scan at the maximum **53 Hz** for the highest throughput at the current integration times.

## The real limit

The limit is the **fixed integration time**, not the frame rate. At 53 Hz each frame lasts 19 ms:

| Detector | Integration | Time left to read out |
|---|---|---|
| VNIR | 13 ms | 6 ms |
| SWIR | 17 ms | 2 ms |

That is not enough to read all 448 bands, so going past 53 Hz without shorter integration times would lose spectral bands.

## Repository

```
Pre-Processing/                   pipeline, diagnostics, fenix_core.py
Degradation/Noise Estimation/     calibration frames, image estimators, noise_core.py
Denoising/Synthetic Noise Modelling/   synthetic cubes, synth_core.py
```

The notebooks run on Kaggle. Tests need no data:

```
python "Degradation/Noise Estimation/test_image_estimators.py"
python "Denoising/Synthetic Noise Modelling/test_synth_core.py"
```

## License

MIT
