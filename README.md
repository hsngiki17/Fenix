# Fenix

*We investigate how fast you can scan drill cores before it affects mineral identification accuracy.*  
In collaboration with **TerraCore**.

> **Impact of variable frame rate on downstream hyperspectral image processing tasks: denoising and clustering**

## Motivation

Scanning drill cores fast means increased throughput and reduced costs, but that usually comes at the cost of decreased mineral identification accuracy. We provide the quantitative framework around it.

## Data

- We are provided with **4 drill core scans** of the same core tray, each at an increasing frame rate.
- The scans are acquired using Specim's **AisaFENIX** hyperspectral camera and the **SisuROCK** workstation scanning system.
- Generally, a camera's frame rate is set in proportion to the scanner's scanning speed to ensure the desired square pixels.

## Camera

AisaFENIX is a single optics, dual spectrograph hyperspectral camera that captures the electromagnetic spectrum in the VNIR and SWIR ranges:

| Range | Detector |
|---|---|
| VNIR | CMOS |
| SWIR | Stirling-cooled MCT |

## Method

At the center of this study, there are 5 steps:

1. **Pre-processing:** a pipeline specific to the single optics, dual detector architecture of AisaFENIX.
2. **Noise and blur estimation:** two quantities we expect to increase with frame rate.
3. **Synthetic noise modelling:** a meticulous approach for the denoising study, using dark and white calibration frames and image estimators, guided by the physics of the CMOS and MCT detectors, respectively.
4. **Denoising:** use of model-based and hybrid denoisers.
5. **Clustering:** an unsupervised approach to detect minerals.

## Results

We show that an increase in frame rate essentially does not limit mineral identification:

- **Noise** stays flat.
- **Blur** remains under one pixel.
- Hence, the same **minerals** are found at every frame rate, within ±<x> % accuracy.

> **Recommendation:** use the maximum **53 Hz** for maximum throughput at the current integration time settings.

## Limitation

What limits the scanning itself, and eventually the downstream tasks, is the **fixed integration time**. By theory alone, you cannot go past 53 Hz with the same fixed integration times without losing much of the spectral bands/information.

At 53 Hz (one frame every 19 ms):

| Detector | Integration time | Idle time per frame |
|---|---|---|
| VNIR | 13 ms | about 6 ms |
| SWIR | 17 ms | about 2 ms |

This is not sufficient to read out all **448** spectral bands.

## Repository

```
Pre-Processing/                        pipeline, diagnostics, fenix_core.py
Degradation/Noise Estimation/          calibration frames, image estimators, noise_core.py
Denoising/Synthetic Noise Modelling/   synthetic cubes, synth_core.py
```

The notebooks run on Kaggle. Tests need no data:

```
python "Degradation/Noise Estimation/test_image_estimators.py"
python "Denoising/Synthetic Noise Modelling/test_synth_core.py"
```

## License

MIT
