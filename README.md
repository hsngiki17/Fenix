# Fenix

*We investigate how fast you can scan drill cores before it affects mineral identification accuracy.*  
(in collaboration with *TerraCore*)

"*Impact of variable frame rate on downstream hyperspectral image processing tasks: denoising and clustering*"

## Motivation
Scanning drill cores fast means increased throughput and reduced costs, but that usually comes at the cost of decreased mineral identification accuracy. We provide the quantitative framework around it.

## Approach
We are provided with *4 drill core scans* of the same *core tray*, each at an increasing frame rate.  
The scans are acquired using Specim's *AisaFENIX* hyperspectral camera and the SisuROCK workstation scanning system.  
*Generally,* a camera's frame rate is set in proportion to the scanner's scanning speed to ensure the desired *square* pixels.

*AisaFENIX* is a single optics, dual spectrograph hyperspectral camera that captures the electromagnetic spectrum in the VNIR and SWIR ranges:  
*VNIR* using its *CMOS detector*.  
*SWIR* using its Stirling-cooled *MCT* detector.

At the center of this study, there are 5 steps:

1. A pre-processing pipeline specific to the *single optics, dual detector* architecture of AisaFENIX.
2. *Noise* and *blur* estimation, two quantities we expect to increase with frame rate.
3. A meticulous *synthetic noise modelling* approach for the denoising study:
   - *Noise modelling* using *dark and white calibration frames* and *image estimators*, guided by the physics of the CMOS and MCT detectors, respectively.
4. Use of *model*-based and *hybrid* denoisers.
5. An *unsupervised* clustering approach to detect minerals.

We *show* that an increase in frame rate essentially does not limit mineral identification; *noise* stays flat and *blur* remains under one pixel. Hence, the same *minerals* are found at every *frame rate* within ±<x> % accuracy.

*We recommend using the maximum 53 Hz for maximum throughput at the current integration time settings.*

What limits the scanning itself, and eventually the downstream tasks, is the *fixed integration time*. By *theory* alone, you cannot go past *53 Hz* with the same *fixed* integration times without losing much of the spectral bands/information.

"53 Hz: 13 ms *VNIR*, 17 ms *SWIR*" leaves only about 6 ms (VNIR) and 2 ms (SWIR) of idle time per 19 ms frame, not sufficient to read out all *448* spectral bands.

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
