# Fenix

*We investigate how fast can you scan drill cores before it affects mineral identification accuracy.*  
(in collaboration with *TerraCore*)

"*Imapct of vaiable frame rate on dowsntream hypserpectral image processing tasks; denoising and clustering*"

Scanning drill cores fast means increased throughput and reduced costs, but that usually comes at the cost of decresed mineral identification accuracy. We provide the quantitative framework around it.

We are provided with *4 drill core scans* of the same *core tray* , each at an increasing frame rate.  
The scan are accquired using Specim's *AsiaFenix* Hyperspectral camera and the SiSuRock workstation scanning system.  
*Generally,* a camera's frame rate is set in proportion to the scanner's scanning speed to ensure desired *Square* pixels.

*AsiaFenix* is a single optics, dual spectrograph hyperspectral camera that captures eletromagnetic spectrum in the VNIR, SWIR range;  
*VNIR* using its *CMOS detector*.  
*SWIR* using its Stirling Cooled *MCT* detector.

At the center of this study, there are 5 steps:

1. A pre-processing pipeline specific to the architecture of *Single optics, dual detector*  AsiaFenix.
2. *Noise* and *Blur* estimation, two quantities we infer to increase with increase in frame rate.
3. A meticulous *sythetic noise modelling* approach for the denoising study;
- *Noise modelling* using *dark, white calibration frames* and *image estimators*, guided by theory/physics of CMOS and MCT detectors, respectively.
4. Use of *model* based and *hybrid* denoisers.
5. An *unspervised* clustering apporach to detect minerals.

We *show* that increase in frame rate essentially does not limit mineral identification; *Noise* stays flat and *blur* remains under one pixel. Hence, the same *minerals* are found at at every *frame rate* within +- accuracy.

*We reccomend to use the maximum 53 Hz for maximum throughput within the current *integration times* setting.

What limits, however, the scanning itself and eventually the downstream tasks, is the *fixed integration times*. By *theory* alone, you cannot go past *53 Hz* with the same *fixed* integration times, without loosing much of the spectral bands/information.

"53 Hz: 13 ms *VMIR* , 17ms *SWIR*" corresponds to *x* idle time, not sufficient to read all *448* spectral bands.
