# ISR_GISAXS_analysis
Full analysis of real-time GISAXS data from Hutch D 4-ID ISR beamline at NSLS-II

**Compatible with the environment and the requirement of the [NSLS-II Jupyter Hub](https://jupyter.nsls2.bnl.gov/hub/spawn) as of Oct. 2026**\
Designed for the realtime GISAXS data (hdf5) acquired from the *In situ* Endstation (Hutch D) of [NSLS-II 4-ID (ISR) Beamline](https://www.bnl.gov/nsls2/beamlines/beamline.php?r=4-ID)

## Functions for the realtime GISAXS analysis of ISR data, including:
- Make a movie from the detector images
- Intensity vs time (I<sub>0</sub> vs t) and direct beam (I<sub>0</sub>) normalization
- Track the movement of the Yoneda in q<sub>z</sub>
- I vs q<sub>//</sub> at different times
- Fit I vs q<sub>//</sub> with a power law function (optional)
- I vs t for different q<sub>//</sub> and fit with an exponential function
- <u>Growth Rate (R) extraction:</u> R vs q<sub>//</sub> from the exponential fitting parameters of I vs t

## To use:
1. `./examples/` includes a Jupyter Notebook as the main analysis pipeline
2. `./examples/Run6_50deg/Results/` includes the analysis results from the main analysis pipeline
3. `./ISR_func/` includes all the Python functions developed for the main analysis pipeline
