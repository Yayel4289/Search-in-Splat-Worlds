# Search in Splat Worlds - Integrated Project 

## Intro

## WP1
We used [https://www.frametoolkit.com/](https://www.frametoolkit.com/) to extract frames from scenes videos

### COLMAP Execution

We used the release 4.2 during our experiments. This release is available on the GitHub repository of COLMAP.

These issues have been encountered:
 - The SiftExtraction.use_gpu was an unrecognised uption so we replaced it by the FeatureExtraction.use_gpu
 - The SiftMatching.use_gpu was also replaced by the FeatureMatching.use_gpu

The command line to run COLMAP in python is:

```bash
python convert.py -s ..\..\VPSS\data\scenes\layoutA\TP --colmap_executable "..\..\colmap-x64-windows-cuda\bin\colmap.exe".
```
