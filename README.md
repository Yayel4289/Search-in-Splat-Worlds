# Search in Splat Worlds - Integrated Project 

## Intro


## Search scenes and 3DGS reconstruction

### Recovering the camera poses with COLMAP
In many applications, such as visual tourism and gaming, we sometimes need embed himself into the real 3D word, in which we can done a lot of things. However, recovering the 3D points is not straightforward as we often have only 2D images of a scene. This limitation thus leads an important challenge : how can we recover the 3D points of a scene from 2D images captured from multiple viewpoints?

Among the multiple 3D reconstruction algorithms developed, the COLMAP algorithm is one of the most used. This section presents an overview of the theory behind this algorithm.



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
