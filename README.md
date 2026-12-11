# Search in Splat Worlds - Integrated Project 

## Intro


## Search scenes and 3DGS reconstruction

### Recovering the camera poses with COLMAP
In many applications, such as visual tourism and gaming, we sometimes need to immerse ourselves in the real 3D word, where we can interact with our surroundings. However, recovering 3D points is not straightforward, as we often have only 2D images of a scene. This limitation thus raises an important challenge : how can we recover the 3D points of a scene from 2D images captured from multiple viewpoints?

Among the multiple 3D reconstruction algorithms that have been developed, [COLMAP](https://colmap.org/) is one of the most widely used. This section presents an overview of the theory behind this algorithm.

#### The theory behind COLMAP
COLMAP is an open source tool designed for advanced Structure from Motion (SfM) and Multi View Stereo (MVS) reconstruction tasks. In this section, we are only interested in the SfM pipeline, which consists of three main steps:
- **Feature Extraction:** For each image, SfM extracts a set of unique points of interest which should be invariant under geometric transformation such as rotation and scaling. For this purpose, the SIFT descriptor is typically used but others descriptors can be considered.
- **Feature Matching:** The extracted features in the previous stage are then match across images by using a similarity metric that compares their appearance to form a set composed of pair of images with corresponding features. 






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
