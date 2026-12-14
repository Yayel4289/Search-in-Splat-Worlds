# Search in Splat Worlds - Integrated Project 

## Introduction
In many applications, such as visual tourism and gaming, we sometimes need to immerse ourselves in the real 3D word, where we can interact with our surroundings. However, recovering 3D points is not straightforward, as we often have only 2D images of a scene. This limitation thus raises an important challenge : how can we recover the 3D points of a scene from 2D images captured from multiple viewpoints? This is the question addressed in this first part.

## Search scenes and 3DGS reconstruction

### Designing and Capturing the scenes

#### Designing the search task
The first step was to design the environments where the searches would operate: the scenes. Such spaces are composed of objects that can be:
- The **target**, i.e. the item to retrieve.
- A **distractor**, i.e. objects that are meant to parasite the search. The more similar these are to the target (w.r.t. shape, color, ...), the more difficult the task would be.

We had to make two layouts A (resp. B) with 6 to 8 objects (resp. 20 to 25 objects), and for each layout there had to be a scene with the target (Target Present, TP) and another without (Target Absent, TA). For the layout A, we chose a *keyboard* and for the layout B, a *mouse*. The four scenes are summarized in the table below: 
|  | Target Present (TP) | Target Absent (TA) |
|---------------|:------------:|:-------:|
| Layout A: <br> &bullet; low clutter (6-8 objects) <br> &bullet; target: *keyboard* | A-TP | A-TA |
| Layout B: <br> &bullet; high clutter (20-25 objects) <br> &bullet; target: *mouse* | B-TP | B-TA |

#### Capturing the scenes
In order to reconstruct the scenes, we needed to capture 150 to 300 sharp
camera poses all around the layouts, and then provide them to COLMAP (see next
section). In order to do this, we recorded the scenes while slowly walking
around them and gradually changing levels to capture the most amount of
information about the objects' shape as possible. 

### Recovering the camera poses with COLMAP
Among the multiple 3D reconstruction algorithms that have been developed, [COLMAP](https://colmap.org/) is one of the most widely used. This section presents an overview of the theory behind this algorithm.

#### Theory behind COLMAP
COLMAP is an open-source tool designed for advanced **Incremental Structure-from-Motion (SfM)** and **Multi-View Stereo (MVS)** reconstruction tasks. In this project, we are only interested in the SfM pipeline, which consists of two main steps: **Correspondance Search** and **Incremental Reconstruction**.

##### Correspondance Search
This first stage is divided in three main tasks:

- **Feature Extraction:** For each image, SfM extracts a set of distinctive points of interest that should be invariant to geometric transformations such as rotation and scaling. For this purpose, the SIFT descriptor is typically used, although other descriptors can also be considered.
  
- **Feature Matching:** The extracted features in the previous stage are then matched across images using a similarity metric that compares their appearance. This process yields a set of image pairs containing corresponding features.

- **Geometric verification:** This last task ensures that the corresponding features map the same point by estimating a valid transformation that maps features points between image pairs. Its output is a graph composed of images as nodes and verified image pairs as edges.

##### Incremental Reconstruction
The goal of this second stage is to incrementally reconstruct the scene (3D points and camera poses).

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

### Training the original 3DGS implementation

#### Theory behind the Gaussian Splatting

##### Core Idea
The core idea of the 3-Dimensional Gaussian Splatting (3DGS) is to represent the
scene as a set of $ N $ 3D Gaussians, defined as follow:
\[
    \mathcal{G} = \bigl\{(\mathcal{N}(\mu_i, \boldsymbol{\Sigma}_i), \alpha_i, c_i)\bigr\}_{i=1}^N,
\]
with the above parameters being:
- Position $ \boldsymbol{\mu} $: The mean of the Gaussian,
- Covariance Matrix $ \boldsymbol{\Sigma} $: Its shape and orientation,
- Color $ \boldsymbol{c} $: Its appearance (represented by Spherical Harmonics),
- Opacity $ \boldsymbol{\alpha} $: Its transparency value.

In order to render them on a 2D plane, the Gaussians are *splatted* via *rasterization*, which consists of:
- 1. projecting the 3D Gaussians onto a 2D plane,
- 2. sorting them based on their distance from the (supposed) camera position,
- 3. blending their colors and opacities to get a color for each pixel. 

##### Training
Here is the training pipeline:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gs_training_dark.svg">
  <img src="assets/gs_training.svg" alt="Pipeline 3D Gaussian Splatting" width="100%">
</picture>

The SfM points come from COLMAP and allow to build the first 3D Gaussians.

##### Depth maps

#### Training in practice 

#### Results
