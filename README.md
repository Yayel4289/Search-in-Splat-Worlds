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
COLMAP is an open-source tool designed for advanced **Incremental Structure-from-Motion (SfM)** and **Multi-View Stereo (MVS)** reconstruction tasks. In this project, we are only interested in the SfM pipeline, which consists of two main steps: **Correspondence Search** and **Incremental Reconstruction**, as seen in the following figure ([Schönberger and Frahm, 2016](#ref-Schonberger_2016_CVPR)).

<p align="center">
  <img width="1567" height="314" alt="Screenshot 2026-12-14 100455" src="https://github.com/user-attachments/assets/79af2fb9-e59b-49a4-b29f-19cad676518f" />
  <br>
  <em>Incremental SfM pipeline.</em>
</p>



##### Correspondence Search
This first stage is divided in three main tasks:

- **Feature Extraction:** For each image, SfM detects a set of distinctive keypoints and describes each one with a descriptor that summarizes the local appearance around it. These features should be robust to change such as rotation and scaling. For this reason, SIFT is typically used, although other descriptors can be considered.
  
- **Feature Matching:** The descriptors are then compared across images using a similarity measure (typically the Euclidean distance between descriptors). This process yields a set of candidate image pairs containing corresponding features.

- **Geometric verification:** Since the previous matching relies only on appearance, some correspondences may be wrong, as two different places in the same scene may be similar. The goal of this step is therefore to filter them out by estimating, with RANSAC, a geometric model that is consistent with the positions of the matched points in the two images. In our scenes, the camera moves around the objects, so the relevant model is the epipolar geometry. A pair is kept only if enough correspondances are consistent with the estimated model (15 inlier correspondences by default). The output of this stage is a scene graph composed of images as nodes and verified image pairs as edges.

##### Incremental Reconstruction
The goal of this second stage is to incrementally reconstruct the scene (3D points and camera poses). To this end, COLMAP performs the following tasks:

- **Initialization:** The model is initialized with a suitable verified image pair, typically one with many correspondences. This step is critical, since the resulting 3D points heavily depends on it. The relative pose of the two cameras is already known from geometric verification, so the first 3D points are recovered by triangulation.

- **Image registration:** A new image is then added to the model by estimating its camera pose from 2D-3D correspondences (a PnP problem solved with RANSAC). The next image is typically the one that sees the most reconstructed 3D points, as this makes the pose estimation more reliable.

- **Triangulation:** Once a new image is registered, new 3D points are recovered from their 2D observations and added to the model.

- **Bundle Adjustment:** Since errors accumulates as images are added, the camera poses and 3D points are jointly refined by minimizing the reprojection error, which is the distance between each observed 2D point and the projection of its 3D point.

These steps are repeated until no more images can be registered.  

We used [https://www.frametoolkit.com/](https://www.frametoolkit.com/) to extract frames from scenes videos

#### COLMAP Execution

To train COLMAP, we used the `convert.py` script of the [3DGS repository](https://github.com/graphdeco-inria/gaussian-splatting). We also used the release 4.2 available on the [original GitHub repository](https://github.com/colmap), which provides a GUI to visualize the recovered 3D point cloud. 

The command line to run COLMAP in python is:

```bash
python convert.py -s ..\..\VPSS\data\scenes\layoutA\TP --colmap_executable "..\..\colmap-x64-windows-cuda\bin\colmap.exe".
```
where `-s / --source_path` is the location of the input images and `--colmap_executable` is the path to the COLMAP executable.

#### Results
The following video shows how COLMAP recovers the 3D points. Each red pyramid represents the pose of a registered camera.

https://github.com/user-attachments/assets/d79ac824-cf5d-4dcd-9caf-c1e5c902f985

The following video illustrates a tour around this sparse 3D point cloud.

https://github.com/user-attachments/assets/88758e7b-552a-490b-9db0-ff7591b23c27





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
<img width="100%" alt="Rasterization" src="https://github.com/user-attachments/assets/272e3b54-98ac-4ad0-90c7-49e255088ec6" />

##### Training
Here is the training pipeline ([Kerbl et al., 2023](#ref-kerbl20233dgaussiansplattingrealtime)):

<img width="100%" alt="3DGS Training Pipeline" id="training-pipeline" src="https://github.com/user-attachments/assets/52ae611f-b748-4c23-8b7d-d8d80fabed23" />

The SfM points come from COLMAP and allow to build the first 3D Gaussians. They are then projected (rasterized) in 2D with the point of view of camera poses from the [COLMAP section](#recovering-the-camera-poses-with-colmap). This step is parallelizable, since the camera poses can be reconstructed from tiny rasterized tiles, giving the name *Differentiable Tile Rasterizer*. Next, the assembled images are compared to the ground truth images via a combined loss:
\[
    L = (1 - \lambda) L_1 + \lambda L_{\text{D-SSIM}}
\]
where $ \lambda \in [0,1] $ ($ 0.2 $ by default) is an hyperparameter managing the tradeoff between:
- $ \displaystyle{L_1 = \frac{1}{|\Omega|} \sum_{p \in \Omega} ||\hat{I}(p) - I(p)||_1} $, the Pixel-wise Photometric Loss.
    - $ \hat{I} $ (resp. $ I $) represents the reconstructed image (resp. ground truth image),
    - $ \Omega $ is the set containing all the pixels for both images.

- $ \displaystyle{L_{\text{SSIM}} = \frac{1 - SSIM(I, \hat{I})}{2}} $, the Differentiable Structural Similarity (D-SSIM).
    - [$SSIM$ Formula](https://en.wikipedia.org/wiki/Structural_similarity)

After computing the loss, the backpropagation can operate and is used to:
- optimize the parameters described in the [Core Idea section](#core-idea),
- adapt the number of Gaussians (in *Adaptive Density Control*).

##### Depth Maps
The training can be even more efficient with *Depth Maps* generated from the SfM points, carrying the information of depth arount the treated space: this is especially useful for the rasterization when the Gaussians have to be sorted. The objective function becomes:
\[
    L = (1 - \lambda) L_1 + \lambda L_{\text{D-SSIM}} + \lambda_{\text{depth}} L_{\text{depth}}
\]
where $ \lambda_{\text{depth}} \in [0,1] $ is an hyperparameter managing $ L_{\text{depth}} $, the loss linked to the depth maps. The computation process of depth maps and $ L_{\text{depth}} $ used in the training can be found in the paper [Depth Anything V2 (Yang et al., 2024)](ref-yang2024depthv2).

#### Training in practice 
We first installed the repository containing the original 3DGS implementation: [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting), provided with the paper of reference [3D gaussian splatting for real-time radiance field rendering (Kerbl et al., 2023)](#ref-kerbl20233dgaussiansplattingrealtime). An installation guide is available on the repository's page. Then, we cloned the [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) repository, provided with the eponym paper. A user guide is also available on the presentation page.

Then, we were able to:
- generate depth maps with the following commands (in the Depth Anything V2 directory):
```bash
python run.py --encoder vitl --pred-only --grayscale \ 
    --img-path path/to/images/ 
    --outdir path/to/depth/maps/ # preprocessing of camera poses
python utils/make_depth_scale.py \ 
    --base_dir path/to/scene/ \ 
    --depths_dir path/to/depth/maps/
```
- train our 3DGS models on each scene using:
```bash
python train.py \ 
    -s path/to/scene/ \ # mandatory flags
    -m path/to/new/model \ 
    -d path/to/depth/maps \ # optional flags
    --iterations 30000 \ 
    --save_iterations 500 1000 2000 3000 5000 7000 10000 15000 20000 25000 30000 \ 
    --test_iterations 1000 3000 7000 15000 30000 \ 
    --checkpoint_iterations 7000 15000 30000 \ 
    --eval
```

#### Results
Our models are available at the path `"WP1/Training Outputs/3DGS outputs/v2/"` in the data pack given with the deliverables. We were able to visualize the training with the saved iterations (flag `--save-iterations` in [Training in practice](#training-in-practice)):

https://github.com/user-attachments/assets/65278c66-218c-405d-b1db-aabfe7390c6d

We can see here that the shapes become gradually clearer as the iterations pass. Also, notice how the number of Gaussians evolves during the training (on the top of the video):

<img width="100%" alt="Gaussian number evolution" src="https://github.com/user-attachments/assets/cf488f15-6ffa-41aa-9ced-3789d1db7527" />

The *Adaptive Density Control* from the [training pipeline](#training-pipeline) makes the number of Gaussian increase up to around $ 10^6 $ Gaussians at 15,000 iterations and then stops because of the feedback given by the combined loss.

### 2D Annotations
To qualitatively evaluate the rasterized images obtained from 3DGS, an additional step is performed. Each image in the `gt/` folder of the test set is annotated with a bounding box around the target whenever it is visible. To this end, we used [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling), an open-source annotation tool. Bounding boxes were first proposed automatically with YOLOv8, then manually reviewed and corrected, and exported as JSON files containing their pixel coordinates.

Since a rendered image shares its camera pose and resolution with the corresponding ground-truth photograph, the same bounding box can be projected onto the rasterized image. We then visually inspect whether the target is correctly reconstructed within the box. Furthermore, this step is required for the remainder of this project.

As shown in the following images, the target lies within the bounding box on the rasterized images as well. This suggests that the target is well reconstructed by the 3D Gaussians.

</br>

<p align="center">
  <img width="914" height="838" alt="00016_compare" src="https://github.com/user-attachments/assets/bc53bf53-915e-4bd4-a7c0-b3dfec71bb02" />
  <br>
  <em>Ground-truth photo (left) and rasterized image (right) with the same bounding box on the LayoutA.</em>
</p>

</br>

<p align="center">
  <img width="912" height="837" alt="00014_compare" src="https://github.com/user-attachments/assets/ca2108e6-7fee-42bb-866c-1b96c2726d91" />
  <br>
  <em>Ground-truth photo (left) and rasterized image (right) with the same bounding box on the LayoutB.</em>
</p>







## References

<div id="refs" class="references csl-bib-body" data-entry-spacing="0">

<div id="ref-kerbl20233dgaussiansplattingrealtime" class="csl-entry">

</span><span class="csl-right-inline">B. Kerbl, G. Kopanas, T.
Leimkühler, and G. Drettakis, “3D gaussian splatting for real-time
radiance field rendering.” 2023. Available:
<https://arxiv.org/abs/2308.04079></span>

</div>

<div id="ref-Schonberger_2016_CVPR" class="csl-entry">

<span class="csl-left-margin"></span><span class="csl-right-inline">Schönberger, J. L. and Frahm, J.-M. “Structure-from-motion revisited,” in <em>proceedings of the IEEE conference on computer vision and pattern recognition (CVPR)</em>, 2016.</span>

</div>

<div id="ref-yang2024depthv2" class="csl-entry">

</span><span class="csl-right-inline">L. Yang *et al.*, “Depth anything
V2.” 2024. Available: <https://arxiv.org/abs/2406.09414></span>

</div>

</div>
