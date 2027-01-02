# Search in Splat Worlds - Integrated Project 

## Introduction

The objective of this project was to build and evaluate an end-to-end pipeline that connects **3D Gaussian Splatting (3DGS)** with **Visual Search**:

<img width="100%" alt="Project Pipeline" src="https://github.com/user-attachments/assets/38b26e43-a90e-42c3-8915-537ddd805b23" />

- The [**Search scenes and 3DGS reconstruction**](#search-scenes-and-3dgs-reconstruction) part focuses on designing and building, from the real world, the environment for the visual search task.
- The [**Algorithmic Visual Search Benchmark**](#algorithmic-visual-search-benchmark) part focuses on evaluating models, such as *ScanDDM* and *UniRare*, that simulate human attention during a visual search task.
- The [**Behavioural study in VR**](#behavioural-study-in-vr) part relates the human reactions to the same visual search tasks as models in *Virtual Reality* (VR), tracking responses like eye gaze and movements.

These three parts are then brought together to answer one question:
<div align="center">
<h3 style="text-align:center;font-style: italic;">
Does a 3DGS reconstruction preserve the visual information that guides search,<br>
for algorithms and for humans?
</h3>
</div>

This report provides a walkthrough of all the domains related to this question and answers it in the [Conclusion](#conclusion) with the knowledge we gathered during this project.

## Search scenes and 3DGS reconstruction

### Overview

In many applications, such as visual tourism and gaming, we sometimes need to immerse ourselves in the real 3D world, where we can interact with our surroundings. However, recovering 3D points is not straightforward, as we often have only 2D images of a scene. This limitation thus raises an important challenge: how can we recover the 3D points of a scene from 2D images captured from multiple viewpoints? This is the question addressed in this first part.

### Designing the search task
The first step was to design the environments where the searches would take place: the scenes. Such spaces are composed of objects that can be:
- The **target**, i.e. the item to retrieve.
- A **distractor**, i.e. objects that are meant to interfere with the search. The more similar these are to the target (w.r.t. shape, color, ...), the more difficult the task is.

We had to make two layouts, A and B, with 6 to 8 objects and 20 to 25 objects respectively, and for each layout there had to be a scene with the target (Target Present, TP) and another without it (Target Absent, TA). For layout A, we chose a *keyboard* and for layout B, a *mouse*. The four scenes are summarized in the table below: 
|  | Target Present (TP) | Target Absent (TA) |
|---------------|:------------:|:-------:|
| Layout A: <br> &bullet; low clutter (6-8 objects) <br> &bullet; target: *keyboard* | A-TP | A-TA |
| Layout B: <br> &bullet; high clutter (20-25 objects) <br> &bullet; target: *mouse* | B-TP | B-TA |

### Capturing the scenes
In order to reconstruct the scenes, we needed to capture 150 to 300 sharp images from
camera poses all around the layouts, and then provide them to COLMAP (see next
section). To do this, we recorded the scenes while slowly walking
around them and gradually changing height to capture as much
information about the objects' shape as possible. 

### Recovering the camera poses with COLMAP
Among the multiple 3D reconstruction algorithms that have been developed, [COLMAP](https://colmap.org/) is one of the most widely used. This section presents an overview of the theory behind this algorithm.

#### Theory behind COLMAP
COLMAP is an open-source tool designed for advanced **Incremental Structure-from-Motion (SfM)** and **Multi-View Stereo (MVS)** reconstruction tasks. In this project, we are only interested in the SfM pipeline, which consists of two main steps: **Correspondence Search** and **Incremental Reconstruction**, as shown in the following figure ([Schönberger and Frahm, 2016](#ref-Schonberger_2016_CVPR)).

<p align="center">
  <img width="1567" height="314" alt="Screenshot 2026-12-14 100455" src="https://github.com/user-attachments/assets/79af2fb9-e59b-49a4-b29f-19cad676518f" />
  <br>
  <em>Incremental SfM pipeline.</em>
</p>



##### Correspondence Search
This first stage is divided into three main tasks:

- **Feature Extraction:** For each image, SfM detects a set of distinctive keypoints and describes each one with a descriptor that summarizes the local appearance around it. These features should be robust to changes such as rotation and scaling. For this reason, SIFT is typically used, although other descriptors can be considered.
  
- **Feature Matching:** The descriptors are then compared across images using a similarity measure (typically the Euclidean distance between descriptors). This process yields a set of candidate image pairs containing corresponding features.

- **Geometric verification:** Since the previous matching relies only on appearance, some correspondences may be wrong, as two different places in the same scene may look similar. The goal of this step is therefore to filter them out by estimating, with RANSAC, a geometric model that is consistent with the positions of the matched points in the two images. In our scenes, the camera moves around the objects, so the relevant model is the epipolar geometry. A pair is kept only if enough correspondences are consistent with the estimated model (15 inlier correspondences by default). The output of this stage is a scene graph composed of images as nodes and verified image pairs as edges.

##### Incremental Reconstruction
The goal of this second stage is to incrementally reconstruct the scene (3D points and camera poses). To this end, COLMAP performs the following tasks:

- **Initialization:** The model is initialized with a suitable verified image pair, typically one with many correspondences. This step is critical, since the resulting 3D points heavily depend on it. The relative pose of the two cameras is already known from geometric verification, so the first 3D points are recovered by triangulation.

- **Image registration:** A new image is then added to the model by estimating its camera pose from 2D-3D correspondences (a PnP problem solved with RANSAC). The next image is typically the one that sees the most reconstructed 3D points, as this makes the pose estimation more reliable.

- **Triangulation:** Once a new image is registered, new 3D points are recovered from their 2D observations and added to the model.

- **Bundle Adjustment:** Since errors accumulate as images are added, the camera poses and 3D points are jointly refined by minimizing the reprojection error, which is the distance between each observed 2D point and the projection of its 3D point.

These steps are repeated until no more images can be registered.  

We used [https://www.frametoolkit.com/](https://www.frametoolkit.com/) to extract frames from the scenes videos

#### COLMAP Execution

To run COLMAP, we used the `convert.py` script of the [3DGS repository](https://github.com/graphdeco-inria/gaussian-splatting). We also used the release 4.2, available on the [original GitHub repository](https://github.com/colmap), which provides a GUI to visualize the recovered 3D point cloud. 

The command line to run COLMAP in python is:

```bash
python convert.py -s ..\..\VPSS\data\scenes\layoutA\TP --colmap_executable "..\..\colmap-x64-windows-cuda\bin\colmap.exe"
```
where `-s / --source_path` is the location of the input images and `--colmap_executable` is the path to the COLMAP executable.

#### Results
The following video shows how COLMAP recovers the 3D points. Each red pyramid represents the pose of a registered camera.

https://github.com/user-attachments/assets/d79ac824-cf5d-4dcd-9caf-c1e5c902f985

The following video shows a tour around this sparse 3D point cloud.

https://github.com/user-attachments/assets/88758e7b-552a-490b-9db0-ff7591b23c27





### Training the original 3DGS implementation

#### Theory behind Gaussian Splatting

##### Core Idea
The core idea of 3-Dimensional Gaussian Splatting (3DGS) is to represent the
scene as a set of $N$ 3D Gaussians, defined as follows:

$$\mathcal{G} = \bigl\lbrace (\mathcal{N}(\mu_i, \boldsymbol{\Sigma}_i), \alpha_i, c_i)\bigr\rbrace_{i=1}^N,$$

with the above parameters being:
- Position $\boldsymbol{\mu}$: The mean of the Gaussian,
- Covariance Matrix $\boldsymbol{\Sigma}$: Its shape and orientation,
- Color $\boldsymbol{c}$: Its appearance (represented by Spherical Harmonics),
- Opacity $\boldsymbol{\alpha}$: Its transparency value.

In order to render them on a 2D plane, the Gaussians are *splatted* via *rasterization*, which consists of:
- 1. projecting the 3D Gaussians onto a 2D plane,
- 2. sorting them based on their distance from the (assumed) camera position,
- 3. blending their colors and opacities to get a color for each pixel. 
<img width="100%" alt="Rasterization" src="https://github.com/user-attachments/assets/272e3b54-98ac-4ad0-90c7-49e255088ec6" />

##### Training
Here is the training pipeline ([Kerbl et al., 2023](#ref-kerbl20233dgaussiansplattingrealtime)):

<img width="100%" alt="3DGS Training Pipeline" id="training-pipeline" src="https://github.com/user-attachments/assets/52ae611f-b748-4c23-8b7d-d8d80fabed23" />

The SfM points come from COLMAP and allow to build the first 3D Gaussians. They are then projected (rasterized) in 2D from the point of view of camera poses from the [COLMAP section](#recovering-the-camera-poses-with-colmap). This step is parallelizable, since the camera poses can be reconstructed from tiny rasterized tiles, giving the name *Differentiable Tile Rasterizer*. Next, the assembled images are compared to the ground truth images via a combined loss:

$$L = (1 - \lambda) L_1 + \lambda L_{\text{D-SSIM}}$$

where $\lambda \in [0,1]$ ($0.2$ by default) is a hyperparameter managing the tradeoff between:
- $\displaystyle{L_1 = \frac{1}{|\Omega|} \sum_{p \in \Omega} ||\hat{I}(p) - I(p)||_1}$, the Pixel-wise Photometric Loss.
    - $\hat{I}$ (resp. $I$) represents the reconstructed image (resp. ground truth image),
    - $\Omega$ is the set containing all the pixels for both images.

- $\displaystyle{L_{\text{SSIM}} = \frac{1 - SSIM(I, \hat{I})}{2}}$, the Differentiable Structural Similarity (D-SSIM).
    - [SSIM Formula](https://en.wikipedia.org/wiki/Structural_similarity)

After computing the loss, the backpropagation is performed and used to:
- optimize the parameters described in the [Core Idea section](#core-idea),
- adapt the number of Gaussians (through *Adaptive Density Control*).

##### Depth Maps
The training can be even more efficient with *Depth Maps* generated from the SfM points, which carry the information of depth arount the treated space: this is especially useful for the rasterization when the Gaussians have to be sorted. The objective function becomes:

$$L = (1 - \lambda) L_1 + \lambda L_{\text{D-SSIM}} + \lambda_{\text{depth}} L_{\text{depth}}$$

where $\lambda_{\text{depth}} \in [0,1]$ is a hyperparameter managing $L_{\text{depth}}$, the loss linked to the depth maps. The computation process of the depth maps and $L_{\text{depth}}$ used in the training can be found in the paper [Depth Anything V2 (Yang et al., 2024)](#ref-yang2024depthv2).

#### Training in practice 
We first installed the repository containing the original 3DGS implementation: [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting), provided with the reference paper [3D gaussian splatting for real-time radiance field rendering (Kerbl et al., 2023)](#ref-kerbl20233dgaussiansplattingrealtime). An installation guide is available on the repository's page. Then, we cloned the [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) repository, provided with the eponymous paper. A user guide is also available on the presentation page.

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
Our models are available at the path `"WP1/Training Outputs/3DGS outputs/v2/"` in the data pack provided with the deliverables. We were able to visualize the training with the saved iterations (flag `--save_iterations` in [Training in practice](#training-in-practice)):

https://github.com/user-attachments/assets/65278c66-218c-405d-b1db-aabfe7390c6d

We can see here that the shapes become gradually clearer as the iterations pass. Also, notice how the number of Gaussians evolves during training (on the top of the video):

<img width="100%" alt="Gaussian number evolution" src="https://github.com/user-attachments/assets/cf488f15-6ffa-41aa-9ced-3789d1db7527" />

The *Adaptive Density Control* from the [training pipeline](#training-pipeline) increases the number of Gaussian to around $10^6$ Gaussians at 15,000 iterations and then stops because of the feedback given by the combined loss.

### 2D Annotations
To qualitatively evaluate the rasterized images obtained from 3DGS, an additional step is performed. Each image in the `gt/` folder of the test set is annotated with a bounding box around the target whenever it is visible. To this end, we used [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling), an open-source annotation tool. Bounding boxes were first proposed automatically with YOLOv8, then manually reviewed and corrected, and exported as JSON files containing their pixel coordinates.

Since a rendered image shares its camera pose and resolution with the corresponding ground-truth photograph, the same bounding box can be projected onto the rasterized image. We then visually inspect whether the target is correctly reconstructed within the box. Furthermore, this step is required for the remainder of this project.

As shown in the following images, the target lies within the bounding box in the rasterized images as well. This suggests that the target is well reconstructed by the 3D Gaussians.

</br>

<p align="center">
  <img width="914" height="838" alt="00016_compare" src="https://github.com/user-attachments/assets/bc53bf53-915e-4bd4-a7c0-b3dfec71bb02" />
  <br>
  <em>Ground-truth photo (left) and rasterized image (right) with the same bounding box on LayoutA.</em>
</p>

</br>

<p align="center">
  <img width="912" height="837" alt="00014_compare" src="https://github.com/user-attachments/assets/ca2108e6-7fee-42bb-866c-1b96c2726d91" />
  <br>
  <em>Ground-truth photo (left) and rasterized image (right) with the same bounding box on LayoutB.</em>
</p>




## Algorithmic Visual Search Benchmark

### 1. Goal of the module

The goal of this module is to evaluate models that simulate the human eye during a visual object search task. We take into account the prompt (the requested object), as well as the distractors present in the image. The models are run (without retraining) on two types of images: *Ground Truth* (GT), which are real photographs, and *Renders* (R), which are 3DGS renders.
To do this, we use two image analysis approaches:

- **Bottom-up:** Implemented through UniRare, it is used to detect the salient elements of the image without taking the requested prompt into account. For example, a bright color or a large object in the image will stand out. The goal of this model is to model what naturally catches the eye (and can distract the observer) when looking at an image for the first time.

<img width="914" height="838" alt="00000_heatmap" src="https://github.com/user-attachments/assets/a801340a-1ff5-47c8-a90f-84587eea31a3" />

- **Top-down:** Implemented through ScanDDM, it is used to create a target-guided prior map and then the visual paths (*scanpaths*), which represent the trajectory of the eye toward the requested object.

<img width="2280" height="963" alt="00000_keyboard_gt_vs_render" src="https://github.com/user-attachments/assets/de94b5c7-c30e-4b88-9983-5a0dc1c5555b" />

#### Research questions

Two research questions guide the rest of this chapter:

- Does the algorithm find the target in the image (on *TP views* — where the target object is in the scene, though not necessarily visible — as well as on *TA views* — where the object is not in the scene)?
- Does the algorithm behave the same way between real images (GT) and 3DGS renders (R)?

---

### 2. UniRare (*Bottom-Up*)

<img width="3504" height="1184" alt="Unirare" src="https://github.com/user-attachments/assets/c172953f-d63d-4899-be33-b20d260bb8bc" />

The diagram above shows how UniRare works. For this model, we use pre-trained models such as UNISAL, TempSal, and TranSalNet to create the saliency map as well as the *feature maps*.

#### 2.1. Description

UniRare is a *bottom-up* saliency model used to highlight the elements of an image that are most likely to attract the eye. It takes as input individual real images taken with a phone, which make up the *Ground Truth* ($I_k$ in the diagram), or rasterized images from [Search scenes and 3DGS reconstruction](#search-scenes-and-3dgs-reconstruction) ($\hat{I}_k$ in the diagram). It outputs a saliency map $S_{BU}$, which is a 2D matrix.

***As a reminder:***

- **The model's saliency map ($S_{\text{sal}}$)** is a 2D matrix of the same size as the studied image (stored as a NumPy array in `.npy` files in our pipeline) indicating the attention values of the image regions: a low value indicates an area where the observer's eye is unlikely to land. You can think of it as a *heatmap* placed on top of our image, as shown in the section explaining [*bottom-up*](#1-goal-of-the-module) models.
- **The *feature maps*** are 2D detection maps produced by a network filter. By analogy, for a standard image, three channels overlap: red, green, and blue, where the "Red" channel only indicates elements containing red.
The *feature maps* selected for `RarityNetwork` come from intermediate layers (for example, all *feature maps* from layers 3, 4, and 5).

#### 2.2. How the host model works

<img width="4337" height="928" alt="host-model" src="https://github.com/user-attachments/assets/30030a12-ff6e-4dd0-924e-13d945cce1b9" />

This *workflow* is applied in the exact same way to both GT and R images.

First, each image is passed through the chosen pre-trained host model (**UNISAL**, **TempSal**, **TranSalNetDense**, or **TranSalNetRes**). All four models share a CNN encoder–decoder foundation: the image goes through a stack of convolutional layers (convolutions, activation functions, and spatial downsampling) before a decoder reconstructs the saliency map $S_{\text{sal}}$. Depending on the architecture, this core structure is extended with **Transformer encoders** to capture long-range global context (**TranSalNet**) or with **parallel temporal and spatial decoders fused by a Spatiotemporal Mixing Module** (**TempSal**).

The **deeper** we go into the encoder layers, the **lower the spatial resolution** gets.

At the beginning, each cell (receptive field) only sees a few pixels (large grid and few channels): it focuses on local edges, textures, and colors. In intermediate layers, the receptive field widens to capture corners or object parts. Finally, in the deepest layers (small grid but many channels), the network covers larger regions encompassing an object and its surroundings: spatial localization is coarser, but semantic information is much richer.

In parallel, `RarityNetwork` extracts the *feature maps* from selected intermediate layers of the encoder (layers 3, 4, and 5 in our configuration) and computes a data-free rarity map in **5 steps**, without any training:

1. **Normalization and histogram estimation:** for each of the $C_l$ activation maps in a layer tensor of shape $(C_l, H_l, W_l)$, border margins are masked out and activations are min-max normalized to $[0, 256]$. A regular **8-bin histogram** is then built and normalized to obtain the occurrence probability $p(i)$ of each bin $i$ in the map.
2. **Rarity (self-information) computation:** each bin $i$ receives a rarity score based on its self-information:
   $$R(i) = -\log\bigl(p(i) + \epsilon\bigr), \qquad \epsilon = 10^{-4}$$
   An activation occurring frequently across the image (high $p(i)$) yields a low score $R(i)$, whereas a rare, localized activation (low $p(i)$) yields a high score.
3. **2D rarity map projection:** a 2D rarity map $M_c$ of size $H_l \times W_l$ is reconstructed by mapping each pixel to the rarity score $R(i)$ of its bin, then min-max normalized to $[0, 1]$. An optional threshold (`self.threshold`) can zero out low-rarity pixels to retain only the rarest activations.
4. **Peak-enhancing weighting and layer aggregation (DLCM):** to merge the $C_l$ rarity maps of a layer without drowning localized cues in background noise, `RarityNetwork` uses a simplified *Itti-like* weighting rule (using the global mean instead of the mean of local maxima from Itti et al., 1998):
   $$w_c = \bigl(\max(M_c) - \text{mean}(M_c)\bigr)^2$$
   A uniform or noisy map gets a weight close to zero, while a map with a sharp localized peak receives a strong weight. In the UniRare implementation, this weighting is applied iteratively alongside element-wise squaring (and border re-masking) to further emphasize salient peaks, before summing across all $C_l$ channels to produce one **DLCM** (*Deep Layer Conspicuity Map*) per selected layer.
5. **Multi-layer fusion and final enhancement:** each DLCM is bilinearly resampled to a common $240 \times 240$ resolution. Layer groups are merged using the same *Itti-like* weighting (`fuse_itti_tensor`), summed across groups, and passed through a final exponential enhancement ($\exp(\cdot)$) followed by min-max normalization to $[0, 1]$ to produce the rarity map $S_{\text{rarity}}$.

Finally, UniRare resizes and min-max normalizes both the host decoder's saliency map ($S_{\text{sal}}$) and the rarity map ($S_{\text{rarity}}$) to $[0, 1]$, then combines them using one of its internal fusion operators to form the final *bottom-up* saliency map $S_{BU}$: addition (`+`, `add_rarity`), element-wise product (`×`, `prod_rarity`), absolute difference (`-`, `sub_rarity`), or **Itti fusion** (`fuse_rarity`), which weights $S_{\text{sal}}$ and $S_{\text{rarity}}$ with the same $(\max - \text{mean})^2$ rule before summing and re-normalizing to $[0, 1]$. In our experiments, we generated the `+`, `×`, and Itti variants and kept **Itti** (`saliency_Itti`) for our main comparisons.

Although all four pre-trained host models (**UNISAL**, **TempSal**, **TranSalNetDense**, and **TranSalNetRes**) are evaluated quantitatively in our experiments, we illustrate this section qualitatively with **TranSalNetDense** (whose **DenseNet** encoder reuses features across layers to provide rich multi-scale *feature maps* to `RarityNetwork`, while its **Transformer** blocks capture global scene context), and we use **TempSal** (`saliency_Itti`) as the reference *bottom-up* map when fusing with ScanDDM (section 4).

#### 2.3. UniRare pipeline implementation (Kaggle notebook)

This subsection describes the implementation used on Kaggle (dedicated notebook `unirare-final.ipynb` as well as the UniRare module of the full pipeline) to run the four host models, compare the maps between real photos and 3DGS renders, and then evaluate localization against the annotations.

##### Environment, dependencies, and configuration

The notebook clones the UniRare repository, installs its dependencies, and loads the pre-trained weights without retraining. The main libraries used are **PyTorch** (loading and GPU inference of the networks), **OpenCV / Pillow** (reading and resizing), **NumPy** (handling `.npy` maps), **Pandas** (organizing tables and exporting CSVs), and **Matplotlib** (visualizations).

The main configuration parameters are centralized:

| Parameter | Role |
| :--- | :--- |
| `PROJECT_ROOT` / `WORK` | Location of the cloned UniRare repo and main results folder (`/kaggle/working/wp2_results`). |
| `MAP_ROOT` / `NORM_ROOT` | Output folders for raw `.npy` maps and their copies normalized to $[0, 1]$. |
| `METRIC_ROOT` / `ANNOTATION_ROOT` | Folder for exported metrics/CSVs and folder containing JSON annotations (LabelMe). |
| `MODELS` | Evaluated host models: `Unisal`, `TranSalNetDense`, `TranSalNetRes`, and `TempSal`. |
| `MAP_KIND` | Map type used for the main comparisons: `saliency_Itti`. |
| `LAYERS_INDEX` | Encoder layers extracted for `RarityNetwork`: layers 3, 4, and 5. |
| `RUN_INFERENCE` | If `True`, runs inference; if `False`, reuses the maps already saved on disk. |

Four image sets are declared: `LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP`, and `LayoutB_TA`, each paired across two conditions: real photographs (**GT**) and 3DGS renders (**R** / `RENDER`).

##### Data organization, inference, and normalization

Helper functions (`images_in`, `frame_key`, `safe_key`, `image_index`, `map_path`) build a relative key per view to strictly pair each GT photo, its 3DGS render, and the generated maps.

The `inference()` function loops through the four models, the four datasets, the two conditions (GT and R), and all views. Each model is loaded once on GPU (`eval()`, `torch.no_grad()`) and then freed with a CUDA cache clear between models. For each image:

1. The host model produces the `saliency` map and the intermediate activations `layers`.
2. `RarityNetwork` computes the `rarity` map from layers 3, 4, and 5.
3. Five variants are saved as `.npy` files (along with their `*_heatmap.png` overlays): `saliency`, `rarity`, `saliency_Add`, `saliency_Prod`, and `saliency_Itti`.
4. Any errors are logged in `inference_errors.csv`.

A dedicated step (`minmax()` and `normalize_all()`) then creates a normalized copy in $[0, 1]$ of the `MAP_KIND` maps inside `NORM_ROOT` (returning an all-zero map if the input map is constant to avoid division by zero), without overwriting the raw maps.

##### GT / Render comparison and evaluation with JSON annotations

- **GT vs Render consistency (`evaluate()` / `pair_metrics()`):** on each common pair of views `(GT, R)`, the maps are brought to the same resolution (resizing the R map to GT if needed) and compared using three standard metrics: **CC** (*Correlation Coefficient*), **SIM** (*Similarity*), and **KL** (*Kullback–Leibler divergence*, directional `KL_GT_to_RENDER`). Missing pairs are logged in `missing_pairs.csv`; scores are exported per view (`metrics_per_frame.csv`) and aggregated (`summary_by_dataset_model.csv`).
- **Evaluation using annotations (`evaluate_annotations()` / `target_scores()`):** 2D annotations in **LabelMe** format (`shapes` field containing `label`, `points`, `shape_type`, as well as `imagePath`, `imageWidth`, and `imageHeight`) are matched to `LayoutA_TP` and `LayoutB_TP`. For each bounding box converted to `(x_min, y_min, x_max, y_max)`, the pipeline computes:
  - **Target mass** (denoted $\text{Mass}_{\text{box}}$ in section 5): share of total saliency contained inside the box;
  - **Peak hit** (denoted *Max-in-box* in section 5): equals $1$ if the global maximum of the map falls inside the box, $0$ otherwise;
  - **Target coverage at 0.5**: proportion of pixels inside the box whose normalized saliency is $\ge 0.5$;
  - **Box area fraction** (denoted $\text{Area}_{\text{box}}$ in section 5): fraction of the image area occupied by the box.
- **Handling views without an annotated box:** out of the **52 JSON files** inspected, **30 contain at least one rectangle** and **22 have an empty `shapes` list** (object out of frame or occluded). Files without a box are not given an artificial zero: they are separated into `annotation_no_boxes.csv` and excluded from the per-box localization averages (while `annotation_unresolved.csv` only logs actual reading or matching errors).

##### Execution order, outputs, and reproducibility notes

The pipeline runs in the following order: image inventory $\rightarrow$ UniRare inference $\rightarrow$ GT/R comparison $\rightarrow$ normalization $\rightarrow$ evaluation on annotations $\rightarrow$ ZIP archiving (`wp2_results.zip`).

| Output (`wp2_results/`) | Content |
| :--- | :--- |
| `maps/` & `normalized/` | Raw `.npy` maps (5 variants per model) and normalized copies of `saliency_Itti`. |
| `metrics/metrics_per_frame.csv` & `summary_by_dataset_model.csv` | `CC`, `SIM`, `KL` scores per view and aggregated (mean / standard deviation) by dataset and model. |
| `metrics/annotation_metrics_per_box.csv` & `annotation_summary.csv` | *Target mass*, *Peak hit*, *Target coverage*, and *Box area fraction* scores per box and summaries. |
| `metrics/annotation_no_boxes.csv`, `annotation_unresolved.csv`, `missing_pairs.csv`, `inference_errors.csv` | Traceability logs (views without boxes, matching anomalies, or inference errors). |

**Reproducibility notes & UniRare summary:** comparisons are strictly restricted to image keys present in both GT and R folders, with consistent naming between `imagePath` and image files, and averages are always read alongside the actual number of boxes (`N_boxes`). Two main takeaways come out of this UniRare analysis:

1. **Very high GT / Render consistency:** *bottom-up* saliency maps are very close between real photos and 3DGS renders; among the four tested architectures, **UNISAL** shows slightly lower consistency scores than **TempSal**, **TranSalNetDense**, and **TranSalNetRes**.
2. **Careful interpretation of *bottom-up* localization:** checking whether the maximum lands on the target relies on *Peak hit* (*Max-in-box*), and checking saliency concentration relies on *Target mass* ($\text{Mass}_{\text{box}}$), but these values must always be put into perspective with the box area (`Box area fraction`) — a large box naturally captures more mass even without target guidance.

#### 2.4. Results and qualitative analysis

Here are three representative examples from the test views (left: *Ground Truth* image $I_k$; right: 3DGS render $\hat{I}_k$):

<img width="914" height="838" alt="00010_heatmap" src="https://github.com/user-attachments/assets/b35a9e2e-7c98-49ff-86f3-c30dece2282a" />

In this first view, we can see two main areas: the small colorful object in the foreground and the red/orange detail on the white cylindrical object, which stand out strongly due to visual contrast. We also notice that the saliency map is continuous (not binary): secondary elements like the mouse, the charger block, the cable on the left, or an area of the board in the background receive weaker activation (blue to green).

Other results from different viewpoints confirm this behavior:

<img width="914" height="838" alt="00015_heatmap" src="https://github.com/user-attachments/assets/fee31815-3a47-47cf-ac6a-b8b64a11b762" />

From this steeper top-down angle, the white cylinder and the adjacent object still hold the highest attention peak, showing the consistency of the *bottom-up* model despite the change in viewpoint. Surrounding objects (keyboard at the bottom left, mouse, and dark bag in the center) are detected with medium intensity.

<img width="914" height="838" alt="00025_heatmap" src="https://github.com/user-attachments/assets/1de73224-7e80-4ad6-9168-9fc12dee6803" />

In this third view, saliency is clearly focused on the high-contrast object in the middle of the table, while the dark sleeve, the charger at the bottom right, and the chair legs in the background only attract marginal attention.

**GT vs 3DGS render comparison:** qualitatively, the saliency maps $S_{BU}$ generated on real photos and on 3DGS renders are very similar. The main peaks in the foreground are well preserved, which shows that 3DGS rendering keeps the dominant contrasts and visual cues intact. The few visible differences remain small and mostly appear in peripheral or background areas (for example, at the top left in these three views), where the 3DGS reconstruction has slight blur or minor artifacts.

---

### 3. ScanDDM (*Top-Down*)

<img width="3065" height="1344" alt="scanDDM" src="https://github.com/user-attachments/assets/3b4aae57-bb0f-4c09-bd36-470c16ecd61e" />

The diagram above shows how ScanDDM works. Unlike UniRare, this framework uses a *top-down* approach: it combines a *zero-shot* segmentation model (**CLIPSeg**) with a stochastic **Drift-Diffusion race** process to simulate the visual scanpath of an observer looking for a specific object in a scene.

#### 3.1. Description

ScanDDM is a *top-down* visual search model that simulates how the human eye explores an image when it has a specific goal in mind. It takes as input a pair made of an image — either a real *Ground Truth* photograph ($I_k$) or a 3DGS render from [Search scenes and 3DGS reconstruction](#search-scenes-and-3dgs-reconstruction) ($\hat{I}_k$) — and a **text prompt** naming the target object (for example *"cup"* or *"keyboard"*). It produces two complementary outputs: a semantic prior map $V_{TD}$ and a set of simulated *scanpaths* $\{(x_t, y_t, d_t)\}$ for $N$ virtual observers.

***As a reminder:***

- **The *top-down* prior map ($V_{TD}$)** is a 2D matrix with the same resolution as the studied image (saved in NumPy `.npy` format). Unlike $S_{BU}$, its high values do not highlight what has high visual contrast, but rather the areas that semantically match the text prompt.
- **A *scanpath* (visual path)** is an ordered chronological sequence of fixations $\{(x_t, y_t, d_t)\}_{t=1}^{T}$, where $(x_t, y_t)$ is the position of the $t$-th fixation in the image and $d_t$ is its duration. While a saliency map summarizes *where* attention goes statically, the *scanpath* models the **temporal dynamics** of searching until the target is found.
- ***Zero-shot* segmentation** means outlining objects pixel by pixel from a simple text prompt, without retraining, even for categories that were never annotated during segmentation training.

#### 3.2. CLIP & CLIPSeg

To look a bit closer at how ScanDDM works internally, here is the role of its *zero-shot* segmentation block.

**CLIP** is a pre-trained model that aligns images and text in a shared representation space, allowing text to be matched with the overall content of an image. It knows whether something is in the image, but not *where*.

**CLIPSeg** adapts *CLIP* to dense pixel-by-pixel prediction: it keeps CLIP's encoder frozen — preserving its *zero-shot* semantic understanding — and adds a *Transformer*-based decoder conditioned on the prompt, which outlines the object area and produces the prior map $V_{TD}$.

#### 3.3. How ScanDDM works

This *workflow* is applied identically to *Ground Truth* images ($I_k$) and 3DGS renders ($\hat{I}_k$), with the same target prompts and a **fixed random seed** to ensure reproducible simulations.

The pipeline runs in **4 steps**:

1. ***Zero-shot* segmentation with CLIPSeg:** the image ($I_k$ or $\hat{I}_k$) and the text prompt are passed to **CLIPSeg**, which locates the target without retraining on our scenes and generates the *top-down* prior map $V_{TD}$, giving high activation to regions semantically matching the prompt.

2. **Drift rate computation and Drift-Diffusion race:** starting from $V_{TD}$, ScanDDM models the choice of the next fixation as a **race of accumulators** (*Drift-Diffusion race*). Each candidate location $p$ accumulates evidence $q_p(t)$ over time according to the stochastic equation:

   $$
   dq_p(t) = \underbrace{I_p\,dt}_{\text{Drift}} + \underbrace{\sigma\,dW_p(t)}_{\text{Diffusion}}
   $$

   - **Drift ($I_p\,dt$):** describes the average speed of evidence accumulation for candidate $p$ (average slope of the trajectory $q_p(t)$, in evidence units per second), proportional to its relevance in $V_{TD}$.
   - **Diffusion ($\sigma\,dW_p(t)$):** random noise that makes each trajectory oscillate around its average trend, allowing the process to break ties between close candidates.

   The race stops as soon as one candidate $p^*$ gets ahead of its closest competitor by a fixed decision threshold.

3. **Fixation generation and sequential dynamics update:** the winning accumulator $p^*$ sets both the spatial coordinates $(x_t, y_t)$ of the next fixation and the duration $d_t$ of the current fixation (the time taken to reach the threshold). This new position is then fed back into the **sequential dynamics** module, which updates the drift rates for step $t+1$ according to the cognitive and oculomotor constraints of the model:
   - **Current position:** starting point of the next saccade, whose value $V_{p_c}$ adjusts how long the gaze stays there.
   - **Oculomotor biases (distance and direction):** locations close to the current gaze and horizontal/vertical movements are favored over large diagonal jumps.
   - ***Inhibition of Return* (IOR):** already explored areas are penalized to prevent the eye from getting stuck indefinitely on the same spot.

4. **Aggregation over $N$ simulated observers:** the loop (steps 2 and 3) repeats until the simulated observation time runs out (`experiment_dur = 4.5` s). Since the Drift-Diffusion process is stochastic, the simulation is run for **$N = 50$ virtual observers** (with a fixed seed) per view and per prompt, in order to reliably estimate the search statistics later evaluated on the *scanpaths* ($TFP(k)$ curve, average number of fixations, and time to target).

#### 3.4. ScanDDM pipeline implementation (Kaggle notebook)

Just like the UniRare pipeline (section 2.3), running ScanDDM follows the same logic of reproducible inference without retraining, strict GT/R pairing, and quantitative evaluation on the same annotations.

##### Environment, dependencies, and configuration

The Kaggle notebook clones the `scanDDM` repository and relies on **PyTorch (CUDA)**, **CLIPSeg / Transformers**, **NumPy**, **SciPy** (Wilcoxon tests and Spearman correlation), **Pandas**, **Pillow**, and **Matplotlib**. Because the simulations are heavy on CPU, execution is parallelized using isolated *workers* spread across the available GPUs (e.g., 4 *workers* on Kaggle T4 $\times 2$) to avoid CUDA conflicts.

The main simulation parameters are centralized:

| Parameter | Value / Role |
| :--- | :--- |
| `PROMPT_BY_LAYOUT` | *COCO-Search18* target category sent to CLIPSeg (`"keyboard"`). |
| `N_OBS` | Number of virtual observers simulated per view (`50`). |
| `SEED` / `SEED_NOISE_FLOOR` | Fixed seed shared between GT and R (`42`), and a second seed on GT (`43`) for the noise floor. |
| `SCANDDM_KWARGS` | Diffusion model parameters: `experiment_dur = 4.5` s, `fps = 50`, `threshold = 1.5`, `noise = 3.0`, `kappa = 30`, `eta = 25`. |
| `LAYOUT` / `TARGET_CONDITION` / `SPLIT` | Selection of the four sets (`LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP`, `LayoutB_TA`) on the `test` (or `training`) split. |
| `MARGIN_PX` / `MAX_K` / `ENTROPY_GRID_SHAPE` | Evaluation parameters: fixed margin `15` px (sensitivity `[5, 10, 15, 20, 30]`), budget `k = 10`, TA grid `(16, 9)`. |

##### Data organization, simulation, and normalization

As with UniRare, GT and R views are aligned by filename and checked for exact resolution ($457 \times 838$ px). For each view and each condition (`gt`, `renders`, as well as `gt_noisefloor` on GT with `SEED_NOISE_FLOOR`), the pipeline resets the random seed before running the simulation and saves:

1. The raw *top-down* prior map $V_{TD}$ in NumPy format (`*_vtd.npy`).
2. All $N = 50$ eye trajectories in JSON format (`*_scans.json`, with each fixation stored as `[x, y, duration]`).
3. Individual visual figures and side-by-side GT vs Render comparison panels (`*_gt_vs_render.png`).

A smart resume feature automatically skips views that have already been computed. Before weighted fusion (section 4), each $V_{TD}$ map is bilinearly resized to the native image resolution and min-max normalized to $[0, 1]$, just like $S_{BU}$.

##### GT / Render comparison and evaluation with JSON annotations

The evaluation follows the exact same two-part structure as UniRare:

- **GT vs Render consistency:** the $V_{TD}$ maps ($\alpha = 0$ case) and the fused maps $S_\alpha$ are compared view by view between GT and R using the same **CC**, **SIM**, and **KL** metrics (median and 95% *bootstrap* CI), complemented by paired **Wilcoxon** tests on search performance and a comparison against the ***Noise Floor***.
- **Evaluation using LabelMe annotations:** the pipeline uses the same LabelMe JSON files as UniRare. On `TP` scenes, each view containing a box matching the layout's prompt (`keyboard` for A, `mouse` for B) is evaluated as **TP** (*scanpath* metrics $TFP(k)$, $TFP\text{-}AUC$, fixations/time on successful trials, and map metrics $\text{Mass}_{\text{box}}$, enrichment, *Max-in-box*), while views with an empty `shapes` list are automatically routed to the **TA** analysis (spatial entropy on a $16 \times 9$ grid, central bias, and attractor *hotspots*). On dedicated `TA` scenes, loading `TP` boxes is disabled so that 100% of views are evaluated as TA.

##### Execution order, outputs, and reproducibility notes

The pipeline runs in order: view pairing $\rightarrow$ ScanDDM simulation (`gt`, `renders`, `gt_noisefloor`) $\rightarrow$ comparison panel export $\rightarrow$ fusion with UniRare $\rightarrow$ `CC`/`SIM`/`KL` metrics $\rightarrow$ TP & TA evaluation $\rightarrow$ ZIP report pack export.

| Output | Content |
| :--- | :--- |
| `03_scanddm_gt_vs_renders/` & `07_scanpaths_json/` | 4-panel comparison boards (GT vs R) and raw trajectories `*_scans.json` (`gt`, `renders`, `gt_noisefloor`). |
| `01_metriques_csv/map_similarity_*.csv` | `CC`, `SIM`, `KL` metrics per view and summaries by $\alpha$ (including $\alpha = 0$ for $V_{TD}$). |
| `01_metriques_csv/tp_*.csv` & `ta_*.csv` | TP details and summaries (*scanpaths*, margin sensitivity, Wilcoxon, maps) and TA (entropy, *hotspots*). |
| `02_figures_metriques/` | $TFP(k)$ curves, `CC`/`SIM`/`KL` vs $\alpha$, TP *sanity checks* (boxes + *scanpaths*), and TA *hotspots*. |

**Reproducibility notes & ScanDDM summary:** reproducibility relies on using the same seed (`SEED = 42`) for GT and R, checking against the noise floor (`SEED_NOISE_FLOOR = 43`), and visually verifying the alignment between 2D boxes and $V_{TD}$ maps (*sanity checks*). Two main findings stand out specifically for ScanDDM:

1. **High GT / Render consistency, but dependent on target presence:** $V_{TD}$ maps stay almost identical between GT and R when the target is visible, but are more sensitive to small visual differences in the 3DGS render on views without a target.
2. **Localization strongly driven by target visibility:** semantic guidance allows fast detection on most TP views, while failures mainly come from very small or steep-angle targets (an intrinsic limitation of CLIPSeg) as well as focused false positives on TA views.

#### 3.5. Results and qualitative analysis

The figures below show four representative test views for the prompt *"keyboard"* (`seed = 42`, $N = 50$ observers). From left to right, each board displays: the prior map $V_{TD}$ on the GT photo, $V_{TD}$ on the 3DGS render, and then the simulated fixations (cloud of the 50 observers in yellow and trajectory #1 in red) on GT and on the render.

<img width="2293" height="963" alt="00015_keyboard_gt_vs_render" src="https://github.com/user-attachments/assets/5ad7c31e-fa52-4018-a47f-436b1af577c7" />

**3.5.1. Successful localization on a cropped peripheral target:** the keyboard is only partially visible in the bottom-left corner, while a bulky black bag sits in the middle of the desk. Despite this central distractor, CLIPSeg produces a very sharp $V_{TD}$ activation well centered on the keyboard, both on the GT photo and on the 3DGS render. In both conditions, the *scanpaths* start near the center (fixation `1` on the bottom of the bag, reflecting the initial central bias) and then make a direct saccade to the keyboard as early as fixation `2`, where almost all following fixations stay concentrated.

<img width="2280" height="963" alt="00000_keyboard_gt_vs_render" src="https://github.com/user-attachments/assets/de94b5c7-c30e-4b88-9983-5a0dc1c5555b" />

**3.5.2. Semantic distractor at a grazing angle:** from this very low angle, the keyboard in the background on the left becomes hard to read, while a rectangular black bag appears in the center-right behind the white bottle. CLIPSeg mistakes this dark object for the target and places a single strong $V_{TD}$ peak on it. As a result, after a first fixation on the foreground sleeve (`1`), all 50 observers heavily converge on the bag (`2` to `5+`). Since the error is strictly identical on GT and on the render, it comes from a semantic limitation of CLIPSeg under this viewpoint, and not from a 3DGS artifact.

<img width="2280" height="963" alt="00025_keyboard_gt_vs_render" src="https://github.com/user-attachments/assets/4698dfa5-01eb-4385-a875-9362be2f5f6a" />

<img width="2280" height="963" alt="00010_keyboard_gt_vs_render" src="https://github.com/user-attachments/assets/1670b0f0-d39e-4bed-8cf5-0529f06b5c71" />

**3.5.3. False positives when no target is visible:** when the keyboard is not in the field of view, ScanDDM does not spread its fixations evenly, but instead locks onto dark distractors on the desk. On the first view, the rectangular black sleeve triggers a strong CLIPSeg false positive and attracts almost all fixations from the second saccade onward, showing the model's *context and shape bias*. On the second view, the main activation focuses on the small dark object next to the white mug; we can see a slight qualitative difference between conditions here, as a faint green secondary activation visible on the left edge of the GT photo fades on the 3DGS render, though without changing the main fixation focus.

**GT vs 3DGS render comparison:** across all these views, the $V_{TD}$ maps and the spatial distribution of the 50 simulated observers stay remarkably consistent between real photos and 3DGS renders. The few visible differences on individual trajectory #1 (exact order or slight shift around the same focus area) remain consistent with the intrinsic stochastic variability of the Drift-Diffusion model. Most importantly, the failure cases happen identically on GT and on the render: 3DGS reconstruction therefore preserves ScanDDM's *top-down* semantic guidance faithfully, with the main limitations coming from CLIPSeg itself (confusion with dark rectangular objects on the desk).

---

### 4. UniRare + ScanDDM Fusion

To combine *top-down* attention (target-guided) and *bottom-up* attention (visual saliency-guided), we resize to the native resolution and then min-max normalize to $[0, 1]$ both ScanDDM's prior map ($\tilde{V}_{\text{TD}}$) and UniRare's saliency map ($\tilde{S}_{\text{BU}}$, from `TempSal/saliency_Itti`), before fusing them for five weight values using the formula:

$$
S_\alpha = (1 - \alpha)\,\tilde{V}_{\text{TD}} + \alpha\,\tilde{S}_{\text{BU}}, \qquad \alpha \in \{0,\ 0.25,\ 0.5,\ 0.75,\ 1\}
$$

The fused map $S_\alpha$ thus evolves progressively depending on the parameter $\alpha$:

- **$\alpha = 0$ (purely *top-down*):** the map corresponds entirely to ScanDDM's prior map $\tilde{V}_{\text{TD}}$. The *heatmap* focuses only on the target object (when it is properly located), ignoring visual distractors.
- **$0 < \alpha < 1$ (intermediate combination):** the higher $\alpha$ gets, the more UniRare's contribution ($\tilde{S}_{\text{BU}}$) weighs in on the *heatmap*, gradually bringing out the visually salient elements of the scene.
- **$\alpha = 1$ (purely *bottom-up*):** the target prompt is no longer taken into account and the result corresponds solely to UniRare's output $\tilde{S}_{\text{BU}}$.

---

### 5. Analysis questions

To wrap up this part of the project, we answer the two research questions asked at the start of this chapter by comparing how the models behave on real photographs (*Ground Truth*, GT) and on 3D Gaussian Splatting renders (3DGS, R) across all **103 test views** split across the four dataset configurations (**Layout A** and **Layout B**, each in **TP** and **TA** conditions).

---

#### 5.1. Does the algorithm find the target?

To answer this first question, we evaluate how well the requested targets (**keyboard** in Layout A, **mouse** in Layout B) are localized using three complementary approaches: *top-down* guided search via simulated trajectories (**ScanDDM**), purely visual *bottom-up* saliency (**UniRare**), and the **weighted fusion** $S_\alpha$ combining both sources of information.

##### Experimental protocol and metric definitions

###### 1. Shared experimental setup

The evaluation covers **four configurations** coming from two distinct scene arrangements (*layouts*):

| Configuration | Scene layout | Target object | Resolution | Total views | TP views (target visible) | TA views (no target) | Mean / median target area (min – max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Clean scene (~6 objects) | Keyboard (`keyboard`) | $457 \times 838$ | 26 | **16** | **10** | 10.02% / 6.77% (0.71% – 30.19%) |
| **Layout A — TA** | Clean scene (no target) | Keyboard (`keyboard`) | $456 \times 834$ | 25 | **0** | **25** | — |
| **Layout B — TP** | Cluttered scene (~20 objects) | Mouse (`mouse`) | $456 \times 837$ | 26 | **14** | **12** | 0.93% / 0.82% (0.32% – 2.89%) |
| **Layout B — TA** | Cluttered scene (no target) | Mouse (`mouse`) | $456 \times 837$ | 26 | **0** | **26** | — |

The second layout combines **two major difficulties** compared to the first: much heavier visual clutter (around twenty distractors) and a target that is **almost 11 times smaller in average apparent area** (**0.93%** vs. **10.02%** of the image). In total, the evaluation covers **30 TP views** (1,500 simulated trajectories per condition) and **73 TA views** (22 out-of-frame views inside the TP scenes and 51 views from the two dedicated TA sequences).

Original photos (GT) and 3DGS renders (R) go through a strictly symmetrical protocol: for each view, ScanDDM simulates **$N = 50$ virtual observers** with the exact same fixed random seed in both conditions (`seed = 42`). A second independent run on the original photos (*Noise Floor*, `seed = 43`) estimates the intrinsic stochastic variability of the model — that is, the randomness inherent to the diffusion process, as opposed to deterministic behavior.

###### 2. Views with target present (*Target Present*, TP)

- **Definition of *Target Hit*:** each visible target is bounded by a 2D bounding box $B = [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$ from the [Search scenes and 3DGS reconstruction](#search-scenes-and-3dgs-reconstruction) LabelMe annotations. A simulated fixation at coordinates $(x, y)$ counts as a ***Target Hit*** when it falls inside this box expanded by a **uniform fixed margin $m = 15$ pixels** on each side:
  $$x \in [x_{\min} - m,\; x_{\max} + m] \quad \text{and} \quad y \in [y_{\min} - m,\; y_{\max} + m]$$
  This uniform margin accounts for the sharp vision zone around the fixated point (foveal tolerance) as well as small annotation inaccuracies. It is intentionally fixed in pixels (rather than as a percentage of the box) so that it stays independent of object size; a sensitivity study across $m \in \{5, 10, 15, 20, 30\}$ pixels then checks that our conclusions do not depend on this threshold. Each trajectory is evaluated with a maximum budget of **$K_{\max} = 10$ fixations**.

- **Cumulative probability $TFP(k)$ and normalized area ($TFP\text{-}AUC$):** following the standard *COCO-Search18* protocol, the cumulative *Target Fixation Probability* measures, for each rank $k \in \{1, \dots, 10\}$, the proportion of the $N$ trajectories that have already reached the target in at most $k$ fixations:
  $$TFP(k) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\!\left[k_{\text{hit}, i} \le k\right]$$
  This monotonically increasing curve shows both immediate detection ($TFP(1)$) and the final success rate ($TFP(10)$). To summarize the whole curve into a single score able to tell apart a fast search from a late search with the same final success rate, we compute the area under the curve using the **trapezoidal rule**, and normalize it by the theoretical maximum area ($K_{\max} - 1 = 9$) to get a score in $[0, 1]$:
  $$TFP\text{-}AUC = \frac{1}{K_{\max} - 1} \sum_{k=1}^{K_{\max} - 1} \frac{TFP(k) + TFP(k+1)}{2}$$
  The closer $TFP\text{-}AUC$ is to $TFP(10)$, the earlier the target is found in the sequence.

- **Number of fixations and time to target:** for each trajectory that reaches the target, we record the rank $k_{\text{hit}}$ of the first winning fixation as well as the cumulative time before detection, defined as the sum of the durations of fixations **preceding** that *hit* ($0\,\text{s}$ if the target is hit on $k = 1$). Both indicators are computed **only on successful trajectories**: assigning an arbitrary value to failures would mix two separate things (the failure rate, already measured by $TFP(10)$, and time efficiency when the target is actually found).

- **Localization on saliency maps (UniRare, $V_{TD}$, and fusion $S_\alpha$):** the continuous maps from UniRare ($S_{BU}$), ScanDDM's *top-down* prior ($V_{TD}$), and their weighted fusion $S_\alpha = (1-\alpha)\tilde{V}_{TD} + \alpha\tilde{S}_{BU}$ ($\alpha \in \{0;\ 0.25;\ 0.50;\ 0.75;\ 1\}$) are evaluated on the strict box $B$ (and checked with $+15$ pixels) using four criteria consistent with section 2.3:
  - **Target mass ($\text{Mass}_{\text{box}}$):** fraction of the map's total energy concentrated on the target,
    $$\text{Mass}_{\text{box}} = \frac{\sum_{(x,y) \in B} S(x,y)}{\sum_{\text{all } (x,y)} S(x,y)}$$
  - **Enrichment factor over chance:** ratio $\text{Mass}_{\text{box}} / \text{Area}_{\text{box}}$, where $\text{Area}_{\text{box}}$ (*Box area fraction*) is the fraction of image area covered by the box. A value of $1\times$ corresponds to a uniform map (chance level); this ratio is essential to fairly compare the Layout A keyboard (10.0%) and the Layout B mouse (0.93%).
  - **Global peak inside the box (*Max-in-box* / *Peak hit*):** binary indicator checking whether the global maximum $\arg\max_{(x,y)} S(x,y)$ falls inside the target box, averaged over all TP views.
  - **Target coverage at 0.5 (`Cov@0.5`):** proportion of pixels inside the box whose saliency normalized to $[0, 1]$ is at least $0.5$.

###### 3. Views without visible target (*Target Absent*, TA)

When the target is absent, *Target Hit* no longer applies: instead, we evaluate how the algorithm explores the scene and which regions draw its attention.

- **Spatial entropy of fixations:** all simulated fixations (within the limit of the first $K_{\max} = 10$ fixations) are projected onto a fixed spatial grid of **$16 \times 9$ cells** ($M = 144$ cells, matched to the portrait aspect ratio of the images so that cells are roughly square). Writing $p_c$ for the proportion of fixations falling into cell $c$, the Shannon entropy (in bits) and its normalized version in $[0, 1]$ are given by:
  $$H = -\sum_{c=1}^{M} p_c \log_2(p_c), \qquad H_{\text{norm}} = \frac{H}{\log_2(M)} \quad (\text{with } \log_2(144) \approx 7.17\text{ bits})$$
  A **low** entropy means the model locks onto a few false positives, while a **high** entropy indicates broad, spread-out exploration of the scene.
- **Central bias and attractor zones (distractors):** entropy is paired with the average distance to the center (normalized by the half-diagonal), radial dispersion (in pixels), and the share of fixations concentrated on the dominant cell (**main hotspot**).

---

##### TP Results — Simulated trajectories (ScanDDM: Layout A vs Layout B)

The table below summarizes ScanDDM's search performance on the **16 TP views of Layout A** (keyboard), the **14 TP views of Layout B** (mouse), and the combined total of **30 TP views**:

| Scene / Aggregate | Condition | TP views (trajectories) | `TFP@1` | `TFP@2` | `TFP@10` | `TFP-AUC` | Fixations to target (mean / med.) | Time to target (mean / med.) | Wilcoxon Render − GT (`AUC` / `TFP@10`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A (keyboard)** | **Photos (GT)** | 16 (800) | 28.0% | 75.5% | **76.8%** | **0.738** | 1.67 / 2.0 | 0.347 s / 0.258 s | — |
| **Layout A (keyboard)** | **3DGS Renders** | 16 (800) | 27.8% | 74.1% | **75.2%** | **0.723** | 1.67 / 2.0 | 0.358 s / 0.265 s | $\Delta = 0.000$, $p = 0.496$ / $p = 0.180$ |
| **Layout A (keyboard)** | **Noise Floor** | 16 (800) | 28.1% | 75.2% | **76.6%** | **0.735** | 1.68 / 2.0 | 0.370 s / 0.260 s | — |
| **Layout B (mouse)** | **Photos (GT)** | 14 (700) | 6.3% | 23.4% | **25.3%** | **0.240** | 1.84 / 2.0 | 0.361 s / 0.308 s | — |
| **Layout B (mouse)** | **3DGS Renders** | 14 (700) | 5.7% | 33.4% | **41.0%** | **0.379** | 2.10 / 2.0 | 0.512 s / 0.390 s | $\Delta = +0.010$, **$p = 0.028$** / **$p = 0.025$** |
| **Layout B (mouse)** | **Noise Floor** | 14 (700) | 6.6% | 21.3% | **24.0%** | **0.227** | 1.84 / 2.0 | 0.381 s / 0.321 s | — |
| **Combined total (A + B)** | **Photos (GT)** | 30 (1,500) | 17.9% | 51.2% | **52.7%** | **0.505** | 1.71 / 2.0 | 0.350 s / 0.264 s | — |
| **Combined total (A + B)** | **3DGS Renders** | 30 (1,500) | 17.5% | 55.1% | **59.3%** | **0.563** | 1.81 / 2.0 | 0.407 s / 0.304 s | — |
| **Combined total (A + B)** | **Noise Floor** | 30 (1,500) | 18.1% | 50.1% | **52.1%** | **0.498** | 1.72 / 2.0 | 0.372 s / 0.284 s | — |

###### 1. Layout A (clean scene, "keyboard" target): fast and very reliable localization as soon as the target is readable

- **Fast dynamics:** a bit over a quarter of trajectories already hit the keyboard on the 1st fixation (on close-up views where the object is centered), then detection jumps by the 2nd fixation (**75.5%** on GT, **74.1%** on renders) and peaks at **76.8%** (GT) and **75.2%** (renders) within 10 fixations. On successful trials, the target is found in **1.67 fixations** on average (median of 2 fixations, or **~0.26 s**).
- **Clear apparent size threshold:** on photos, **12 out of 16 views** (all those where the keyboard covers at least **2.9%** of the image) reach **100%** success, **1 intermediate view** (target at **1.9%**) stays partial (**28%** on GT, **26%** on renders), and **3 views** completely fail (**0%**). Those three failures systematically correspond to the smallest boxes (between **0.71%** and **1.28%** of the image, at a grazing angle), reflecting an intrinsic limitation of CLIPSeg.
- **GT vs render equivalence and margin robustness:** paired Wilcoxon tests show no significant drop caused by 3DGS ($p = 0.496$ on AUC, $p = 0.180$ on `TFP@10`). The average gap (−1.5 points) comes almost entirely from a single view (target at 4.6%) dropping from **100% to 78%**. When varying the margin from **5 to 30 pixels**, `TFP-AUC` moves very smoothly from **0.725 to 0.764** (GT) and from **0.711 to 0.752** (renders).

###### 2. Layout B (cluttered scene, "mouse" target): sharp drop due to small size and clutter, with an unexpected 3DGS render effect

- **Sharp drop in absolute performance:** in the cluttered scene, the mouse only covers **0.93%** of the image on average (every box except one is under 1.3%, which is the exact size range that already caused Layout A to fail). The final rate `TFP@10` drops to **25.3%** on original photos (**51.5 points** lower than on Layout A, `AUC = 0.240`) and **41.0%** on 3DGS renders (`AUC = 0.379`). First-fixation detection becomes rare (**6.3%** on GT, **5.7%** on renders), and even when the mouse is found, it requires slightly more exploration (**1.84** to **2.10** fixations; **0.361 s** to **0.512 s**).
- **A fragmented profile:** unlike the very binary Layout A, performance on Layout B is much more spread out: on GT, only **1 out of 14 views** reaches 100%, **6 views** get partial detection, and **7 views** completely fail (0%). On 3DGS renders, **3 out of 14 views** reach 100%, **6 views** are partial, and **5 views** remain at 0%.
- **Statistically significant increase on 3DGS renders:** unlike Layout A, 3DGS renders score significantly higher than real photos here (`+15.7` points on `TFP@10`, Wilcoxon $p = 0.025$; `+0.139` on AUC, $p = 0.028$, with up to `+80` points on the best view for a target at 0.96% of the image). This does not mean the mouse is physically better reconstructed in 3DGS; instead, it illustrates **CLIPSeg's non-linear sensitivity at its detection limit**: in a heavily cluttered scene, the slight smoothing of high-frequency background textures by 3DGS occasionally lowers the response on nearby distractors, which boosts the relative mass on the mouse (**11.2% $\rightarrow$ 16.0%**) and is enough to cross the Drift-Diffusion decision threshold on several views. Again, margin sensitivity (`5 → 30 px`) confirms the stability of this result (`TFP-AUC`: **0.217 $\rightarrow$ 0.278** on GT vs. **0.350 $\rightarrow$ 0.419** on renders).

---

##### TP Results — Saliency maps (UniRare, *top-down* prior, and fusion $S_\alpha$)

| Layout (mean target area) | Model / Weighting | Mean $\text{Mass}_{\text{box}}$ (`GT` / `R`) | Enrichment vs chance (`GT` / `R`) | Strict `Max-in-box` (`GT` / `R`) | `Max-in-box` $+15$ px (`GT` / `R`) | `Cov@0.5` (`GT` / `R`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A** (10.02%) | ***Top-down* prior only ($\alpha = 0$)** | **71.7%** / **69.1%** | **11.39×** / **8.82×** | **81.2%** / **68.8%** | 81.2% / 68.8% | 33.3% / 25.7% |
| **Layout A** | **Fusion $\alpha = 0.25$** | 37.9% / 36.8% | 4.55× / 3.86× | **81.2%** / **68.8%** | 81.2% / 68.8% | 35.7% / 27.5% |
| **Layout A** | **Fusion $\alpha = 0.50$** | 26.0% / 25.5% | 2.87× / 2.58× | **75.0%** / **68.8%** | 81.2% / 68.8% | 39.8% / 33.1% |
| **Layout A** | **Fusion $\alpha = 0.75$** | 19.5% / 19.3% | 2.05× / 1.94× | 31.2% / 25.0% | 31.2% / 25.0% | 23.5% / 18.2% |
| **Layout A** | **UniRare TempSal ($\alpha = 1$)** | 15.3% / 15.2% | 1.56× / 1.54× | 12.5% / 12.5% | 12.5% / 12.5% | 10.5% / 10.5% |
| **Layout A** | *UniRare — TranSalNetDense / Res / Unisal* | 14.0–17.4% / 13.8–17.3% | 1.57–1.88× / 1.52–1.88× | 6.2–12.5% / 12.5% | 6.2–12.5% / 12.5% | 2.2–11.4% / 3.0–10.7% |
| **Layout B** (0.93%) | ***Top-down* prior only ($\alpha = 0$)** | **11.2%** / **16.0%** | **9.31×** / **14.06×** | **21.4%** / **21.4%** | 21.4% / 21.4% | 23.2% / 27.4% |
| **Layout B** | **Fusion $\alpha = 0.25$** | 4.7% / 5.5% | 4.28× / 5.00× | **21.4%** / **21.4%** | 21.4% / 21.4% | 23.8% / 33.6% |
| **Layout B** | **Fusion $\alpha = 0.50$** | 3.2% / 3.5% | 3.17× / 3.43× | 14.3% / **21.4%** | 14.3% / 21.4% | 32.7% / 42.8% |
| **Layout B** | **Fusion $\alpha = 0.75$** | 2.6% / 2.7% | 2.67× / 2.77× | 14.3% / **21.4%** | 21.4% / 28.6% | 45.7% / 48.1% |
| **Layout B** | **UniRare TempSal ($\alpha = 1$)** | 2.2% / 2.2% | 2.39× / 2.41× | **0.0%** / **0.0%** | 7.1% / 7.1% | 32.7% / 34.1% |
| **Layout B** | *UniRare — TranSalNetDense / Res / Unisal* | 2.1–3.0% / 2.0–3.0% | 2.47–3.46× / 2.43–3.44× | 0.0–7.1% / 7.1–14.3% | 0.0–14.3% / 7.1–14.3% | 14.1–43.2% / 13.2–41.0% |

- **Key role of *top-down* guidance on both layouts:** even though the raw mass on Layout B looks low (**11.2%** on GT, **16.0%** on renders) because of the tiny size of the mouse (0.93%), its **enrichment factor stays in the same range as Layout A** (**9.31×** to **14.06×** chance, vs. **8.82×** to **11.39×** on the keyboard). So CLIPSeg does pick up a signal on the mouse, just too weak against all the distractors to put the global peak inside the box in more than **3 out of 14 views** (21.4%, vs. 13/16 = 81.2% on Layout A).
- **Insufficiency of pure *bottom-up* (UniRare):** without knowing the prompt, none of the four UniRare models reliably locates the target — strict *Max-in-box* caps at **6.2%–12.5%** on Layout A and falls to **0%–14.3%** on Layout B (`0%` for the fusion model `TempSal`), even though the mouse benefits from slight local contrast (`Cov@0.5` up to 43.2% for `TranSalNetDense`).
- **Fusion $S_\alpha$ trade-off:** a moderate weight ($\alpha \in [0.25;\ 0.50]$) preserves the *Max-in-box* rate of *top-down* guidance on both layouts while improving target coverage (`Cov@0.5` goes from 33.3% to 39.8% on Layout A GT, and from 23.2% to 32.7% on Layout B GT at $\alpha = 0.50$). On Layout B, when the *top-down* signal is weak, a *bottom-up* weight up to $\alpha = 0.75$ does not even collapse the target peak (unlike Layout A, where `Max-in-box` drops as soon as $\alpha = 0.75$).

---

##### TA Results — Behavior without a target (out-of-frame views and dedicated TA scenes)

The evaluation covers both the **views without a visible target** from the TP sequences and the **two dedicated TA sequences** (73 TA views in total):

| Scene | TA Type | Condition | TA views | Med. entropy $H$ (bits) | Med. $H_{\text{norm}}$ | Dist. to center | Radial disp. (px) | Hotspot `#1` | Wilcoxon $\Delta H_{\text{norm}}$ (R − GT) | $\lvert\Delta H_{\text{norm}}\rvert$ R vs Noise Floor (*p*) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Out-of-frame views | `gt` / `renders` (`NF`) | 10 | 2.25 / 2.21 (2.22) | **0.313** / **0.309** (0.309) | 0.331 / 0.259 | 65.1 / 55.6 | **49.5%** / **51.0%** | $+0.0072$ `[-0.0283, +0.0230]` ($p = 0.922$) | 0.0242 vs 0.0145 ($p = 0.106$) |
| **Layout A — TA** | Dedicated TA scene | `gt` / `renders` (`NF`) | 25 | 2.20 / 2.15 (2.23) | **0.307** / **0.299** (0.311) | 0.358 / 0.349 | 74.1 / 76.7 | **49.5%** / **48.9%** | $-0.0054$ `[-0.0204, +0.0203]` ($p = 0.771$) | 0.0296 vs 0.0116 (**$p = 0.0003$**) |
| **Layout B — TP** | Out-of-frame views | `gt` / `renders` (`NF`) | 12 | 2.32 / 2.35 (2.32) | **0.323** / **0.328** (0.324) | 0.400 / 0.387 | 84.6 / 82.1 | **46.9%** / **46.4%** | $+0.0039$ `[-0.0058, +0.0220]` ($p = 0.470$) | 0.0122 vs 0.0089 ($p = 0.129$) |
| **Layout B — TA** | Dedicated TA scene | `gt` / `renders` (`NF`) | 26 | 2.33 / 2.61 (2.35) | **0.324** / **0.364** (0.328) | 0.304 / 0.319 | 67.4 / 75.2 | **48.7%** / **42.9%** | $+0.0109$ `[-0.0016, +0.0229]` ($p = 0.075$) | 0.0189 vs 0.0085 (**$p = 0.0007$**) |

- **Persistent lock-on to false positives:** across all TA conditions — including the two dedicated target-free sequences — ScanDDM never switches to uniform exploration. Entropy stays low ($H_{\text{norm}} \in [0.30;\ 0.36]$, meaning less than 37% of the theoretical maximum) and **43% to 51% of fixations** concentrate on a single grid cell.
- **Consistency between out-of-frame views and dedicated TA scenes:** the metrics measured on target-free views of TP scenes closely match those of the corresponding dedicated TA scenes. The cluttered Layout B shows slightly higher entropy ($H_{\text{norm}} \approx 0.32\text{--}0.36$ vs. $\approx 0.30\text{--}0.31$ on Layout A) and a slightly less dominant main hotspot, because the many objects on the desk create several competing false positives.
- **No directional bias, but real dispersion linked to $V_{TD}$ maps:** no TA scene shows a systematic shift in entropy between photos and renders ($p \ge 0.075$). However, on the two larger dedicated TA scenes ($n = 25$ and $n = 26$), the absolute amplitude $|\Delta H_{\text{norm}}|$ between renders and photos significantly exceeds the internal variability of the *Noise Floor* ($p = 0.0003$ on Layout A; $p = 0.0007$ on Layout B), and is directly explained by occasional drops in $V_{TD}$ map consistency (significant negative Spearman correlation between `CC(V_TD)` and $|\Delta H_{\text{norm}}|$: $\rho = -0.485$, $p = 0.014$ on Layout A TA; $\rho = -0.508$, $p = 0.008$ on Layout B TA).

##### Summary for Question 1

Across all 30 TP views from both layouts, ScanDDM reaches **`TFP@10` = 52.7%** (`AUC = 0.505`) on photos and **59.3%** (`AUC = 0.563`) on 3DGS renders, but this average hides a **major contrast driven by target apparent size and scene clutter**. When the target is visually clear (**Layout A**, keyboard covering 10.0% of the image on average), **ScanDDM locates it accurately and quickly** (**76.8%** on GT, **75.2%** on renders, 100% on every view where the target exceeds 2.9%). On the other hand, with a **small target in a cluttered scene** (**Layout B**, mouse covering 0.93% among around twenty objects), the success rate drops to **25.3%** on photos (**41.0%** on renders). In both layouts, **UniRare alone cannot locate the target** (`Max-in-box` $\le 14.3\%$), confirming the essential role of *top-down* guidance, while moderate fusion ($\alpha \in [0.25;\ 0.50]$) keeps target localization while stabilizing the maps. When the target is absent (73 TA views), ScanDDM stays locked onto a few distractors (~43% to 51% of fixations on a single hotspot). The core localization limits therefore come mostly from the **CLIPSeg** module (targets too small, semantic distractors, and false positives in TA).

---

#### 5.2. Does the algorithm behave the same way between images (GT) and renders (R)?

To answer this second question symmetrically for **UniRare** and **ScanDDM** across all **103 `(GT, Render)` view pairs**, we combine four complementary levels of analysis: (1) physical quality of the 3DGS renders (`PSNR`, `SSIM`) and attention map fidelity (`CC`, `SIM`, `KL`) with 95% bootstrap confidence intervals across all four UniRare architectures, ScanDDM ($V_{TD}$), and fusion $S_\alpha$; (2) **MultiMatch** scanpath similarity across all 5 trajectory dimensions (**Shape/Vector, Direction, Length, Position, Duration**) compared against the ***Noise Floor***; (3) population-level fixation density similarity (`FixGrid CC`, `FixGrid SIM`, centroid shift) with **paired median differences $\Delta$ and 95% bootstrap CIs**; and (4) view-by-view scatter plots and **Spearman correlations** between 3DGS reconstruction quality (`PSNR` / `SSIM`) and visual-search divergence.

##### 1. Physical quality of 3DGS renders and attention map consistency

All four scenes achieve high-fidelity 3DGS reconstruction overall (median `PSNR` from **30.80 dB** to **32.42 dB**, median `SSIM` from **0.947** to **0.954**, slightly lower on the cluttered Layout B TP scene). Because UniRare ($S_{BU}$) and CLIPSeg ($V_{TD}$) are deterministic at inference time, their intrinsic noise floor on identical inputs is trivial (`CC = 1.000`, `SIM = 1.000`, `KL = 0.000`), so any deviation between $S(I_k)$ and $S(\hat{I}_k)$ directly reflects the visual difference introduced by 3DGS rendering:

| Scene (views) | 3DGS quality: med. `PSNR` [95% CI] / `SSIM` | ScanDDM $V_{TD}$ ($\alpha = 0$): `CC` med. [95% CI] (`min`, `< 0.75`) | $V_{TD}$ `SIM` med. [95% CI] | $V_{TD}$ `KL` med. [95% CI] (`max`) | Fusion ($\alpha = 0.50$): `CC` med. [95% CI] (`min`) | UniRare `TempSal` ($\alpha = 1$): `CC` med. [95% CI] (`min`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** (26) | **32.42 dB** `[31.15, 33.78]` / **0.953** | 0.969 `[0.914, 0.997]` (0.171; 5) | 0.860 `[0.780, 0.963]` | 0.076 `[0.008, 0.176]` (2.75) | **0.986** `[0.980, 0.995]` (0.869) | **0.995** `[0.993, 0.996]` (0.987) |
| **Layout A — TA** (25) | **32.07 dB** `[30.01, 33.03]` / **0.953** | 0.870 `[0.810, 0.962]` (−0.028; 5) | 0.726 `[0.677, 0.793]` | 0.241 `[0.176, 0.467]` (17.96) | **0.971** `[0.953, 0.985]` (0.799) | **0.994** `[0.991, 0.996]` (0.972) |
| **Layout B — TP** (26) | **30.80 dB** `[29.54, 31.94]` / **0.947** | 0.964 `[0.938, 0.984]` (0.106; 6) | 0.840 `[0.767, 0.897]` | 0.111 `[0.037, 0.317]` (10.61) | **0.985** `[0.971, 0.993]` (0.830) | **0.996** `[0.992, 0.997]` (0.961) |
| **Layout B — TA** (26) | **32.28 dB** `[31.10, 32.81]` / **0.954** | 0.959 `[0.920, 0.980]` (−0.032; 3) | 0.846 `[0.793, 0.898]` | 0.098 `[0.046, 0.189]` (5.95) | **0.985** `[0.979, 0.991]` (0.825) | **0.994** `[0.994, 0.995]` (0.944) |

<img width="2384" height="682" alt="rq1_global_map_similarity" src="https://github.com/user-attachments/assets/bc5790b3-3410-4fd3-b322-c6a5eb232e73" />

###### Comparison of the four UniRare architectures (*bottom-up*)

Across all 103 GT/Render pairs, the four UniRare host models (`saliency_Itti`) exhibit near-total invariance to 3DGS rendering, with narrow confidence intervals and a completely stable ranking across all four scenes:

| UniRare model (`saliency_Itti`) | Median `CC` (range over 4 scenes) | Global mean `CC` | Min observed `CC` | Median `SIM` (range) | Median `KL` (range) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TempSal** *(fusion reference)* | **0.994 – 0.995** | **0.992** | 0.944 | **0.961 – 0.967** | **0.006 – 0.010** |
| **TranSalNetRes** | **0.993 – 0.994** | **0.991** | 0.926 | **0.960 – 0.966** | **0.006 – 0.009** |
| **TranSalNetDense** | **0.991 – 0.992** | **0.988** | 0.870 | **0.959 – 0.961** | **0.006 – 0.008** |
| **UNISAL** | 0.987 – 0.989 | 0.984 | 0.818 | 0.946 – 0.955 | 0.011 – 0.014 |

These results quantitatively confirm Section 2.3 across both layouts: **TempSal**, **TranSalNetRes**, and **TranSalNetDense** are virtually unaffected by switching from real photos to 3DGS renders, while **UNISAL** stays strong but consistently slightly behind (lower correlation, higher variance, and roughly twice the `KL` divergence).

###### Conditional sensitivity of ScanDDM ($V_{TD}$), asymmetric `KL` spikes, and stabilization via fusion

- **Contrast driven by semantic ambiguity:** on Layout A, median `CC(V_TD)` drops from **0.997** on the 16 views where the keyboard is visible to **0.916** on the 10 out-of-frame views and **0.870** on the dedicated TA scene. On Layout B (where the mouse covers < 1% of the image amidst ~20 objects), the pattern reverses: the **14 TP views** exhibit the lowest consistency (median `CC(V_TD)` = **0.943**, 5 views below 0.75, min `0.106`), while TA views stay at **0.959–0.976**. CLIPSeg therefore becomes vulnerable to subtle rendering differences **whenever its semantic signal is ambiguous** — either because no target is present or because a tiny target competes with heavy clutter.
- **Why `KL` spikes dramatically on outlier views:** because Kullback–Leibler divergence $D_{\text{KL}}(P \parallel Q)$ is asymmetric, it heavily penalizes "missed" activations where a region active on GT ($P_i > 0$) drops close to zero on the render ($Q_i \approx 0$). This produces extreme `KL` maxima (**17.96** on Layout A TA, **10.61** on Layout B TP) precisely on views where a secondary or false-positive CLIPSeg peak fades on the render (matching the qualitative behavior illustrated in Section 3.5.3).
- **Regularization by weighted fusion ($S_\alpha$):** whereas $V_{TD}$ alone yields **19/103 views** below `CC < 0.75`, **balanced fusion ($\alpha = 0.50$) completely eliminates severe drops**: **0/103 views** fall below `0.75` (minimum `CC` between **0.799** and **0.869**, median `KL` $\le 0.020$, maximum `KL` $\le 0.095$).

---

##### 2. Scanpath similarity vs. *Noise Floor*: MultiMatch and spatial density (`FixGrid`)

Because ScanDDM's Drift-Diffusion race is stochastic, raw scanpath similarity scores between GT and renders can only be interpreted alongside the **Noise Floor** — two independent runs on the same GT photos (`seed = 42` vs. `seed = 43`). We evaluate scanpath agreement at two complementary levels:

1. **Individual trajectory geometry and timing (`MultiMatch`):** computed with `multimatch-gaze` across all 5 dimensions (**Shape/Vector, Direction, Length, Position, Duration**) over 50 randomly shuffled observer pairs per view (`pairing = shuffled`, ensuring that `GT vs Render` does not gain an artificial advantage over `GT vs Noise Floor` from sharing observer indices).
2. **Population-level fixation density (`FixGrid`):** 2D smoothed fixation histograms (`16 × 9` grid aggregated over all $N = 50$ observers) measuring spatial correlation (`FixGrid CC`), distribution overlap (`FixGrid SIM`), and fixation centroid displacement (px).

For both families, we report the **paired view-by-view median difference $\Delta = \text{median}(M_{\text{Render}, k} - M_{\text{NF}, k})$** with **95% bootstrap confidence intervals** and **Wilcoxon signed-rank $p$-values**.

###### A. MultiMatch scanpath similarity (`GT vs Render` vs. `GT vs Noise Floor`)

| Scene | Subset (views) | Shape (R / NF) | Direction (R / NF) | Length (R / NF) | Position (R / NF) | Duration (R / NF) | 5-dim Mean (R / NF) | Paired $\Delta$ [95% CI] (*p*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | `ALL` (26) | 0.983 / 0.984 | 0.708 / 0.717 | 0.984 / 0.984 | 0.958 / 0.967 | 0.573 / 0.573 | **0.842** / 0.842 | $-0.003$ `[-0.008, +0.002]` ($p = 0.116$) |
| **Layout A — TP** | **`TP` (16)** | **0.983** / 0.983 | **0.714** / 0.721 | **0.983** / 0.982 | **0.956** / 0.959 | **0.567** / 0.565 | **0.843** / 0.841 | **$-0.001$ `[-0.008, +0.005]` ($p = 0.597$)** |
| **Layout A — TP** | `TA` (10) | 0.984 / 0.985 | 0.698 / 0.713 | 0.985 / 0.985 | 0.963 / 0.971 | 0.577 / 0.581 | **0.840** / 0.846 | $-0.007$ `[-0.040, +0.004]` ($p = 0.131$) |
| **Layout A — TA** | **`ALL` (25)** | 0.984 / 0.985 | 0.701 / 0.725 | 0.985 / 0.985 | 0.956 / 0.973 | 0.575 / 0.584 | **0.839** / 0.852 | **$-0.010$ `[-0.023, -0.001]` ($p < 0.001$)** |
| **Layout B — TP** | `ALL` (26) | 0.984 / 0.985 | 0.706 / 0.710 | 0.984 / 0.985 | 0.964 / 0.970 | 0.574 / 0.580 | **0.841** / 0.845 | $-0.006$ `[-0.011, -0.001]` ($p = 0.006$) |
| **Layout B — TP** | **`TP` (14)** | 0.984 / 0.985 | 0.695 / 0.709 | 0.984 / 0.985 | **0.925** / 0.965 | 0.574 / 0.584 | **0.837** / 0.842 | **$-0.009$ `[-0.017, -0.002]` ($p = 0.007$)** |
| **Layout B — TP** | `TA` (12) | 0.984 / 0.984 | 0.722 / 0.710 | 0.984 / 0.985 | 0.969 / 0.971 | 0.577 / 0.575 | **0.846** / 0.846 | $-0.002$ `[-0.011, +0.003]` ($p = 0.339$) |
| **Layout B — TA** | **`ALL` (26)** | 0.984 / 0.984 | 0.703 / 0.729 | 0.984 / 0.985 | 0.963 / 0.970 | 0.570 / 0.578 | **0.842** / 0.848 | **$-0.009$ `[-0.012, +0.001]` ($p = 0.002$)** |

<img width="3221" height="817" alt="rq2_multimatch_gt_vs_nf" src="https://github.com/user-attachments/assets/97cdf5bc-82ab-4bcc-932e-94cf732c1f89" />

- **Trajectory geometry and timing are largely preserved:** across all four scenes, the 5-dimension MultiMatch mean on renders (**0.837–0.846**) stays within **0.001 to 0.010** of the stochastic Noise Floor (**0.841–0.852**). **Shape** (**0.983–0.984**) and **Length** (**0.983–0.985**) match the Noise Floor to three decimal places everywhere, and **Duration** (**0.567–0.577** vs. **0.565–0.584**) shows negligible render distortion (the ~0.57 ceiling reflects ScanDDM's inherent diffusion-time variability between observers).
- **Exact statistical equivalence on readable targets (`Layout A — TP`):** on the 16 TP views of Layout A, scanpaths on 3DGS renders are **statistically indistinguishable from a second random run on the original photographs** (paired $\Delta = -0.001$ `[-0.008, +0.005]`, $p = 0.597$; overall 26-view scene $p = 0.116$). The same holds for the stable out-of-frame TA subset of Layout B TP ($\Delta = -0.002$, $p = 0.339$).
- **Localized drops in *Position* and *Direction* under semantic ambiguity:** small but statistically significant drops emerge in the exact three regimes where CLIPSeg's prior $V_{TD}$ is ambiguous:
  - **Layout B — TP (`TP` views, $n = 14$):** records the largest **Position** drop (**0.925** vs. **0.965**, $-0.040$; 5-dim $\Delta = -0.009$, $p = 0.007$), reflecting the shift from competing distractors onto the tiny mouse on renders.
  - **Dedicated TA scenes (`Layout A — TA` and `Layout B — TA`):** show modest drops in **Direction** (**0.701** vs. **0.725** on A; **0.703** vs. **0.729** on B) and **Position** (**0.956** vs. **0.973** on A), yielding paired $\Delta = -0.010$ ($p < 0.001$) and $\Delta = -0.009$ ($p = 0.002$).

###### B. Population-level spatial density (`FixGrid`) with paired median $\Delta$ [95% CI]

| Scene | Subset (views) | `FixGrid CC` (R / NF) | Paired $\Delta$ `CC` [95% CI] (*p*) | `FixGrid SIM` (R / NF) | Paired $\Delta$ `SIM` [95% CI] (*p*) | Centroid Shift px (R / NF) | Paired $\Delta$ Shift px [95% CI] (*p*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | `ALL` (26) | 0.994 / 0.998 | $-0.0043$ `[-0.0366, -0.0006]` ($p < 0.001$) | 0.930 / 0.962 | $-0.0357$ `[-0.1214, -0.0041]` ($p < 0.001$) | 6.1 / 2.6 | $+2.6$ `[+0.5, +19.2]` ($p = 0.001$) |
| **Layout A — TP** | **`TP` (16)** | **0.995** / 0.997 | **$-0.0007$ `[-0.0286, +0.0002]` ($p = 0.051$)** | **0.949** / 0.961 | $-0.0090$ `[-0.0919, -0.0004]` ($p = 0.034$) | **4.8** / 3.0 | **$+1.4$ `[-0.1, +14.7]` ($p = 0.051$)** |
| **Layout A — TP** | `TA` (10) | 0.966 / 0.998 | $-0.0315$ `[-0.9187, -0.0010]` ($p = 0.010$) | 0.860 / 0.962 | $-0.1019$ `[-0.7503, -0.0111]` ($p = 0.010$) | 17.1 / 1.8 | $+14.0$ `[+0.2, +132.0]` ($p = 0.020$) |
| **Layout A — TA** | **`ALL` (25)** | 0.917 / 0.999 | **$-0.0830$ `[-0.1721, -0.0227]` ($p < 0.001$)** | 0.788 / 0.976 | **$-0.1597$ `[-0.2842, -0.0785]` ($p < 0.001$)** | **25.8** / 1.9 | **$+25.1$ `[+7.5, +30.1]` ($p < 0.001$)** |
| **Layout B — TP** | `ALL` (26) | 0.990 / 0.998 | $-0.0067$ `[-0.1465, -0.0012]` ($p < 0.001$) | 0.919 / 0.963 | $-0.0537$ `[-0.2550, -0.0128]` ($p < 0.001$) | 9.3 / 2.0 | $+5.4$ `[+1.9, +42.2]` ($p < 0.001$) |
| **Layout B — TP** | **`TP` (14)** | 0.925 / 0.998 | **$-0.0098$ `[-0.4689, -0.0007]` ($p = 0.001$)** | 0.793 / 0.960 | **$-0.0821$ `[-0.4475, -0.0160]` ($p < 0.001$)** | **36.5** / 2.1 | **$+16.1$ `[+2.1, +81.3]` ($p < 0.001$)** |
| **Layout B — TP** | `TA` (12) | 0.993 / 0.998 | $-0.0054$ `[-0.1863, -0.0008]` ($p = 0.002$) | 0.934 / 0.966 | $-0.0346$ `[-0.2345, -0.0077]` ($p = 0.001$) | 6.1 / 2.0 | $+4.2$ `[+1.3, +37.9]` ($p < 0.001$) |
| **Layout B — TA** | **`ALL` (26)** | 0.978 / 0.999 | $-0.0216$ `[-0.0726, -0.0012]` ($p < 0.001$) | 0.884 / 0.974 | $-0.0738$ `[-0.1476, -0.0085]` ($p < 0.001$) | 10.8 / 2.4 | $+8.2$ `[+1.4, +20.5]` ($p < 0.001$) |

- **Statistical significance vs. practical magnitude:** aggregating over $N = 50$ observers makes the `FixGrid` Noise Floor razor-tight (`CC = 0.997–0.999`, centroid shift only `1.8–3.0 px`), so even minute rendering differences become statistically significant ($p \le 0.002$). Reading the **paired median $\Delta$ and 95% CIs** separates negligible effects from real behavioral shifts:
  - On **`Layout A — TP` (16 TP views)** and **`Layout B — TP` (12 TA views)**, the practical effect is tiny (`ΔCC = -0.0007` and `-0.0054`; centroid shift `+1.4 px` and `+4.2 px` on a 456×838 image).
  - On **`Layout A — TA`** (`ΔSIM = -0.160`, centroid shift `+25.1 px` `[+7.5, +30.1]`) and **`Layout B — TP` (14 TP views)** (`ΔSIM = -0.082`, centroid shift `+16.1 px` `[+2.1, +81.3]`, wide upper CI driven by views where the mouse flips between miss and hit), the spatial shift is both statistically and behaviorally substantial — in exact agreement with MultiMatch's Position and Direction drops.

---

##### 3. Does a worse reconstruction lead to a worse search? (`PSNR` / `SSIM` vs. divergence)

Plotting view-by-view `PSNR` and `SSIM` against map fidelity, MultiMatch similarity, and TP search-metric shifts reveals a **sharp dissociation between bottom-up and top-down models**:

<img width="2591" height="1860" alt="rq2_psnr_vs_divergence_overview" src="https://github.com/user-attachments/assets/2dbe4f7d-326f-4064-b70b-2416e1f50d0d" />

| Scene | `PSNR` vs `CC(UniRare)` | `SSIM` vs `CC(UniRare)` | `PSNR` vs `CC(V_TD)` | `PSNR` vs `FixGrid CC` | `PSNR` vs $\lvert\Delta \text{AUC}\rvert$ (TP) | `PSNR` vs $\lvert\Delta H_{\text{norm}}\rvert$ (TA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | **$\rho = +0.528$** ($p = 0.006$) | **$\rho = +0.427$** ($p = 0.030$) | $+0.142$ ($p = 0.489$) | $+0.220$ ($p = 0.281$) | $-0.159$ ($p = 0.556$) | $-0.455$ ($p = 0.187$) |
| **Layout A — TA** | **$\rho = +0.670$** ($p = 0.0002$) | **$\rho = +0.602$** ($p = 0.001$) | $+0.135$ ($p = 0.521$) | $+0.324$ ($p = 0.114$) | — | $-0.016$ ($p = 0.939$) |
| **Layout B — TP** | **$\rho = +0.688$** ($p = 0.0001$) | **$\rho = +0.795$** ($p < 10^{-5}$) | $-0.358$ ($p = 0.073$) | $-0.121$ ($p = 0.555$) | $-0.263$ ($p = 0.364$) | $+0.587$ ($p = 0.045$) |
| **Layout B — TA** | **$\rho = +0.566$** ($p = 0.003$) | $+0.351$ ($p = 0.079$) | $-0.168$ ($p = 0.412$) | $-0.032$ ($p = 0.878$) | — | $+0.097$ ($p = 0.638$) |

- **Yes for UniRare (*bottom-up*), though the absolute impact stays tiny:** on **all four scenes without exception**, higher view-level `PSNR` (and `SSIM` in 3/4 scenes) monotonically improves UniRare map fidelity ($\rho \in [+0.528,\ +0.688]$, $p \le 0.006$ for PSNR; up to $\rho = +0.795$, $p < 10^{-5}$ for SSIM on Layout B TP). Because UniRare relies on low- and mid-level CNN contrast and feature rarity across the entire frame, global blur or photometric error directly tracks its small residual deviations.
- **No for ScanDDM (*top-down*):** across all four scenes, global `PSNR` and `SSIM` show **no systematic monotonic relationship** with `CC(V_TD)`, `FixGrid CC`, or $|\Delta \text{TFP-AUC}|$ ($p > 0.07$ everywhere). Even the single nominally significant ScanDDM correlation (`PSNR` vs. $|\Delta H_{\text{norm}}|$ on the 12 TA views of Layout B TP, $\rho = +0.587$, $p = 0.045$) runs in the *opposite* direction — confirming that a high whole-image PSNR (> 32 dB) does not prevent local semantic flips in CLIPSeg when a small critical region (the mouse or a dark distractor) undergoes slight texture smoothing.

##### Summary for Question 2

Overall, **visual-search algorithms behave very consistently between real photographs and 3DGS renders, with a clear structural split between bottom-up and top-down mechanisms**:

1. **UniRare (*bottom-up*)** is nearly invariant to 3DGS reconstruction across both layouts (median `CC` **0.991–0.995** for TempSal and TranSalNet; **0.987–0.989** for UNISAL), and its minor residual differences track global photometric quality (`PSNR` / `SSIM`).
2. **ScanDDM (*top-down*)** behaves **statistically identically to the stochastic Noise Floor** when the target is clearly readable (**Layout A — TP**: MultiMatch $\Delta = -0.001$, $p = 0.597$; `FixGrid CC` $\Delta = -0.0007$, $p = 0.051$; no drop in `TFP@10` or `TFP-AUC`). However, MultiMatch and paired `FixGrid` CIs confirm that 3DGS rendering induces real — though moderate — spatial and directional shifts whenever CLIPSeg operates in an **ambiguous regime**: on dedicated TA scenes (MultiMatch $\Delta = -0.010$ / $-0.009$, centroid shift $+25.1\text{ px}$ on A and $+8.2\text{ px}$ on B) and on tiny-target cluttered TP views (**Layout B — TP**: MultiMatch Position drops from **0.965** to **0.925**, centroid shift $+16.1\text{ px}$, and `TFP@10` paradoxically rises from **25.3%** to **41.0%** via distractor smoothing). Because these effects are local and semantic, global `PSNR`/`SSIM` does not predict them.
3. **Weighted fusion ($S_\alpha$, $\alpha \in [0.25,\ 0.50]$)** effectively bridges both behaviors: it suppresses all severe $V_{TD}$ outliers (`0/103` views below `CC = 0.75` at $\alpha = 0.50$) while retaining target guidance.

---

#### 5.3. Limitations and scope

- **Target-size and clutter confound between layouts:** Layout A (`keyboard`, 10.02% mean area) and Layout B (`mouse`, 0.93% mean area) differ in both object clutter (~6 vs. ~20 objects) and target apparent size (~11× ratio), so the sharp drop in absolute TP localization on Layout B reflects both factors jointly.
- **Single 3DGS implementation evaluated:** all renders in this benchmark come from the original 3DGS implementation (30k iterations). Comparing the alternative 3DGS implementation from [last section](#search-scenes-and-3dgs-reconstruction) as an additional input (listed under *Going further* in the project brief) remains an open extension.
- **Perceptual and local quality metrics:** quality correlations use whole-image `PSNR` and `SSIM`; extending this check with per-view `LPIPS` from [Search scenes and 3DGS reconstruction](#search-scenes-and-3dgs-reconstruction) or local bounding-box `PSNR` would further test how fine target-level rendering artefacts affect CLIPSeg.
- **TA distractor quantification:** because LabelMe bounding boxes only annotate the target object (not every background distractor), TA distractor analysis combines quantitative spatial dispersion (entropy, hotspot share) with qualitative visual inspection of hotspot overlays.

## Behavioural study in VR

### Objective

We investigated how people search for a named object in a reconstructed scene and compared the relative difficulty of the scenes with the algorithmic benchmark. The participant explored each scene in VR and reported whether the target was present or absent.

### Experimental setup

We used an **HTC Vive Pro Eye** with SteamVR and VIVE Console for eye tracking. The [EyeNavGS Vive Pro Eye fork](https://github.com/Adrikinart/EyeNavGS_Software/tree/vive-pro-eye-tutorial) displayed the reconstructed scenes and recorded the view and gaze of each eye. [EyeNavGS paper](https://doi.org/10.1145/3746027.3758265)

Layout A used a keyboard as the target and Layout B used a mouse. Each layout had target-present and target-absent variants and five predefined starting poses. During a trial, the participant could turn and look around from the assigned position. [Starting pose setup](WP3%20-%20Behavioural%20study%20in%20VR/initial_positions/README.md)

### Experimental procedure

1. Calibrate the headset for each participant.
2. Show the participant the name of the target object.
3. Ask the participant to search and say whether the target is present or absent. The assistant logs the answer and its time.
4. Vary the target, layout, target presence and starting pose across trials.
5. Process the recordings to extract search metrics and generate gaze replays.

### Experiment interface

The dashboard wraps the scene launcher, recorder and export tools in a single interface. The operator can launch a trial, see its condition and starting pose, monitor recording and session progress, and log the response. A separate export panel opens saved trials and generates replays or metrics for individual recordings or the whole session. [Dashboard README](WP3%20-%20Behavioural%20study%20in%20VR/search_experiments/README.md)

https://github.com/user-attachments/assets/b97d67a9-c91e-4b2b-8f1f-11e03093df52

### What is inside the CSV and how we process it

The EyeNavGS CSV records the viewpoint of each eye, the sample time, the gaze origin and direction, and whether the gaze sample is valid. It also includes eye measurements such as pupil size and eye openness when available. We use the same recording for two outputs.

![Illustrations of the camera view, gaze ray, sample timing and eye measurements](WP3%20-%20Behavioural%20study%20in%20VR/experiment-images/eyenavgs-csv.png)

#### Gaze replay

We reconstruct the recorded left and right eye views and display them side by side. An orange marker shows where the gaze projects in each view when the sample is valid and in frame. The replay shows how the participant explored the scene during the trial. [Replay README](WP3%20-%20Behavioural%20study%20in%20VR/replay/README.md)

![Stereo replay frame from trial T010 with orange gaze markers near the keyboard](WP3%20-%20Behavioural%20study%20in%20VR/experiment-images/stereo-gaze-replay.jpg)

#### Search metrics

We score the logged answer as a hit, miss, correct rejection or false alarm using the trial condition. The recording and response log give the **reaction time (RT)** from the start of the trial to the assistant's recorded response.

To estimate attention to the target, we combine its annotated boxes across calibrated camera views to define a small volume around the object. We use the eye position and gaze direction from the CSV to trace gaze rays into the scene. We group stable gaze samples into candidate fixations and count a fixation toward the target when most of its rays cross that volume.

![Workflow from target annotations and gaze rays to fixation metrics](WP3%20-%20Behavioural%20study%20in%20VR/experiment-images/target-volume-workflow.jpg)

| Metric                        | How it is obtained                                                                                |
| ----------------------------- | ------------------------------------------------------------------------------------------------- |
| Time to first fixation (TTFF) | Time from the start of the recording to the first detected target fixation.                       |
| Dwell                         | Sum of the durations of detected target fixations.                                                |
| Fixations before target       | Number of candidate fixations before the first detected target fixation.                          |
| Verification                  | Time from the first detected target fixation to the logged response, calculated as RT minus TTFF. |

An intersection indicates gaze directed toward the estimated target region, including cases where the target may have been occluded. The results table summarises the values supplied by the session export. [Metrics README](WP3%20-%20Behavioural%20study%20in%20VR/metrics/README.md)

### Results

The replay videos are available in the [Google Drive replay folder](https://drive.google.com/drive/folders/189fPBF1JQve5Szru6t9IAyzjuKmshd1H?usp=drive_link).

#### Layout A (keyboard)

| Measure | Target present (TP) | Target absent (TA) |
| --- | ---: | ---: |
| Accuracy | 100% (5/5) | 100% (5/5) |
| Hit / miss counts | 5 / 0 | n/a |
| Correct rejection / false alarm counts | n/a | 5 / 0 |
| Median correct-trial RT (s) | 5.19 | 6.87 |
| Median estimated TTFF (s) | 2.26 | 2.42 |
| Median estimated dwell (s) | 1.04 | 0.89 |
| Median fixations before target | 2 | 4 |
| Median verification (s) | 2.93 | 5.24 |

#### Layout B (mouse)

| Measure | Target present (TP) | Target absent (TA) |
| --- | ---: | ---: |
| Accuracy | 100% (5/5) | 100% (5/5) |
| Hit / miss counts | 5 / 0 | n/a |
| Correct rejection / false alarm counts | n/a | 5 / 0 |
| Median correct-trial RT (s) | 6.32 | 8.00 |
| Median estimated TTFF (s) | 2.26 | 1.19 |
| Median estimated dwell (s) | 1.13 | 0.44 |
| Median fixations before target | 4 | 1 |
| Median verification (s) | 3.21 | 6.81 |

The participant was able to explore both reconstructed scenes in VR and answered every trial in the results table correctly, locating every present target and correctly reporting when it was absent. The median response was slower for the mouse than for the keyboard when the target was present (6.32 s vs. 5.19 s). The pilot shows that the participant could complete the search task across the tested conditions.

## Conclusion

This project built and evaluated an end-to-end pipeline connecting real-world scene capture and 3D reconstruction ([**Search scenes and 3DGS reconstruction**](#search-scenes-and-3dgs-reconstruction)), algorithmic attention modeling ([**Algorithmic Visual Search Benchmark**](#algorithmic-visual-search-benchmark)), and human eye-tracking in VR ([**Behavioural study in VR**](#behavioural-study-in-vr)) to answer one overarching question:

> *Does a 3DGS reconstruction preserve the visual information that guides search, for algorithms and for humans?*

Across all three parts of the project, the answer is **yes—with clear boundary conditions**. High-fidelity 3DGS reconstructions preserve the geometric, photometric, and semantic cues required to guide both computational attention models and human observers, but the two exhibit distinct sensitivities when scene clutter increases, targets become small, or the target is absent.

### Overall Synthesis

| Dimension | Layout A — Low clutter (*keyboard*, 6–8 objects) | Layout B — High clutter (*mouse*, 20–25 objects) | Key takeaway |
| :--- | :--- | :--- | :--- |
| **Search scenes and 3DGS reconstruction** | Median `PSNR` **32.42 dB** (TP) / **32.07 dB** (TA), `SSIM` **0.953**; target accurately aligned inside GT boxes. | Median `PSNR` **30.80 dB** (TP) / **32.28 dB** (TA), `SSIM` **0.947–0.954**; target ~11× smaller (0.93% vs. 10.02% mean area). | COLMAP + depth-supervised 3DGS reliably reconstructs both clean and cluttered scenes. |
| **Algorithmic Visual Search Benchmark — Bottom-Up (UniRare)** | Near-invariant to rendering (median `CC` **0.991–0.995** for TempSal/TranSalNet; **0.987–0.989** for UNISAL); `Max-in-box` $\le 12.5\%$. | Same near-invariance across clutter; `Max-in-box` $\le 14.3\%$ (`0%` for TempSal). Residual errors track global `PSNR`/`SSIM` ($\rho \in [+0.53, +0.69]$). | 3DGS faithfully preserves low- and mid-level visual contrasts, though bottom-up saliency alone cannot locate the target. |
| **Algorithmic Visual Search Benchmark — Top-Down (ScanDDM)** | **TP:** `TFP@10` **76.8%** (GT) vs. **75.2%** (R); statistically indistinguishable from Noise Floor (MultiMatch $\Delta = -0.001$, $p = 0.597$).<br>**TA:** locks onto false positives (~49–51% on hotspot `#1`), centroid shift $+25.1$ px on A-TA. | **TP:** sharp drop to **25.3%** (GT) vs. **41.0%** (R) ($p = 0.025$); MultiMatch Position **0.965 $\to$ 0.925**, centroid shift $+16.1$ px.<br>**TA:** ~43–49% on hotspot `#1`, centroid shift $+8.2$ px on B-TA. | Top-down search is preserved on readable targets, but becomes locally sensitive to rendering smoothing under semantic ambiguity (tiny target or TA). |
| **Algorithmic Visual Search Benchmark — Fusion ($S_\alpha$)** | Balanced fusion ($\alpha \in [0.25, 0.50]$) maintains top-down peak localization while raising `Cov@0.5` (**33.3% $\to$ 39.8%**). | Eliminates all severe $V_{TD}$ drops (`0/103` views with `CC < 0.75` at $\alpha = 0.50$, vs. `19/103` for pure $V_{TD}$). | Combining bottom-up stability with top-down semantics yields the most consistent attention maps across GT and renders. |
| **Behavioural study in VR** | **100% accuracy** (5/5 TP hits, 5/5 TA correct rejections). Median RT: **5.19 s** (TP) / **6.87 s** (TA); **2** fixations before target (TP). | **100% accuracy** (5/5 TP hits, 5/5 TA correct rejections). Median RT: **6.32 s** (TP) / **8.00 s** (TA); **4** fixations before target (TP). | Humans actively explore the 3DGS worlds without confusion, showing the same difficulty gradient (B > A, TA > TP) while vastly outperforming ScanDDM under clutter. |

### Key Takeaways Across the Pipeline

1. **3DGS provides a faithful visual substrate for search (*Search scenes and 3DGS reconstruction*):** Using multi-view SfM poses from COLMAP and depth regularization from Depth Anything V2, the trained 3DGS models (~$10^6$ Gaussians at 30k iterations) achieved consistently high photometric fidelity (`PSNR` > 30.8 dB, `SSIM` $\ge 0.947$) and preserved exact spatial alignment of targets when ground-truth 2D annotations were projected onto rendered views.
2. **Algorithms preserve search behaviour, with a structural split between bottom-up and top-down cues (*Algorithmic Visual Search Benchmark*):** Across 103 paired `(GT, Render)` views, *bottom-up* saliency models (**UniRare**) proved almost completely invariant to 3DGS rendering, with tiny residual deviations monotonically explained by global `PSNR` and `SSIM`. In contrast, *top-down* goal-directed search (**ScanDDM**) matched its stochastic Noise Floor whenever the target was clearly legible (Layout A TP), but exhibited localized spatial and directional shifts whenever **CLIPSeg** operated in an ambiguous regime—namely on target-absent views and on the small, cluttered mouse in Layout B (where slight background smoothing paradoxically increased `TFP@10` from 25.3% to 41.0% by attenuating nearby distractors). Crucially, global `PSNR`/`SSIM` did not predict these local semantic shifts, whereas moderate **bottom-up/top-down fusion** ($\alpha \in [0.25, 0.50]$) regularized outlier views without sacrificing target guidance.
3. **Human observers confirm the relative difficulty gradient while overcoming algorithmic bottlenecks (*Behavioural study in VR* vs. *Algorithmic Visual Search Benchmark*):** In the EyeNavGS VR pilot, the participant achieved **100% accuracy** across all 20 trials (zero misses and zero false alarms), confirming that reconstructed 3DGS scenes retain sufficient visual and semantic fidelity for reliable human search. Relative scene difficulty aligned directly with the algorithmic benchmark: searching for the small mouse in the cluttered Layout B required longer reaction times (**6.32 s** vs. **5.19 s** in TP; **8.00 s** vs. **6.87 s** in TA) and twice as many fixations before hitting the target (**4** vs. **2** in TP). However, two key divergences stand out between humans and static 2D algorithms:
   - **Active 3D exploration resolves small-target failures:** Whereas ScanDDM struggled severely on static views of the tiny mouse (25.3%–41.0%), stereo immersion and active head/gaze movement in VR enabled effortless 100% detection.
   - **Exhaustive verification vs. false-positive lock-on in TA:** When the target was absent, the human participant spent longer verifying the scene (median RT **6.87 s** and **8.00 s**) to reach 100% correct rejections, whereas ScanDDM remained trapped on a handful of shape-similar distractors (43%–51% of fixations on a single hotspot).

### Limitations and Future Perspectives

While this integrated pipeline demonstrates the viability of 3DGS as a testbed for both algorithmic and human visual search, several methodological boundaries suggest clear directions for future work:

- **Scaling the VR study and adding a real-world baseline:** The *Behavioural study in VR* serves as a single-participant pilot (5 trials per condition). Expanding to a larger participant cohort—and comparing VR splat search against an equivalent real-world or high-resolution photographic baseline—would enable formal statistical inference on human gaze metrics and direct human-to-model scanpath comparisons.
- **Disentangling target size from scene clutter:** Because Layout A (*keyboard*, ~10% of frame) and Layout B (*mouse*, <1% of frame) vary simultaneously in object count and target scale, future scene designs should isolate these two factors independently.
- **Bridging static 2D benchmarks and active 3D exploration:** Extending the algorithmic benchmark to evaluate alternative 3DGS implementations, target-local perceptual metrics (such as per-box `PSNR` or `LPIPS`), and multi-view/360° active search models would bring computational predictions even closer to embodied human search in VR.

## References

<div id="refs" class="references csl-bib-body" data-entry-spacing="0">

<div id="ref-kerbl20233dgaussiansplattingrealtime" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">B. Kerbl, G. Kopanas, T.
Leimkühler, and G. Drettakis, “3D gaussian splatting for real-time
radiance field rendering.” 2023. Available:
<https://arxiv.org/abs/2308.04079></span>

</div>



<div id="ref-yang2024depthv2" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">L. Yang *et al.*, “Depth anything
V2.” 2024. Available: <https://arxiv.org/abs/2406.09414></span>

</div>

<div id="ref-Schonberger_2016_CVPR" class="csl-entry">

<span class="csl-left-margin"></span><span class="csl-right-inline">Schönberger, J. L. and Frahm, J.-M. “Structure-from-motion revisited,” in <em>proceedings of the IEEE conference on computer vision and pattern recognition (CVPR)</em>, 2016.</span>

</div>

<div id="ref-lelong2026unirare" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">T. Lelong, A. Kinart, and M.
Mancas, “UniRare: Framework reconciling bottom-up and top-down attention
in visual saliency,” in *Advances in visual computing*, in Lecture notes
in computer science. Springer Nature Switzerland, 2026, pp. 273–284.
doi:
[10.1007/978-3-032-14492-8_21](https://doi.org/10.1007/978-3-032-14492-8_21).</span>

</div>

<div id="ref-kong2021deeprare" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">P. Kong, M. Mancas, B. Gosselin,
and K. Po, “DeepRare: Generic unsupervised visual attention models.”
2021. Available: <https://arxiv.org/abs/2109.11439></span>

</div>

<div id="ref-droste2020unisal" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">R. Droste, J. Jiao, and J. A.
Noble, “Unified image and video saliency modeling,” in *Computer vision
– ECCV 2020*, in Lecture notes in computer science, vol. 12350.
Springer, 2020, pp. 419–435. doi:
[10.1007/978-3-030-58558-7_25](https://doi.org/10.1007/978-3-030-58558-7_25).</span>

</div>

<div id="ref-aydemir2023tempsal" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">B. Aydemir, L. Hoffstetter, T.
Zhang, M. Salzmann, and S. Süsstrunk, “TempSAL - uncovering temporal
information for deep saliency prediction,” in *Proceedings of the
IEEE/CVF conference on computer vision and pattern recognition (CVPR)*,
2023, pp. 6461–6470.</span>

</div>

<div id="ref-lou2022transalnet" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">J. Lou, H. Lin, D. Marshall, D.
Saupe, and H. Liu, “TranSalNet: Towards perceptually relevant visual
saliency prediction,” *Neurocomputing*, vol. 494, pp. 455–467, 2022,
doi:
[10.1016/j.neucom.2022.04.080](https://doi.org/10.1016/j.neucom.2022.04.080).</span>

</div>

<div id="ref-itti1998saliency" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">L. Itti, C. Koch, and E. Niebur,
“A model of saliency-based visual attention for rapid scene analysis,”
*IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol.
20, no. 11, pp. 1254–1259, 1998.</span>

</div>

<div id="ref-damelio2025scanddm" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">A. D’Amelio, M. Lucchi, and G.
Boccignone, “ScanDDM: Generalised zero-shot neuro-dynamical modelling of
goal-directed attention,” in *Computer vision – ECCV 2024 workshops*, in
Lecture notes in computer science. Springer Nature Switzerland, 2025,
pp. 234–244. doi:
[10.1007/978-3-031-91578-9_17](https://doi.org/10.1007/978-3-031-91578-9_17).</span>

</div>

<div id="ref-radford2021clip" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">A. Radford *et al.*, “Learning
transferable visual models from natural language supervision,” in
*Proceedings of the 38th international conference on machine learning
(ICML)*, in Proceedings of machine learning research, vol. 139. PMLR,
2021, pp. 8748–8763. Available:
<https://proceedings.mlr.press/v139/radford21a.html></span>

</div>

<div id="ref-luddecke2022clipseg" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">T. Lüddecke and A. S. Ecker,
“Image segmentation using text and image prompts,” in *Proceedings of
the IEEE/CVF conference on computer vision and pattern recognition
(CVPR)*, 2022, pp. 7076–7086. doi:
[10.1109/CVPR52688.2022.00695](https://doi.org/10.1109/CVPR52688.2022.00695).</span>

</div>

<div id="ref-chen2021cocosearch18" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">Y. Chen, Z. Yang, S. Ahn, D.
Samaras, M. Hoai, and G. J. Zelinsky, “COCO-Search18 fixation dataset
for predicting goal-directed attention control,” *Scientific Reports*,
vol. 11, no. 1, p. 8776, 2021, doi:
[10.1038/s41598-021-87715-9](https://doi.org/10.1038/s41598-021-87715-9).</span>

</div>

<div id="ref-bylinskii2019metrics" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">Z. Bylinskii, T. Judd, A. Oliva,
A. Torralba, and F. Durand, “What do different evaluation metrics tell
us about saliency models?” *IEEE Transactions on Pattern Analysis and
Machine Intelligence*, vol. 41, no. 3, pp. 740–757, 2019.</span>

</div>

<div id="ref-dewhurst2012multimatch" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">R. Dewhurst, M. Nyström, H.
Jarodzka, T. Foulsham, R. Johansson, and K. Holmqvist, “It depends on
how you look at it: Scanpath comparison in multiple dimensions with
MultiMatch, a vector-based approach,” *Behavior Research Methods*, vol.
44, no. 4, pp. 1079–1100, 2012, doi:
[10.3758/s13428-012-0212-2](https://doi.org/10.3758/s13428-012-0212-2).</span>

</div>

<div id="ref-wagner2019multimatchgaze" class="csl-entry">

<span class="csl-left-margin">

</span><span class="csl-right-inline">A. S. Wagner, Y. O. Halchenko, and
M. Hanke, “<span class="nocase">multimatch-gaze</span>: The MultiMatch
algorithm for gaze path comparison in Python,” *Journal of Open Source
Software*, vol. 4, no. 40, p. 1525, 2019, doi:
[10.21105/joss.01525](https://doi.org/10.21105/joss.01525).</span>

</div>

</div>
