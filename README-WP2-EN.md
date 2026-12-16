# WP2

## 1. Goal of the module

The goal of this module is to evaluate models that simulate the human eye during a visual object search task. We take into account the prompt (the requested object), as well as the distractors present in the image. The models are run (without retraining) on two types of images: *Ground Truth* (GT), which are real photographs, and *Renders* (R), which are 3DGS renders.
To do this, we use two image analysis approaches:

- **Bottom-up:** Implemented through UniRare, it is used to detect the salient elements of the image without taking the requested prompt into account. For example, a bright color or a large object in the image will stand out. The goal of this model is to model what naturally catches the eye (and can distract the observer) when looking at an image for the first time.

![UniRare result image (GT / R)](/Results/Unirare/00000_heatmap.png)

- **Top-down:** Implemented through ScanDDM, it is used to create a target-guided prior map and then the visual paths (*scanpaths*), which represent the trajectory of the eye toward the requested object.

![ScanDDM result image (GT / R)](/Results/ScanDDM/00000_keyboard_gt_vs_render.png)

### Research questions

Two research questions guide the rest of this chapter:

- Does the algorithm find the target in the image (on *TP views* — where the target object is in the scene, though not necessarily visible — as well as on *TA views* — where the object is not in the scene)?
- Does the algorithm behave the same way between real images (GT) and 3DGS renders (R)?

---

## 2. UniRare (*Bottom-Up*)

![UniRare diagram](/assets/unirare.png)

The diagram above shows how UniRare works. For this model, we use pre-trained models such as UNISAL, TempSal, and TranSalNet to create the saliency map as well as the *feature maps*.

### 2.1. Description

UniRare is a *bottom-up* saliency model used to highlight the elements of an image that are most likely to attract the eye. It takes as input individual real images taken with a phone, which make up the *Ground Truth* ($I_k$ in the diagram), or rasterized images from WP1 ($\hat{I}_k$ in the diagram). It outputs a saliency map $S_{BU}$, which is a 2D matrix.

***As a reminder:***

- **The model's saliency map ($S_{\text{sal}}$)** is a 2D matrix of the same size as the studied image (stored as a NumPy array in `.npy` files in our pipeline) indicating the attention values of the image regions: a low value indicates an area where the observer's eye is unlikely to land. You can think of it as a *heatmap* placed on top of our image, as shown in the section explaining [*bottom-up*](#1-goal-of-the-module) models.
- **The *feature maps*** are 2D detection maps produced by a network filter. By analogy, for a standard image, three channels overlap: red, green, and blue, where the "Red" channel only indicates elements containing red.
The *feature maps* selected for `RarityNetwork` come from intermediate layers (for example, all *feature maps* from layers 3, 4, and 5).

### 2.2. How the host model works

![Host model diagram](/assets/host-model.jpeg)

This *workflow* is applied in the exact same way to both GT and R images.

First, each image is passed through the chosen pre-trained model (UNISAL, TempSal, TranSalNetDense, or TranSalNetRes). These models work on the principle of a CNN encoder and a saliency decoder, meaning the image goes through a stack of convolutional layers (convolutions + activation functions + resolution downsampling) before the decoder builds the saliency map.

The **deeper** we go into these layers, the **lower the resolution** gets.

So, at the beginning, each cell (receptive field) only sees a few pixels (large grid and few channels): it focuses on visible edges and colors. Then, in the intermediate layers covering a larger area, it focuses on corners or parts of an object.

Finally, in the deepest layers (small grid but many channels), we cover larger areas of the image that can include an object and its surroundings. Localization is less precise, but the information is clear: we know what is in the area.

In parallel, `RarityNetwork` extracts the *feature maps* from specific intermediate layers of the encoder (layers 3, 4, and 5) and works in 5 steps, without any training:

1. For each of the $C_l$ activation maps from the tensor of shape $(C_l, H_l, W_l)$ in layer $l$, we build a histogram of the activation values split into regular bins (classes $i$, for example $[0; 0.9[$, $[0.9; 1.8[$, ...), and then normalize it to get the occurrence probability $p(i)$ of each class in the map.
2. We then compute the rarity score (self-information) of each class $i$:
   $$R(i) = -\log(p(i))$$
   An activation that appears often across a large part of the image (high $p(i)$) gets a score $R(i)$ close to $0$, while an activation limited to a small area (low $p(i)$) gets a high score $R(i)$.
3. We rebuild a 2D rarity map $M_c$ of size $H_l \times W_l$ by replacing each pixel with the score $R(i)$ of the class its activation belongs to. A threshold can optionally be applied to keep only the rarest activations.
4. To merge the $C_l$ rarity maps of the same layer without drowning out useful signals in noise, each map $M_c$ is weighted using *Laurent Itti*'s rule:
   $$w_c = \bigl(\max(M_c) - \text{mean}(M_c)\bigr)^2$$
   A uniform or noisy map gets a weight close to zero, whereas a map with a very clear localized peak has a strong weight in the sum. This produces one DLCM (*Deep Layer Conspicuity Map*) per selected layer.
5. The DLCMs from the different layers are resampled to a common resolution and merged together to form the final rarity map $S_{\text{rarity}}$.

Finally, UniRare normalizes and combines the decoder's saliency map ($S_{\text{sal}}$) with the rarity map ($S_{\text{rarity}}$) using its internal fusion (`+`, `×`, `-`, or Itti) to produce the final *bottom-up* saliency map $S_{BU}$. In our case, we generated the `+`, `×`, and Itti variants, and kept the **Itti** method (`saliency_Itti`) for our main comparisons.

Although all four pre-trained host models (**UNISAL**, **TempSal**, **TranSalNetDense**, and **TranSalNetRes**) are evaluated quantitatively in our experiments, we illustrate this section qualitatively with **TranSalNetDense** (whose **DenseNet** encoder reuses features layer after layer to provide rich multi-scale *feature maps* to `RarityNetwork`, while its **Transformer** blocks capture the global scene context), and we use **TempSal** (`saliency_Itti`) as the reference *bottom-up* map when fusing with ScanDDM (section 4).

### 2.3. UniRare pipeline implementation (Kaggle notebook)

This subsection describes the implementation used on Kaggle (dedicated notebook `unirare-final.ipynb` as well as the UniRare module of the full pipeline) to run the four host models, compare the maps between real photos and 3DGS renders, and then evaluate localization against the annotations.

#### Environment, dependencies, and configuration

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

#### Data organization, inference, and normalization

Helper functions (`images_in`, `frame_key`, `safe_key`, `image_index`, `map_path`) build a relative key per view to strictly pair each GT photo, its 3DGS render, and the generated maps.

The `inference()` function loops through the four models, the four datasets, the two conditions (GT and R), and all views. Each model is loaded once on GPU (`eval()`, `torch.no_grad()`) and then freed with a CUDA cache clear between models. For each image:

1. The host model produces the `saliency` map and the intermediate activations `layers`.
2. `RarityNetwork` computes the `rarity` map from layers 3, 4, and 5.
3. Five variants are saved as `.npy` files (along with their `*_heatmap.png` overlays): `saliency`, `rarity`, `saliency_Add`, `saliency_Prod`, and `saliency_Itti`.
4. Any errors are logged in `inference_errors.csv`.

A dedicated step (`minmax()` and `normalize_all()`) then creates a normalized copy in $[0, 1]$ of the `MAP_KIND` maps inside `NORM_ROOT` (returning an all-zero map if the input map is constant to avoid division by zero), without overwriting the raw maps.

#### GT / Render comparison and evaluation with JSON annotations

- **GT vs Render consistency (`evaluate()` / `pair_metrics()`):** on each common pair of views `(GT, R)`, the maps are brought to the same resolution (resizing the R map to GT if needed) and compared using three standard metrics: **CC** (*Correlation Coefficient*), **SIM** (*Similarity*), and **KL** (*Kullback–Leibler divergence*, directional `KL_GT_to_RENDER`). Missing pairs are logged in `missing_pairs.csv`; scores are exported per view (`metrics_per_frame.csv`) and aggregated (`summary_by_dataset_model.csv`).
- **Evaluation using annotations (`evaluate_annotations()` / `target_scores()`):** 2D annotations in **LabelMe** format (`shapes` field containing `label`, `points`, `shape_type`, as well as `imagePath`, `imageWidth`, and `imageHeight`) are matched to `LayoutA_TP` and `LayoutB_TP`. For each bounding box converted to `(x_min, y_min, x_max, y_max)`, the pipeline computes:
  - **Target mass** (denoted $\text{Mass}_{\text{box}}$ in section 5): share of total saliency contained inside the box;
  - **Peak hit** (denoted *Max-in-box* in section 5): equals $1$ if the global maximum of the map falls inside the box, $0$ otherwise;
  - **Target coverage at 0.5**: proportion of pixels inside the box whose normalized saliency is $\ge 0.5$;
  - **Box area fraction** (denoted $\text{Area}_{\text{box}}$ in section 5): fraction of the image area occupied by the box.
- **Handling views without an annotated box:** out of the **52 JSON files** inspected, **30 contain at least one rectangle** and **22 have an empty `shapes` list** (object out of frame or occluded). Files without a box are not given an artificial zero: they are separated into `annotation_no_boxes.csv` and excluded from the per-box localization averages (while `annotation_unresolved.csv` only logs actual reading or matching errors).

#### Execution order, outputs, and reproducibility notes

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

### 2.4. Results and qualitative analysis

Here are three representative examples from the test views (left: *Ground Truth* image $I_k$; right: 3DGS render $\hat{I}_k$):

![UniRare saliency map (GT on the left, 3DGS render on the right)](/Results/Unirare/00010_heatmap.png)

In this first view, we can see two main areas: the small colorful object in the foreground and the red/orange detail on the white cylindrical object, which stand out strongly due to visual contrast. We also notice that the saliency map is continuous (not binary): secondary elements like the mouse, the charger block, the cable on the left, or an area of the board in the background receive weaker activation (blue to green).

Other results from different viewpoints confirm this behavior:

![UniRare saliency map (GT on the left, 3DGS render on the right)](/Results/Unirare/00015_heatmap.png)

From this steeper top-down angle, the white cylinder and the adjacent object still hold the highest attention peak, showing the consistency of the *bottom-up* model despite the change in viewpoint. Surrounding objects (keyboard at the bottom left, mouse, and dark bag in the center) are detected with medium intensity.

![UniRare saliency map (GT on the left, 3DGS render on the right)](/Results/Unirare/00025_heatmap.png)

In this third view, saliency is clearly focused on the high-contrast object in the middle of the table, while the dark sleeve, the charger at the bottom right, and the chair legs in the background only attract marginal attention.

**GT vs 3DGS render comparison:** qualitatively, the saliency maps $S_{BU}$ generated on real photos and on 3DGS renders are very similar. The main peaks in the foreground are well preserved, which shows that 3DGS rendering keeps the dominant contrasts and visual cues intact. The few visible differences remain small and mostly appear in peripheral or background areas (for example, at the top left in these three views), where the 3DGS reconstruction has slight blur or minor artifacts.

---

## 3. ScanDDM (*Top-Down*)

![ScanDDM diagram](/assets/scanddm.png)

The diagram above shows how ScanDDM works. Unlike UniRare, this framework uses a *top-down* approach: it combines a *zero-shot* segmentation model (**CLIPSeg**) with a stochastic **Drift-Diffusion race** process to simulate the visual scanpath of an observer looking for a specific object in a scene.

### 3.1. Description

ScanDDM is a *top-down* visual search model that simulates how the human eye explores an image when it has a specific goal in mind. It takes as input a pair made of an image — either a real *Ground Truth* photograph ($I_k$) or a 3DGS render from WP1 ($\hat{I}_k$) — and a **text prompt** naming the target object (for example *"cup"* or *"keyboard"*). It produces two complementary outputs: a semantic prior map $V_{TD}$ and a set of simulated *scanpaths* $\{(x_t, y_t, d_t)\}$ for $N$ virtual observers.

***As a reminder:***

- **The *top-down* prior map ($V_{TD}$)** is a 2D matrix with the same resolution as the studied image (saved in NumPy `.npy` format). Unlike $S_{BU}$, its high values do not highlight what has high visual contrast, but rather the areas that semantically match the text prompt.
- **A *scanpath* (visual path)** is an ordered chronological sequence of fixations $\{(x_t, y_t, d_t)\}_{t=1}^{T}$, where $(x_t, y_t)$ is the position of the $t$-th fixation in the image and $d_t$ is its duration. While a saliency map summarizes *where* attention goes statically, the *scanpath* models the **temporal dynamics** of searching until the target is found.
- ***Zero-shot* segmentation** means outlining objects pixel by pixel from a simple text prompt, without retraining, even for categories that were never annotated during segmentation training.

### 3.2. CLIP & CLIPSeg

To look a bit closer at how ScanDDM works internally, here is the role of its *zero-shot* segmentation block.

**CLIP** is a pre-trained model that aligns images and text in a shared representation space, allowing text to be matched with the overall content of an image. It knows whether something is in the image, but not *where*.

**CLIPSeg** adapts *CLIP* to dense pixel-by-pixel prediction: it keeps CLIP's encoder frozen — preserving its *zero-shot* semantic understanding — and adds a *Transformer*-based decoder conditioned on the prompt, which outlines the object area and produces the prior map $V_{TD}$.

### 3.3. How ScanDDM works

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

### 3.4. ScanDDM pipeline implementation (Kaggle notebook)

Just like the UniRare pipeline (section 2.3), running ScanDDM follows the same logic of reproducible inference without retraining, strict GT/R pairing, and quantitative evaluation on the same annotations.

#### Environment, dependencies, and configuration

The Kaggle notebook clones the `scanDDM` repository and relies on **PyTorch (CUDA)**, **CLIPSeg / Transformers**, **NumPy**, **SciPy** (Wilcoxon tests and Spearman correlation), **Pandas**, **Pillow**, and **Matplotlib**. Because the simulations are heavy on CPU, execution is parallelized using isolated *workers* spread across the available GPUs (e.g., 4 *workers* on Kaggle T4 $\times 2$) to avoid CUDA conflicts.

The main simulation parameters are centralized:

| Parameter | Value / Role |
| :--- | :--- |
| `PROMPT` | *COCO-Search18* target category sent to CLIPSeg (`"keyboard"`). |
| `N_OBS` | Number of virtual observers simulated per view (`50`). |
| `SEED` / `SEED_NOISE_FLOOR` | Fixed seed shared between GT and R (`42`), and a second seed on GT (`43`) for the noise floor. |
| `SCANDDM_KWARGS` | Diffusion model parameters: `experiment_dur = 4.5` s, `fps = 50`, `threshold = 1.5`, `noise = 3.0`, `kappa = 30`, `eta = 25`. |
| `LAYOUT` / `TARGET_CONDITION` / `SPLIT` | Selection of the four sets (`LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP`, `LayoutB_TA`) on the `test` (or `training`) split. |
| `MARGIN_PX` / `MAX_K` / `ENTROPY_GRID_SHAPE` | Evaluation parameters: fixed margin `15` px (sensitivity `[5, 10, 15, 20, 30]`), budget `k = 10`, TA grid `(16, 9)`. |

#### Data organization, simulation, and normalization

As with UniRare, GT and R views are aligned by filename and checked for exact resolution ($457 \times 838$ px). For each view and each condition (`gt`, `renders`, as well as `gt_noisefloor` on GT with `SEED_NOISE_FLOOR`), the pipeline resets the random seed before running the simulation and saves:

1. The raw *top-down* prior map $V_{TD}$ in NumPy format (`*_vtd.npy`).
2. All $N = 50$ eye trajectories in JSON format (`*_scans.json`, with each fixation stored as `[x, y, duration]`).
3. Individual visual figures and side-by-side GT vs Render comparison panels (`*_gt_vs_render.png`).

A smart resume feature automatically skips views that have already been computed. Before weighted fusion (section 4), each $V_{TD}$ map is bilinearly resized to the native image resolution and min-max normalized to $[0, 1]$, just like $S_{BU}$.

#### GT / Render comparison and evaluation with JSON annotations

The evaluation follows the exact same two-part structure as UniRare:

- **GT vs Render consistency:** the $V_{TD}$ maps ($\alpha = 0$ case) and the fused maps $S_\alpha$ are compared view by view between GT and R using the same **CC**, **SIM**, and **KL** metrics (median and 95% *bootstrap* CI), complemented by paired **Wilcoxon** tests on search performance and a comparison against the ***Noise Floor***.
- **Evaluation using LabelMe annotations:** the pipeline uses the same LabelMe JSON files as UniRare. On `TP` scenes, each view containing a box matching the layout's prompt (`keyboard` for A, `mouse` for B) is evaluated as **TP** (*scanpath* metrics $TFP(k)$, $TFP\text{-}AUC$, fixations/time on successful trials, and map metrics $\text{Mass}_{\text{box}}$, enrichment, *Max-in-box*), while views with an empty `shapes` list are automatically routed to the **TA** analysis (spatial entropy on a $16 \times 9$ grid, central bias, and attractor *hotspots*). On dedicated `TA` scenes, loading `TP` boxes is disabled so that 100% of views are evaluated as TA.

#### Execution order, outputs, and reproducibility notes

The pipeline runs in order: view pairing $\rightarrow$ ScanDDM simulation (`gt`, `renders`, `gt_noisefloor`) $\rightarrow$ comparison panel export $\rightarrow$ fusion with UniRare $\rightarrow$ `CC`/`SIM`/`KL` metrics $\rightarrow$ TP & TA evaluation $\rightarrow$ ZIP report pack export.

| Output (WP2 report pack) | Content |
| :--- | :--- |
| `03_scanddm_gt_vs_renders/` & `07_scanpaths_json/` | 4-panel comparison boards (GT vs R) and raw trajectories `*_scans.json` (`gt`, `renders`, `gt_noisefloor`). |
| `01_metriques_csv/map_similarity_*.csv` | `CC`, `SIM`, `KL` metrics per view and summaries by $\alpha$ (including $\alpha = 0$ for $V_{TD}$). |
| `01_metriques_csv/tp_*.csv` & `ta_*.csv` | TP details and summaries (*scanpaths*, margin sensitivity, Wilcoxon, maps) and TA (entropy, *hotspots*). |
| `02_figures_metriques/` | $TFP(k)$ curves, `CC`/`SIM`/`KL` vs $\alpha$, TP *sanity checks* (boxes + *scanpaths*), and TA *hotspots*. |

**Reproducibility notes & ScanDDM summary:** reproducibility relies on using the same seed (`SEED = 42`) for GT and R, checking against the noise floor (`SEED_NOISE_FLOOR = 43`), and visually verifying the alignment between 2D boxes and $V_{TD}$ maps (*sanity checks*). Two main findings stand out specifically for ScanDDM:

1. **High GT / Render consistency, but dependent on target presence:** $V_{TD}$ maps stay almost identical between GT and R when the target is visible, but are more sensitive to small visual differences in the 3DGS render on views without a target.
2. **Localization strongly driven by target visibility:** semantic guidance allows fast detection on most TP views, while failures mainly come from very small or steep-angle targets (an intrinsic limitation of CLIPSeg) as well as focused false positives on TA views.

### 3.5. Results and qualitative analysis

The figures below show four representative test views for the prompt *"keyboard"* (`seed = 42`, $N = 50$ observers). From left to right, each board displays: the prior map $V_{TD}$ on the GT photo, $V_{TD}$ on the 3DGS render, and then the simulated fixations (cloud of the 50 observers in yellow and trajectory #1 in red) on GT and on the render.

![ScanDDM result – view 00015, target keyboard](/Results/ScanDDM/00015_keyboard_gt_vs_render.png)

**3.5.1. Successful localization on a cropped peripheral target:** the keyboard is only partially visible in the bottom-left corner, while a bulky black bag sits in the middle of the desk. Despite this central distractor, CLIPSeg produces a very sharp $V_{TD}$ activation well centered on the keyboard, both on the GT photo and on the 3DGS render. In both conditions, the *scanpaths* start near the center (fixation `1` on the bottom of the bag, reflecting the initial central bias) and then make a direct saccade to the keyboard as early as fixation `2`, where almost all following fixations stay concentrated.

![ScanDDM result, target keyboard](/Results/ScanDDM/00000_keyboard_gt_vs_render.png)

**3.5.2. Semantic distractor at a grazing angle:** from this very low angle, the keyboard in the background on the left becomes hard to read, while a rectangular black bag appears in the center-right behind the white bottle. CLIPSeg mistakes this dark object for the target and places a single strong $V_{TD}$ peak on it. As a result, after a first fixation on the foreground sleeve (`1`), all 50 observers heavily converge on the bag (`2` to `5+`). Since the error is strictly identical on GT and on the render, it comes from a semantic limitation of CLIPSeg under this viewpoint, and not from a 3DGS artifact.

![ScanDDM result, target keyboard](/Results/ScanDDM/00025_keyboard_gt_vs_render.png)

![ScanDDM result, target keyboard](/Results/ScanDDM/00010_keyboard_gt_vs_render.png)

**3.5.3. False positives when no target is visible:** when the keyboard is not in the field of view, ScanDDM does not spread its fixations evenly, but instead locks onto dark distractors on the desk. On the first view, the rectangular black sleeve triggers a strong CLIPSeg false positive and attracts almost all fixations from the second saccade onward, showing the model's *context and shape bias*. On the second view, the main activation focuses on the small dark object next to the white mug; we can see a slight qualitative difference between conditions here, as a faint green secondary activation visible on the left edge of the GT photo fades on the 3DGS render, though without changing the main fixation focus.

**GT vs 3DGS render comparison:** across all these views, the $V_{TD}$ maps and the spatial distribution of the 50 simulated observers stay remarkably consistent between real photos and 3DGS renders. The few visible differences on individual trajectory #1 (exact order or slight shift around the same focus area) remain consistent with the intrinsic stochastic variability of the Drift-Diffusion model. Most importantly, the failure cases happen identically on GT and on the render: 3DGS reconstruction therefore preserves ScanDDM's *top-down* semantic guidance faithfully, with the main limitations coming from CLIPSeg itself (confusion with dark rectangular objects on the desk).

---

## 4. UniRare + ScanDDM Fusion

To combine *top-down* attention (target-guided) and *bottom-up* attention (visual saliency-guided), we resize to the native resolution and then min-max normalize to $[0, 1]$ both ScanDDM's prior map ($\tilde{V}_{\text{TD}}$) and UniRare's saliency map ($\tilde{S}_{\text{BU}}$, from `TempSal/saliency_Itti`), before fusing them for five weight values using the formula:

$$
S_\alpha = (1 - \alpha)\,\tilde{V}_{\text{TD}} + \alpha\,\tilde{S}_{\text{BU}}, \qquad \alpha \in \{0,\ 0.25,\ 0.5,\ 0.75,\ 1\}
$$

The fused map $S_\alpha$ thus evolves progressively depending on the parameter $\alpha$:

- **$\alpha = 0$ (purely *top-down*):** the map corresponds entirely to ScanDDM's prior map $\tilde{V}_{\text{TD}}$. The *heatmap* focuses only on the target object (when it is properly located), ignoring visual distractors.
- **$0 < \alpha < 1$ (intermediate combination):** the higher $\alpha$ gets, the more UniRare's contribution ($\tilde{S}_{\text{BU}}$) weighs in on the *heatmap*, gradually bringing out the visually salient elements of the scene.
- **$\alpha = 1$ (purely *bottom-up*):** the target prompt is no longer taken into account and the result corresponds solely to UniRare's output $\tilde{S}_{\text{BU}}$.

---

## 5. Analysis questions

To wrap up this part of the project, we answer the two research questions asked at the start of this chapter by comparing how the models behave on real photographs (*Ground Truth*, GT) and on 3D Gaussian Splatting renders (3DGS, R) across all **103 test views** split across the four dataset configurations (**Layout A** and **Layout B**, each in **TP** and **TA** conditions).

---

### 5.1. Does the algorithm find the target?

To answer this first question, we evaluate how well the requested targets (**keyboard** in Layout A, **mouse** in Layout B) are localized using three complementary approaches: *top-down* guided search via simulated trajectories (**ScanDDM**), purely visual *bottom-up* saliency (**UniRare**), and the **weighted fusion** $S_\alpha$ combining both sources of information.

#### Experimental protocol and metric definitions

##### 1. Shared experimental setup

The evaluation covers **four configurations** coming from two distinct scene arrangements (*layouts*):

| Configuration | Scene layout | Target object | Resolution | Total views | TP views (target visible) | TA views (no target) | Mean / median target area (min – max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Clean scene (~6 objects) | Keyboard (`keyboard`) | $457 \times 838$ | 26 | **16** | **10** | 10.02% / 6.77% (0.71% – 30.19%) |
| **Layout A — TA** | Clean scene (no target) | Keyboard (`keyboard`) | $456 \times 834$ | 25 | **0** | **25** | — |
| **Layout B — TP** | Cluttered scene (~20 objects) | Mouse (`mouse`) | $456 \times 837$ | 26 | **14** | **12** | 0.93% / 0.82% (0.32% – 2.89%) |
| **Layout B — TA** | Cluttered scene (no target) | Mouse (`mouse`) | $456 \times 837$ | 26 | **0** | **26** | — |

The second layout combines **two major difficulties** compared to the first: much heavier visual clutter (around twenty distractors) and a target that is **almost 11 times smaller in average apparent area** (**0.93%** vs. **10.02%** of the image). In total, the evaluation covers **30 TP views** (1,500 simulated trajectories per condition) and **73 TA views** (22 out-of-frame views inside the TP scenes and 51 views from the two dedicated TA sequences).

Original photos (GT) and 3DGS renders (R) go through a strictly symmetrical protocol: for each view, ScanDDM simulates **$N = 50$ virtual observers** with the exact same fixed random seed in both conditions (`seed = 42`). A second independent run on the original photos (*Noise Floor*, `seed = 43`) estimates the intrinsic stochastic variability of the model — that is, the randomness inherent to the diffusion process, as opposed to deterministic behavior.

##### 2. Views with target present (*Target Present*, TP)

- **Definition of *Target Hit*:** each visible target is bounded by a 2D bounding box $B = [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$ from WP1's LabelMe annotations. A simulated fixation at coordinates $(x, y)$ counts as a ***Target Hit*** when it falls inside this box expanded by a **uniform fixed margin $m = 15$ pixels** on each side:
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

##### 3. Views without visible target (*Target Absent*, TA)

When the target is absent, *Target Hit* no longer applies: instead, we evaluate how the algorithm explores the scene and which regions draw its attention.

- **Spatial entropy of fixations:** all simulated fixations (within the limit of the first $K_{\max} = 10$ fixations) are projected onto a fixed spatial grid of **$16 \times 9$ cells** ($M = 144$ cells, matched to the portrait aspect ratio of the images so that cells are roughly square). Writing $p_c$ for the proportion of fixations falling into cell $c$, the Shannon entropy (in bits) and its normalized version in $[0, 1]$ are given by:
  $$H = -\sum_{c=1}^{M} p_c \log_2(p_c), \qquad H_{\text{norm}} = \frac{H}{\log_2(M)} \quad (\text{with } \log_2(144) \approx 7.17\text{ bits})$$
  A **low** entropy means the model locks onto a few false positives, while a **high** entropy indicates broad, spread-out exploration of the scene.
- **Central bias and attractor zones (distractors):** entropy is paired with the average distance to the center (normalized by the half-diagonal), radial dispersion (in pixels), and the share of fixations concentrated on the dominant cell (**main hotspot**).

---

#### TP Results — Simulated trajectories (ScanDDM: Layout A vs Layout B)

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

##### 1. Layout A (clean scene, "keyboard" target): fast and very reliable localization as soon as the target is readable

- **Fast dynamics:** a bit over a quarter of trajectories already hit the keyboard on the 1st fixation (on close-up views where the object is centered), then detection jumps by the 2nd fixation (**75.5%** on GT, **74.1%** on renders) and peaks at **76.8%** (GT) and **75.2%** (renders) within 10 fixations. On successful trials, the target is found in **1.67 fixations** on average (median of 2 fixations, or **~0.26 s**).
- **Clear apparent size threshold:** on photos, **12 out of 16 views** (all those where the keyboard covers at least **2.9%** of the image) reach **100%** success, **1 intermediate view** (target at **1.9%**) stays partial (**28%** on GT, **26%** on renders), and **3 views** completely fail (**0%**). Those three failures systematically correspond to the smallest boxes (between **0.71%** and **1.28%** of the image, at a grazing angle), reflecting an intrinsic limitation of CLIPSeg.
- **GT vs render equivalence and margin robustness:** paired Wilcoxon tests show no significant drop caused by 3DGS ($p = 0.496$ on AUC, $p = 0.180$ on `TFP@10`). The average gap (−1.5 points) comes almost entirely from a single view (target at 4.6%) dropping from **100% to 78%**. When varying the margin from **5 to 30 pixels**, `TFP-AUC` moves very smoothly from **0.725 to 0.764** (GT) and from **0.711 to 0.752** (renders).

##### 2. Layout B (cluttered scene, "mouse" target): sharp drop due to small size and clutter, with an unexpected 3DGS render effect

- **Sharp drop in absolute performance:** in the cluttered scene, the mouse only covers **0.93%** of the image on average (every box except one is under 1.3%, which is the exact size range that already caused Layout A to fail). The final rate `TFP@10` drops to **25.3%** on original photos (**51.5 points** lower than on Layout A, `AUC = 0.240`) and **41.0%** on 3DGS renders (`AUC = 0.379`). First-fixation detection becomes rare (**6.3%** on GT, **5.7%** on renders), and even when the mouse is found, it requires slightly more exploration (**1.84** to **2.10** fixations; **0.361 s** to **0.512 s**).
- **A fragmented profile:** unlike the very binary Layout A, performance on Layout B is much more spread out: on GT, only **1 out of 14 views** reaches 100%, **6 views** get partial detection, and **7 views** completely fail (0%). On 3DGS renders, **3 out of 14 views** reach 100%, **6 views** are partial, and **5 views** remain at 0%.
- **Statistically significant increase on 3DGS renders:** unlike Layout A, 3DGS renders score significantly higher than real photos here (`+15.7` points on `TFP@10`, Wilcoxon $p = 0.025$; `+0.139` on AUC, $p = 0.028$, with up to `+80` points on the best view for a target at 0.96% of the image). This does not mean the mouse is physically better reconstructed in 3DGS; instead, it illustrates **CLIPSeg's non-linear sensitivity at its detection limit**: in a heavily cluttered scene, the slight smoothing of high-frequency background textures by 3DGS occasionally lowers the response on nearby distractors, which boosts the relative mass on the mouse (**11.2% $\rightarrow$ 16.0%**) and is enough to cross the Drift-Diffusion decision threshold on several views. Again, margin sensitivity (`5 → 30 px`) confirms the stability of this result (`TFP-AUC`: **0.217 $\rightarrow$ 0.278** on GT vs. **0.350 $\rightarrow$ 0.419** on renders).

---

#### TP Results — Saliency maps (UniRare, *top-down* prior, and fusion $S_\alpha$)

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

#### TA Results — Behavior without a target (out-of-frame views and dedicated TA scenes)

The evaluation covers both the **views without a visible target** from the TP sequences and the **two dedicated TA sequences** (73 TA views in total):

| Scene | TA Type | Condition | TA views | Med. entropy $H$ (bits) | Med. $H_{\text{norm}}$ | Dist. to center | Radial disp. (px) | Hotspot `#1` | Wilcoxon $\Delta H_{\text{norm}}$ (R − GT) | $|\Delta H_{\text{norm}}|$ R vs Noise Floor (*p*) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Out-of-frame views | `gt` / `renders` (`NF`) | 10 | 2.25 / 2.21 (2.22) | **0.313** / **0.309** (0.309) | 0.331 / 0.259 | 65.1 / 55.6 | **49.5%** / **51.0%** | $+0.0072$ ($p = 0.922$) | 0.0242 vs 0.0145 ($p = 0.106$) |
| **Layout A — TA** | Dedicated TA scene | `gt` / `renders` (`NF`) | 25 | 2.20 / 2.15 (2.23) | **0.307** / **0.299** (0.311) | 0.358 / 0.349 | 74.1 / 76.7 | **49.5%** / **48.9%** | $-0.0054$ ($p = 0.771$) | 0.0296 vs 0.0116 (**$p = 0.0003$**) |
| **Layout B — TP** | Out-of-frame views | `gt` / `renders` (`NF`) | 12 | 2.32 / 2.35 (2.32) | **0.323** / **0.328** (0.324) | 0.400 / 0.387 | 84.6 / 82.1 | **46.9%** / **46.4%** | $+0.0039$ ($p = 0.470$) | 0.0122 vs 0.0089 ($p = 0.129$) |
| **Layout B — TA** | Dedicated TA scene | `gt` / `renders` (`NF`) | 26 | 2.33 / 2.61 (2.35) | **0.324** / **0.364** (0.328) | 0.304 / 0.319 | 67.4 / 75.2 | **48.7%** / **42.9%** | $+0.0109$ ($p = 0.075$) | 0.0189 vs 0.0085 (**$p = 0.0007$**) |

- **Persistent lock-on to false positives:** across all TA conditions — including the two dedicated target-free sequences — ScanDDM never switches to uniform exploration. Entropy stays low ($H_{\text{norm}} \in [0.30;\ 0.36]$, meaning less than 37% of the theoretical maximum) and **43% to 51% of fixations** concentrate on a single grid cell.
- **Consistency between out-of-frame views and dedicated TA scenes:** the metrics measured on target-free views of TP scenes closely match those of the corresponding dedicated TA scenes. The cluttered Layout B shows slightly higher entropy ($H_{\text{norm}} \approx 0.32\text{--}0.36$ vs. $\approx 0.30\text{--}0.31$ on Layout A) and a slightly less dominant main hotspot, because the many objects on the desk create several competing false positives.
- **No directional bias, but real dispersion linked to $V_{TD}$ maps:** no TA scene shows a systematic shift in entropy between photos and renders ($p \ge 0.075$). However, on the two larger dedicated TA scenes ($n = 25$ and $n = 26$), the absolute amplitude $|\Delta H_{\text{norm}}|$ between renders and photos significantly exceeds the internal variability of the *Noise Floor* ($p = 0.0003$ on Layout A; $p = 0.0007$ on Layout B), and is directly explained by occasional drops in $V_{TD}$ map consistency (significant negative Spearman correlation between `CC(V_TD)` and $|\Delta H_{\text{norm}}|$: $\rho = -0.485$, $p = 0.014$ on Layout A TA; $\rho = -0.508$, $p = 0.008$ on Layout B TA).

#### Summary for Question 1

Across all 30 TP views from both layouts, ScanDDM reaches **`TFP@10` = 52.7%** (`AUC = 0.505`) on photos and **59.3%** (`AUC = 0.563`) on 3DGS renders, but this average hides a **major contrast driven by target apparent size and scene clutter**. When the target is visually clear (**Layout A**, keyboard covering 10.0% of the image on average), **ScanDDM locates it accurately and quickly** (**76.8%** on GT, **75.2%** on renders, 100% on every view where the target exceeds 2.9%). On the other hand, with a **small target in a cluttered scene** (**Layout B**, mouse covering 0.93% among around twenty objects), the success rate drops to **25.3%** on photos (**41.0%** on renders). In both layouts, **UniRare alone cannot locate the target** (`Max-in-box` $\le 14.3\%$), confirming the essential role of *top-down* guidance, while moderate fusion ($\alpha \in [0.25;\ 0.50]$) keeps target localization while stabilizing the maps. When the target is absent (73 TA views), ScanDDM stays locked onto a few distractors (~43% to 51% of fixations on a single hotspot). The core localization limits therefore come mostly from the **CLIPSeg** module (targets too small, semantic distractors, and false positives in TA).

---

### 5.2. Does the algorithm behave the same way between images (GT) and renders (R)?

To answer this second question symmetrically for **UniRare** and **ScanDDM** across all **103 `(GT, Render)` view pairs**, we combine four levels of analysis: (1) physical quality of the 3DGS renders (`PSNR`, `SSIM`), (2) attention map fidelity (`CC`, `SIM`, `KL`) for the four UniRare architectures, ScanDDM, and fusion $S_\alpha$, (3) direct behavioral similarity of ScanDDM trajectories compared to the ***Noise Floor***, and (4) correlations between reconstruction quality and algorithmic differences.

#### 1. Physical quality of 3DGS renders and attention map consistency

All four scenes have a high-quality 3DGS reconstruction overall, with a median PSNR between **30.80 dB** and **32.42 dB** and a median SSIM between **0.947** and **0.954** (slightly lower on Layout B TP due to its object density):

| Scene (views) | 3DGS quality: med. `PSNR` / med. `SSIM` | ScanDDM $V_{TD}$ ($\alpha = 0$): med. `CC` (`min`, `< 0.75`) | med. `KL` (`max`) | Fusion ($\alpha = 0.50$): med. `CC` (`min`) | UniRare `TempSal` ($\alpha = 1$): med. `CC` (`min`) | med. `SIM` ($\alpha = 1$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** (26) | **32.42 dB** / **0.953** | 0.969 (0.171; 5 views) | 0.076 (2.75) | **0.986** (0.869) | **0.995** (0.987) | 0.963 |
| **Layout A — TA** (25) | **32.07 dB** / **0.953** | 0.870 (−0.028; 5 views) | 0.241 (17.96) | **0.971** (0.799) | **0.994** (0.972) | 0.961 |
| **Layout B — TP** (26) | **30.80 dB** / **0.947** | 0.964 (0.106; 6 views) | 0.111 (10.61) | **0.985** (0.830) | **0.996** (0.961) | 0.967 |
| **Layout B — TA** (26) | **32.28 dB** / **0.954** | 0.959 (−0.032; 3 views) | 0.098 (5.95) | **0.985** (0.825) | **0.994** (0.944) | 0.967 |

##### Comparison of the four UniRare architectures (*bottom-up*)

Across all four scenes (103 GT/Render pairs), the four UniRare host models (`saliency_Itti`) show remarkable stability on 3DGS renders, with a completely consistent ranking from one scene to another:

| UniRare model (`saliency_Itti`) | Median `CC` (range over 4 scenes) | Global mean `CC` | Min observed `CC` | Median `SIM` (range) | Median `KL` (range) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TempSal** *(fusion reference)* | **0.994 – 0.995** | **0.992** | 0.944 | **0.961 – 0.967** | **0.006 – 0.010** |
| **TranSalNetRes** | **0.993 – 0.994** | **0.991** | 0.926 | **0.960 – 0.966** | **0.006 – 0.009** |
| **TranSalNetDense** | **0.991 – 0.992** | **0.988** | 0.870 | **0.959 – 0.961** | **0.006 – 0.008** |
| **UNISAL** | 0.987 – 0.989 | 0.984 | 0.818 | 0.946 – 0.955 | 0.011 – 0.014 |

These results confirm quantitatively across both layouts what we noted in section 2.3: **TempSal**, **TranSalNetRes**, and **TranSalNetDense** are almost unaffected by switching from photos to 3DGS renders, while **UNISAL** remains solid but consistently slightly behind (lower correlation, higher spread, and roughly twice the `KL` divergence).

##### Conditional sensitivity of ScanDDM ($V_{TD}$) and stabilizing effect of fusion

- **Contrast depending on target readability:** on Layout A, `CC(V_TD)` drops from **0.997** on the 16 views where the keyboard is visible to **0.916** on the 10 out-of-frame views and **0.870** on the dedicated TA scene. On Layout B (where the mouse is tiny and hard to tell apart from distractors), the pattern flips: the **14 TP views** show the highest instability (median `CC(V_TD)` = **0.943**, including 5 views below 0.75 and a minimum of 0.106), while TA views stay around **0.959–0.976**. In other words, CLIPSeg becomes sensitive to subtle differences in 3DGS renders **whenever its semantic signal is ambiguous** — either because the target is missing, or because it is too small in a cluttered scene.
- **Stabilization through fusion $S_\alpha$:** while $V_{TD}$ alone has 19 views out of 103 below the `CC < 0.75` threshold (with negative values down to $-0.032$ and `KL` up to 17.96), **balanced fusion ($\alpha = 0.50$) completely removes severe drops**: **0 out of 103 views** fall below `0.75` (minimum `CC` between **0.799** and **0.869**, median `KL` $\le 0.020$).

#### 2. Direct behavioral similarity of ScanDDM trajectories vs. *Noise Floor*

To check whether differences in $V_{TD}$ actually change the eye trajectories beyond ScanDDM's own random variability, we compare for each view the spatial fixation density between **`GT vs Renders`** and between two runs on the exact same photos (**`GT vs Noise Floor`**):

| Scene | Subset (views) | Density correlation `FixGrid CC` (`Render` / `NF`, *p*) | Overlap `FixGrid SIM` (`Render` / `NF`, *p*) | `Hotspot #1` agreement (`Render` / `NF`) | Med. centroid shift (`Render` / `NF`, *p*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | **TP views** (16) | **0.995** / 0.997 ($p = 0.051$) | **0.949** / 0.961 ($p = 0.034$) | 62.5% / 81.2% | **4.8 px** / 3.0 px ($p = 0.051$) |
| **Layout A — TP** | **TA views** (10) | 0.966 / 0.998 ($p = 0.010$) | 0.860 / 0.962 ($p = 0.010$) | 50.0% / 100.0% | 17.1 px / 1.8 px ($p = 0.020$) |
| **Layout A — TA** | **TA scene** (25) | 0.917 / 0.999 ($p < 0.001$) | 0.788 / 0.976 ($p < 0.001$) | 36.0% / 92.0% | **25.8 px** / 1.9 px ($p < 0.001$) |
| **Layout B — TP** | **TP views** (14) | 0.925 / 0.998 ($p = 0.001$) | 0.793 / 0.960 ($p < 0.001$) | 50.0% / 85.7% | **36.5 px** / 2.1 px ($p = 0.001$) |
| **Layout B — TP** | **TA views** (12) | 0.993 / 0.998 ($p = 0.002$) | 0.934 / 0.966 ($p = 0.001$) | 66.7% / 91.7% | 6.1 px / 2.0 px ($p < 0.001$) |
| **Layout B — TA** | **TA scene** (26) | 0.978 / 0.999 ($p < 0.001$) | 0.884 / 0.974 ($p < 0.001$) | 61.5% / 88.5% | 10.8 px / 2.4 px ($p < 0.001$) |

This *Noise Floor* control adds an important nuance:

- **Strong overall similarity, but a real gap above stochastic noise:** in absolute terms, fixation density maps stay highly correlated between photos and renders (median `FixGrid CC` from **0.917 to 0.995**). However, because the internal noise floor is extremely reproducible (`FixGrid CC` from **0.997 to 0.999**, centroid shift of only **1.8 to 3.0 px**, and main hotspot agreement of **81% to 100%**), 3DGS rendering introduces a **statistically detectable** difference in almost every subset ($p \le 0.010$).
- **The two extreme regimes:** on **clear TP views of Layout A** (clearly visible keyboard), the 3DGS effect becomes marginal and nearly non-significant compared to internal noise (`FixGrid CC = 0.995` vs. `0.997`, median shift of **4.8 px** vs. **3.0 px**, $p = 0.051$). Conversely, the behavioral gap becomes large whenever CLIPSeg is uncertain: **25.8 px** median shift and **36%** hotspot agreement on `Layout A — TA`, and **36.5 px** median shift on **Layout B TP views** (where the tiny mouse flips between detection and distraction depending on the render, explaining the jump in `TFP@10` from 25.3% to 41.0%).

#### 3. Link between 3DGS reconstruction quality (`PSNR` / `SSIM`) and algorithmic differences

The view-by-view Spearman correlation analysis shows a **very clear split between the two paradigms**:

| Scene | `PSNR` vs `CC(UniRare)` | `SSIM` vs `CC(UniRare)` | `PSNR` vs `CC(V_TD)` | `PSNR` vs `FixGrid CC` | `PSNR` vs $|\Delta \text{AUC}|$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | **$\rho = +0.528$** ($p = 0.006$) | **$\rho = +0.427$** ($p = 0.030$) | $+0.142$ ($p = 0.489$) | $+0.220$ ($p = 0.281$) | $-0.159$ ($p = 0.556$) |
| **Layout A — TA** | **$\rho = +0.670$** ($p = 0.0002$) | **$\rho = +0.602$** ($p = 0.001$) | $+0.135$ ($p = 0.521$) | $+0.324$ ($p = 0.114$) | — |
| **Layout B — TP** | **$\rho = +0.688$** ($p = 0.0001$) | **$\rho = +0.795$** ($p < 10^{-5}$) | $-0.358$ ($p = 0.073$) | $-0.121$ ($p = 0.555$) | $-0.263$ ($p = 0.364$) |
| **Layout B — TA** | **$\rho = +0.566$** ($p = 0.003$) | $+0.351$ ($p = 0.079$) | $-0.168$ ($p = 0.412$) | $-0.032$ ($p = 0.878$) | — |

- **UniRare (*bottom-up*) directly follows global photometric fidelity:** on **all four scenes without exception**, the higher the `PSNR` (and in three out of four scenes, the `SSIM`) of the 3DGS render, the closer the UniRare map is to the original photo ($\rho \in [+0.528;\ +0.688]$, $p \le 0.006$ for PSNR; up to $\rho = +0.795$ for SSIM on Layout B TP). The small remaining differences in UniRare are therefore directly explained by the overall blur or visual artifacts in each view.
- **ScanDDM (*top-down*) is uncorrelated with global PSNR/SSIM:** no significant monotonic correlation shows up between `PSNR`/`SSIM` and `CC(V_TD)`, `FixGrid CC`, or $|\Delta \text{AUC}|$ ($p > 0.07$ everywhere). A view that is very well reconstructed on average (PSNR > 32 dB) can still cause a local semantic flip in CLIPSeg if a small critical area (the mouse or an ambiguous distractor) undergoes slight texture smoothing.

#### Summary for Question 2

Overall, **the models behave very consistently between original photos and 3DGS renders, but with clearly different sensitivities depending on the approach**:

1. **UniRare (*bottom-up*)** is almost invariant to switching to 3DGS on both layouts (median `CC` of **0.991 to 0.995** for TempSal and TranSalNet, slightly lower for UNISAL at **0.987–0.989**), and its tiny remaining differences directly track the global `PSNR`/`SSIM` reconstruction quality.
2. **ScanDDM (*top-down*)** remains very faithful when the target is clearly visible (**Layout A TP**: no significant drop in `TFP@10` or `AUC`, median shift of 4.8 px close to the noise floor at 3.0 px), but comparing against the *Noise Floor* shows that 3DGS rendering causes real shifts as soon as CLIPSeg's semantic signal becomes ambiguous — when the target is absent (**Layout A TA**, 25.8 px shift) or with a tiny target in a cluttered scene (**Layout B TP**, 36.5 px shift and paradoxical jump in `TFP@10` from 25.3% to 41.0% due to distractor smoothing). Because these flips are local and semantic, they are not predicted by the image's global `PSNR`/`SSIM`.
3. **Weighted fusion ($S_\alpha$, $\alpha \in [0.25;\ 0.50]$)** effectively combines both behaviors: it eliminates severe $V_{TD}$ drops (`0/103` views below `CC = 0.75` at $\alpha = 0.50$) while preserving guidance toward the target.