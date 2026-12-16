# WP2

## 1. But du module

Le but de ce module est d'évaluer des modèles simulant l'œil humain lors d'une tâche de recherche visuelle d'objet. On prend en compte le prompt (objet demandé), ainsi que les distracteurs présents sur l'image. Les modèles sont exécutés (sans réentraînement) sur deux types d'images : les *Ground Truth* (GT), qui sont les images réelles photographiées, et les *Renders* (R), qui sont les rendus 3DGS.
Pour cela, on va utiliser deux approches d'analyse d'image :

- **Bottom-up :** Implémentée au travers d'UniRare, elle est utilisée pour détecter les éléments saillants de l'image sans prendre en compte le prompt demandé. Par exemple, une couleur vive ou un objet imposant dans l'image sera mis en avant. Le but de ce modèle est de modéliser ce qui attire naturellement le regard (et peut distraire l'observateur) lorsqu'on découvre une image pour la première fois.

![Image de résultat d'UniRare (GT / R)](/Results/Unirare/00000_heatmap.png)

- **Top-down :** Implémentée au travers de ScanDDM, elle est utilisée pour créer une carte a priori guidée par la cible puis les parcours visuels (*scanpaths*), qui représentent la trajectoire de l'œil jusqu'à l'objet demandé.

![Image de résultat de ScanDDM (GT / R)](/Results/ScanDDM/00000_keyboard_gt_vs_render.png)

### Questions de recherche

Deux questions de recherche guident la suite de ce chapitre :

- Est-ce que l'algorithme trouve la cible sur l'image (sur les *vues TP* — où l'objet recherché est dans la scène mais pas forcément visible — ainsi que sur les *vues TA* — où l'objet ne se trouve pas) ?
- Est-ce que l'algorithme agit de la même manière entre les images réelles (GT) et les rendus 3DGS (R) ?

---

## 2. UniRare (*Bottom-Up*)

![Schéma d'UniRare](/assets/unirare.png)

Le schéma ci-dessus représente comment UniRare fonctionne. Pour ce dernier, on va utiliser des modèles pré-entraînés tels qu'UNISAL, TempSal et TranSalNet pour créer la carte de saillance ainsi que les *feature maps*.

### 2.1. Description

UniRare est un modèle de saillance *bottom-up* qui sert donc à mettre en évidence les éléments d'une image qui ont le plus de chances d'attirer l'œil. Il prend en entrée individuellement des images réelles prises par un téléphone qui constituent le *Ground Truth* ($I_k$ dans le schéma) ou des images rastérisées issues du WP1 ($\hat{I}_k$ dans le schéma). Il renvoie une carte de saillance $S_{BU}$, qui correspond donc à une matrice 2D.

***Pour rappel :***

- **La carte de saillance du modèle ($S_{\text{sal}}$)** est une matrice 2D de la taille de l'image étudiée (stockée sous forme de tableau NumPy dans des fichiers `.npy` au sein de notre pipeline) indiquant les valeurs d'attention des zones de l'image : une valeur basse indique une zone où l'œil de l'observateur a peu de chances de se poser. On peut la voir comme une *heatmap* que l'on vient poser au-dessus de notre image, comme on peut le voir dans la partie d'explication des modèles [*bottom-up*](#1-but-du-module).
- **Les *feature maps*** sont des cartes de détection 2D produites par un filtre du réseau. Par analogie, pour une image classique, trois canaux se superposent : rouge, vert et bleu, où le canal « Rouge » n'indique que les éléments comprenant du rouge.
Les *feature maps* choisies pour `RarityNetwork` proviennent des couches intermédiaires (par exemple toutes les *feature maps* des couches 3, 4 et 5).

### 2.2. Fonctionnement du modèle hôte

![Schéma d'un modèle hôte](/assets/host-model.jpeg)

Ce *workflow* est appliqué de manière identique sur les GT ainsi que sur les R.

Premièrement, pour chaque image, on la fait passer dans le modèle pré-entraîné choisi (UNISAL, TempSal, TranSalNetDense ou TranSalNetRes). Ces modèles fonctionnent sur le principe d'encodeur CNN et de décodeur de saillance, c'est-à-dire que l'image traverse un empilement de couches convolutionnelles (convolutions + fonctions d'activation + réduction de résolution) avant que le décodeur ne construise la carte de saillance.

Plus on **avance** dans ces couches, plus la **résolution baisse**.

Ainsi, initialement, chaque case (champ récepteur) ne voit que peu de pixels (grande grille et peu de canaux) : on y regarde alors les contours et les couleurs visibles. Ensuite, dans les couches intermédiaires comprenant une zone plus importante, on s'intéressera aux coins ou à des parties d'un objet.

Enfin, dans les couches les plus profondes (petite grille mais nombreux canaux), on a des zones plus grandes de l'image qui peuvent comprendre un objet et son environnement. La localisation est moins précise, mais l'information y est claire : on sait ce qui se trouve dans la zone.

En parallèle, `RarityNetwork` extrait les *feature maps* de certaines couches intermédiaires de l'encodeur (les couches 3, 4 et 5) et fonctionne en 5 étapes, sans aucun entraînement :

1. Pour chacune des $C_l$ cartes d'activation issues du tenseur de forme $(C_l, H_l, W_l)$ de la couche $l$, on construit un histogramme des valeurs d'activation découpé en intervalles réguliers (classes $i$, par exemple $[0; 0.9[$, $[0.9; 1.8[$, ...), puis on le normalise pour obtenir la probabilité d'apparition $p(i)$ de chaque classe dans la carte.
2. On calcule ensuite le score de rareté (auto-information) de chaque classe $i$ :
   $$R(i) = -\log(p(i))$$
   Une activation fréquente sur une grande partie de l'image ($p(i)$ élevé) obtient un score $R(i)$ proche de $0$, tandis qu'une activation limitée à une petite zone ($p(i)$ faible) obtient un score $R(i)$ élevé.
3. On reconstruit une carte de rareté 2D $M_c$ de taille $H_l \times W_l$ en remplaçant chaque pixel par le score $R(i)$ de la classe à laquelle son activation appartient. Un seuillage permet éventuellement de ne conserver que les activations les plus rares.
4. Pour fusionner les $C_l$ cartes de rareté d'une même couche sans diluer les signaux pertinents dans le bruit, chaque carte $M_c$ est pondérée selon la règle de *Laurent Itti* :
   $$w_c = \bigl(\max(M_c) - \text{mean}(M_c)\bigr)^2$$
   Une carte uniforme ou bruitée reçoit un poids quasi nul, alors qu'une carte présentant un pic localisé très net pèse fortement dans la somme. On obtient ainsi une DLCM (*Deep Layer Conspicuity Map*) par couche sélectionnée.
5. Les DLCM des différentes couches sont ré-échantillonnées vers une résolution commune puis fusionnées entre elles pour former la carte de rareté finale $S_{\text{rarity}}$.

Enfin, UniRare normalise et combine la carte de saillance du décodeur ($S_{\text{sal}}$) avec la carte de rareté ($S_{\text{rarity}}$) via sa fusion interne (`+`, `×`, `-` ou Itti) afin de produire la carte de saillance *bottom-up* finale $S_{BU}$. Dans notre cas, nous avons généré les variantes `+`, `×` et Itti, et retenu la méthode **Itti** (`saliency_Itti`) pour nos comparaisons principales.

Bien que les quatre modèles hôtes pré-entraînés (**UNISAL**, **TempSal**, **TranSalNetDense** et **TranSalNetRes**) soient évalués quantitativement dans nos expériences, nous illustrons qualitativement cette section avec **TranSalNetDense** (dont l'encodeur **DenseNet** réutilise les caractéristiques couche après couche pour fournir des *feature maps* multi-échelles riches à `RarityNetwork`, tandis que ses blocs **Transformer** capturent le contexte global de la scène), et utilisons **TempSal** (`saliency_Itti`) comme carte *bottom-up* de référence lors de la fusion avec ScanDDM (section 4).

### 2.3. Implémentation du pipeline UniRare (notebook Kaggle)

Cette sous-section décrit l'implémentation utilisée sur Kaggle (notebook dédié `unirare-final.ipynb` ainsi que le module UniRare du pipeline complet) pour exécuter les quatre modèles hôtes, comparer les cartes entre photos réelles et rendus 3DGS, puis évaluer la localisation par rapport aux annotations.

#### Environnement, dépendances et configuration

Le notebook clone le dépôt UniRare, installe ses dépendances et charge les poids pré-entraînés sans réentraînement. Les principales bibliothèques mobilisées sont **PyTorch** (chargement et inférence GPU des réseaux), **OpenCV / Pillow** (lecture et redimensionnement), **NumPy** (manipulation des cartes `.npy`), **Pandas** (organisation des tableaux et export CSV) et **Matplotlib** (visualisations).

Les principaux paramètres de configuration sont centralisés :

| Paramètre | Rôle |
| :--- | :--- |
| `PROJECT_ROOT` / `WORK` | Emplacement du dépôt UniRare cloné et dossier principal des résultats (`/kaggle/working/wp2_results`). |
| `MAP_ROOT` / `NORM_ROOT` | Dossiers de sauvegarde des cartes `.npy` brutes et de leurs copies normalisées dans $[0, 1]$. |
| `METRIC_ROOT` / `ANNOTATION_ROOT` | Dossier des métriques/CSV exportés et dossier contenant les annotations JSON (LabelMe). |
| `MODELS` | Modèles hôtes évalués : `Unisal`, `TranSalNetDense`, `TranSalNetRes` et `TempSal`. |
| `MAP_KIND` | Type de carte utilisé pour les comparaisons principales : `saliency_Itti`. |
| `LAYERS_INDEX` | Couches de l'encodeur extraites pour `RarityNetwork` : couches 3, 4 et 5. |
| `RUN_INFERENCE` | Si `True`, lance l'inférence ; si `False`, réutilise les cartes déjà générées sur disque. |

Quatre ensembles d'images sont déclarés : `LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP` et `LayoutB_TA`, chacun apparié entre deux conditions : photographies réelles (**GT**) et rendus 3DGS (**R** / `RENDER`).

#### Organisation des données, inférence et normalisation

Des fonctions utilitaires (`images_in`, `frame_key`, `safe_key`, `image_index`, `map_path`) construisent une clé relative par vue afin d'apparier rigoureusement chaque photo GT, son rendu 3DGS et les cartes produites.

La fonction `inference()` parcourt les quatre modèles, les quatre ensembles, les deux conditions (GT et R) et l'ensemble des vues. Chaque modèle est chargé une seule fois sur GPU (`eval()`, `torch.no_grad()`) puis libéré avec vidage du cache CUDA entre modèles. Pour chaque image :

1. Le modèle hôte produit la carte `saliency` et les activations intermédiaires `layers`.
2. `RarityNetwork` calcule la carte de rareté `rarity` à partir des couches 3, 4 et 5.
3. Cinq variantes sont sauvegardées en `.npy` (accompagnées de leurs superpositions `*_heatmap.png`) : `saliency`, `rarity`, `saliency_Add`, `saliency_Prod` et `saliency_Itti`.
4. Les éventuelles erreurs sont journalisées dans `inference_errors.csv`.

Une étape dédiée (`minmax()` et `normalize_all()`) produit ensuite une copie normalisée sur $[0, 1]$ des cartes `MAP_KIND` dans `NORM_ROOT` (en renvoyant une carte nulle en cas de carte constante pour éviter toute division par zéro), sans écraser les cartes brutes.

#### Comparaison GT / Rendus et évaluation par annotations JSON

- **Cohérence GT vs Rendus (`evaluate()` / `pair_metrics()`) :** sur chaque paire de vues communes `(GT, R)`, les cartes sont ramenées à la même résolution (redimensionnement de la carte R sur GT si nécessaire) et comparées selon trois métriques standards : **CC** (*Correlation Coefficient*), **SIM** (*Similarity*) et **KL** (*Kullback–Leibler divergence*, directionnelle `KL_GT_to_RENDER`). Les paires manquantes sont consignées dans `missing_pairs.csv` ; les scores sont exportés par vue (`metrics_per_frame.csv`) et agrégés (`summary_by_dataset_model.csv`).
- **Évaluation par annotations (`evaluate_annotations()` / `target_scores()`) :** les annotations 2D au format **LabelMe** (champ `shapes` contenant `label`, `points`, `shape_type`, ainsi que `imagePath`, `imageWidth` et `imageHeight`) sont associées à `LayoutA_TP` et `LayoutB_TP`. Pour chaque boîte englobante convertie en `(x_min, y_min, x_max, y_max)`, le pipeline calcule :
  - **Target mass** (notée $\text{Mass}_{\text{box}}$ en section 5) : part de la saillance totale contenue dans la boîte ;
  - **Peak hit** (noté *Max-in-box* en section 5) : vaut $1$ si le maximum global de la carte tombe dans la boîte, $0$ sinon ;
  - **Target coverage at 0.5** : proportion de pixels de la boîte dont la saillance normalisée est $\ge 0{,}5$ ;
  - **Box area fraction** (notée $\text{Aire}_{\text{box}}$ en section 5) : fraction de surface de l'image occupée par la boîte.
- **Traitement des vues sans boîte annotée :** sur le lot de **52 fichiers JSON** examinés, **30 contiennent au moins un rectangle** et **22 ont une liste `shapes` vide** (objet hors champ ou masqué). Les fichiers sans boîte ne reçoivent pas de zéro artificiel : ils sont isolés dans `annotation_no_boxes.csv` et exclus des moyennes de localisation par boîte (tandis que `annotation_unresolved.csv` recense uniquement les véritables erreurs de lecture ou d'appariement).

#### Ordre d'exécution, sorties et points de reproductibilité

Le pipeline s'exécute dans l'ordre suivant : inventaire des images $\rightarrow$ inférence UniRare $\rightarrow$ comparaison GT/R $\rightarrow$ normalisation $\rightarrow$ évaluation sur annotations $\rightarrow$ archivage ZIP (`wp2_results.zip`).

| Sortie (`wp2_results/`) | Contenu |
| :--- | :--- |
| `maps/` & `normalized/` | Cartes brutes `.npy` (5 variantes par modèle) et copies normalisées de `saliency_Itti`. |
| `metrics/metrics_per_frame.csv` & `summary_by_dataset_model.csv` | Scores `CC`, `SIM`, `KL` par vue puis agrégés (moyenne / écart-type) par dataset et modèle. |
| `metrics/annotation_metrics_per_box.csv` & `annotation_summary.csv` | Scores *Target mass*, *Peak hit*, *Target coverage* et *Box area fraction* par boîte et résumés. |
| `metrics/annotation_no_boxes.csv`, `annotation_unresolved.csv`, `missing_pairs.csv`, `inference_errors.csv` | Journaux de traçabilité (vues sans boîte, anomalies d'appariement ou erreurs d'inférence). |

**Points de reproductibilité & synthèse UniRare :** les comparaisons portent strictement sur les clés d'images communes aux dossiers GT et R, avec cohérence des noms entre `imagePath` et les fichiers images, et lecture systématique des moyennes en regard du nombre effectif de boîtes (`N_boxes`). Deux constats principaux ressortent spécifiquement de cette analyse UniRare :

1. **Très forte cohérence GT / Rendus :** les cartes de saillance *bottom-up* sont très proches entre photographies réelles et rendus 3DGS ; parmi les quatre architectures testées, **UNISAL** présente des scores de cohérence légèrement inférieurs à ceux de **TempSal**, **TranSalNetDense** et **TranSalNetRes**.
2. **Interprétation prudente de la localisation *bottom-up* :** vérifier si le maximum tombe dans la cible repose sur le *Peak hit* (*Max-in-box*), et vérifier la concentration de saillance sur la *Target mass* ($\text{Mass}_{\text{box}}$), mais ces valeurs doivent toujours être rapportées à la surface de la boîte (`Box area fraction`) — une grande boîte captant mécaniquement davantage de masse même sans guidage cible.

### 2.4. Résultats et analyse qualitative

Voici trois exemples représentatifs issus des vues de test (à gauche : image *Ground Truth* $I_k$ ; à droite : rendu 3DGS $\hat{I}_k$) :

![Carte de saillance UniRare (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00010_heatmap.png)

Sur cette première vue, on observe deux zones principales : le petit objet coloré au premier plan ainsi que le détail rouge/orange sur l'objet cylindrique blanc, qui ressortent fortement par contraste visuel. On constate également que la carte de saillance est continue (et non binaire) : des éléments secondaires comme la souris, le bloc du chargeur, le câble à gauche ou une zone du tableau en arrière-plan reçoivent une activation plus faible (bleu à vert).

D'autres résultats sous des angles de vue différents confirment ce comportement :

![Carte de saillance UniRare (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00015_heatmap.png)

Sous cet angle plus plongeant, le cylindre blanc et l'objet adjacent conservent le pic d'attention le plus élevé, ce qui illustre la cohérence du modèle *bottom-up* malgré le changement de point de vue. Les objets environnants (clavier en bas à gauche, souris et sac sombre au centre) sont détectés avec une intensité intermédiaire.

![Carte de saillance UniRare (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00025_heatmap.png)

Sur cette troisième vue, la saillance se concentre nettement sur l'objet contrasté au centre de la table, tandis que la pochette sombre, le chargeur en bas à droite et les pieds de chaises en arrière-plan n'attirent qu'une attention marginale.

**Comparaison GT vs rendus 3DGS :** qualitativement, les cartes de saillance $S_{BU}$ générées sur les photos réelles et sur les rendus 3DGS sont très proches. Les pics principaux au premier plan sont fidèlement préservés, ce qui indique que le rendu 3DGS conserve bien les contrastes et indices visuels dominants. Les rares écarts visibles restent faibles et se localisent principalement dans les zones périphériques ou d'arrière-plan (par exemple en haut à gauche sur ces trois vues), où la reconstruction 3DGS présente un léger flou ou de petits artefacts.

---

## 3. ScanDDM (*Top-Down*)

![Schéma de ScanDDM](/assets/scanddm.png)

Le schéma ci-dessus représente le fonctionnement de ScanDDM. Contrairement à UniRare, ce framework adopte une approche *top-down* : il combine un modèle de segmentation *zero-shot* (**CLIPSeg**) avec un processus stochastique de **course Drift-Diffusion** afin de simuler le parcours visuel d'un observateur cherchant un objet précis dans une scène.

### 3.1. Description

ScanDDM est un modèle de recherche visuelle *top-down* qui simule la manière dont l'œil humain explore une image lorsqu'il a un objectif précis en tête. Il prend en entrée une paire composée d'une image — photographie réelle *Ground Truth* ($I_k$) ou rendu 3DGS issu du WP1 ($\hat{I}_k$) — et d'un **prompt texte** désignant la cible recherchée (par exemple *« cup »* ou *« keyboard »*). Il produit deux sorties complémentaires : une carte a priori sémantique $V_{TD}$ et un ensemble de *scanpaths* simulés $\{(x_t, y_t, d_t)\}$ pour $N$ observateurs virtuels.

***Pour rappel :***

- **La carte a priori *top-down* ($V_{TD}$)** est une matrice 2D de même résolution que l'image étudiée (sauvegardée au format NumPy `.npy`). Contrairement à $S_{BU}$, ses valeurs élevées ne signalent pas ce qui est visuellement contrasté, mais les zones qui correspondent sémantiquement au prompt texte.
- **Un *scanpath* (parcours visuel)** est une séquence chronologique ordonnée de fixations $\{(x_t, y_t, d_t)\}_{t=1}^{T}$, où $(x_t, y_t)$ désigne la position de la $t$-ième fixation dans l'image et $d_t$ sa durée. Là où une carte de saillance résume *où* l'attention se porte de manière statique, le *scanpath* modélise la **dynamique temporelle** de la recherche jusqu'à la cible.
- **La segmentation *zero-shot*** consiste à délimiter, pixel par pixel, des objets à partir d'un simple prompt texte, sans réentraînement et même pour des catégories qui n'ont jamais été annotées lors de l'entraînement à la segmentation.

### 3.2. CLIP & CLIPSeg

Pour approfondir le fonctionnement interne de ScanDDM, voici le rôle de sa brique de segmentation *zero-shot*.

**CLIP** est un modèle pré-entraîné qui aligne images et textes dans un espace de représentation commun, permettant d'associer un texte au contenu de l'image au niveau global de celle-ci. Il sait si quelque chose se trouve sur l'image, mais pas encore *où*.

**CLIPSeg** adapte *CLIP* à la prédiction dense pixel par pixel : il garde l'encodeur de CLIP gelé — gardant ainsi sa compréhension sémantique *zero-shot* — et ajoute un décodeur de type *Transformer* conditionné par le prompt, ce qui permet de délimiter la zone de l'objet et d'obtenir la carte a priori $V_{TD}$.

### 3.3. Fonctionnement de ScanDDM

Ce *workflow* est appliqué de manière identique aux images *Ground Truth* ($I_k$) et aux rendus 3DGS ($\hat{I}_k$), pour les mêmes prompts cibles et avec une **graine aléatoire fixe** afin de garantir la reproductibilité des simulations.

Le pipeline se déroule en **4 étapes** :

1. **Segmentation *zero-shot* avec CLIPSeg :** l'image ($I_k$ ou $\hat{I}_k$) et le prompt texte sont transmis à **CLIPSeg**, qui localise la cible sans réentraînement sur nos scènes et génère la carte a priori *top-down* $V_{TD}$, attribuant une forte activation aux régions sémantiquement compatibles avec le prompt.

2. **Calcul des taux de dérive et course Drift-Diffusion :** à partir de $V_{TD}$, ScanDDM modélise le choix de la prochaine fixation comme une **course d'accumulateurs** (*Drift-Diffusion race*). Chaque position candidate $p$ accumule de l'évidence $q_p(t)$ au fil du temps selon l'équation stochastique :

   $$
   dq_p(t) = \underbrace{I_p\,dt}_{\text{Drift}} + \underbrace{\sigma\,dW_p(t)}_{\text{Diffusion}}
   $$

   - **Dérive (*Drift*, $I_p\,dt$) :** décrit la vitesse moyenne d'accumulation de l'évidence pour le candidat $p$ (pente moyenne de la trajectoire $q_p(t)$, en unités d'évidence par seconde), proportionnelle à sa pertinence dans $V_{TD}$.
   - **Diffusion ($\sigma\,dW_p(t)$) :** bruit aléatoire qui fait osciller chaque trajectoire autour de sa tendance moyenne, permettant au processus de départager des candidats proches.

   La course s'arrête dès qu'un candidat $p^*$ dépasse son meilleur concurrent d'un seuil de décision fixé.

3. **Génération d'une fixation et mise à jour de la dynamique séquentielle :** l'accumulateur gagnant $p^*$ fixe à la fois les coordonnées spatiales $(x_t, y_t)$ de la fixation suivante et la durée $d_t$ de la fixation courante (temps mis pour atteindre le seuil). Cette nouvelle position est ensuite réinjectée dans le module de **dynamique séquentielle**, qui met à jour les taux de dérive pour l'étape $t+1$ selon les contraintes cognitives et oculomotrices du modèle :
   - **La position courante :** point de départ de la prochaine saccade, dont la valeur $V_{p_c}$ module la durée de rétention du regard.
   - **Les biais oculomoteurs (distance et direction) :** les emplacements proches du regard actuel et les mouvements horizontaux/verticaux sont favorisés par rapport aux grands sauts diagonaux.
   - **L'inhibition de retour (*Inhibition of Return*, IOR) :** les zones déjà explorées sont pénalisées afin d'empêcher le regard de rester bloqué indéfiniment sur un même point.

4. **Agrégation sur $N$ observateurs simulés :** la boucle (étapes 2 et 3) se répète jusqu'à épuisement de la durée d'observation simulée (`experiment_dur = 4,5` s). Le processus Drift-Diffusion étant stochastique, la simulation est exécutée pour **$N = 50$ observateurs virtuels** (avec graine fixe) par vue et par prompt, afin d'estimer de manière fiable les statistiques de recherche évaluées ensuite sur les *scanpaths* (courbe $TFP(k)$, nombre moyen de fixations et temps jusqu'à la cible).

### 3.4. Implémentation du pipeline ScanDDM (notebook Kaggle)

Par symétrie avec le pipeline UniRare (section 2.3), l'exécution de ScanDDM suit la même logique d'inférence reproductible sans réentraînement, d'appariement strict GT/R et d'évaluation quantitative sur les mêmes annotations.

#### Environnement, dépendances et configuration

Le notebook Kaggle clone le dépôt `scanDDM` et s'appuie sur **PyTorch (CUDA)**, **CLIPSeg / Transformers**, **NumPy**, **SciPy** (tests de Wilcoxon et corrélation de Spearman), **Pandas**, **Pillow** et **Matplotlib**. Les simulations étant coûteuses sur CPU, l'exécution est parallélisée via des *workers* isolés répartis sur les GPU disponibles (ex. 4 *workers* sur Kaggle T4 $\times 2$) afin d'éviter les conflits CUDA.

Les principaux paramètres de simulation sont centralisés :

| Paramètre | Valeur / Rôle |
| :--- | :--- |
| `PROMPT` | Catégorie cible *COCO-Search18* transmise à CLIPSeg (`"keyboard"`). |
| `N_OBS` | Nombre d'observateurs virtuels simulés par vue (`50`). |
| `SEED` / `SEED_NOISE_FLOOR` | Graine fixe partagée entre GT et R (`42`), et seconde graine sur GT (`43`) pour le plancher de bruit. |
| `SCANDDM_KWARGS` | Paramètres du modèle de diffusion : `experiment_dur = 4.5` s, `fps = 50`, `threshold = 1.5`, `noise = 3.0`, `kappa = 30`, `eta = 25`. |
| `LAYOUT` / `TARGET_CONDITION` / `SPLIT` | Sélection des quatre ensembles (`LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP`, `LayoutB_TA`) sur le split `test` (ou `training`). |
| `MARGIN_PX` / `MAX_K` / `ENTROPY_GRID_SHAPE` | Paramètres d'évaluation : marge fixe `15` px (sensibilité `[5, 10, 15, 20, 30]`), budget `k = 10`, grille TA `(16, 9)`. |

#### Organisation des données, simulation et normalisation

Comme pour UniRare, les vues GT et R sont alignées par nom de fichier et vérifiées en résolution exacte ($457 \times 838$ px). Pour chaque vue et chaque condition (`gt`, `renders`, ainsi que `gt_noisefloor` sur GT avec `SEED_NOISE_FLOOR`), le pipeline réinitialise la graine aléatoire avant la simulation et sauvegarde :

1. La carte a priori *top-down* brute $V_{TD}$ au format NumPy (`*_vtd.npy`).
2. L'ensemble des $N = 50$ trajectoires oculaires au format JSON (`*_scans.json`, chaque fixation stockée sous la forme `[x, y, duration]`).
3. Les planches visuelles individuelles et comparatives côte à côte GT vs Rendu (`*_gt_vs_render.png`).

Une reprise intelligente ignore automatiquement les vues déjà calculées. Avant la fusion pondérée (section 4), chaque carte $V_{TD}$ est redimensionnée bilinéairement à la résolution native de l'image puis normalisée par min-max sur $[0, 1]$, exactement comme $S_{BU}$.

#### Comparaison GT / Rendus et évaluation par annotations JSON

Le raisonnement d'évaluation suit strictement le même découpage en deux volets que pour UniRare :

- **Cohérence GT vs Rendus :** les cartes $V_{TD}$ (cas $\alpha = 0$) et les cartes fusionnées $S_\alpha$ sont comparées vue par vue entre GT et R avec les mêmes métriques **CC**, **SIM** et **KL** (médiane et IC 95 % par *bootstrap*), complétées par des tests appariés de **Wilcoxon** sur les performances de recherche et une comparaison au **plancher de bruit** (*Noise Floor*).
- **Évaluation par annotations LabelMe :** le pipeline exploite les mêmes fichiers JSON LabelMe que pour UniRare. Sur les scènes `TP`, chaque vue contenant une boîte correspondant au prompt du layout (`keyboard` pour A, `mouse` pour B) est évaluée en **TP** (métriques *scanpaths* $TFP(k)$, $TFP\text{-}AUC$, fixations/temps sur essais réussis, et métriques cartes $\text{Mass}_{\text{box}}$, enrichissement, *Max-in-box*), tandis que les vues dont la liste `shapes` est vide sont basculées automatiquement vers l'analyse **TA** (entropie spatiale sur grille $16 \times 9$, biais central et *hotspots* attracteurs). Sur les scènes `TA` dédiées, le chargement des boîtes `TP` est désactivé afin d'évaluer 100 % des vues en TA.

#### Ordre d'exécution, sorties et points de reproductibilité

Le pipeline enchaîne : appariement des vues $\rightarrow$ simulation ScanDDM (`gt`, `renders`, `gt_noisefloor`) $\rightarrow$ export des planches comparatives $\rightarrow$ fusion avec UniRare $\rightarrow$ métriques `CC`/`SIM`/`KL` $\rightarrow$ évaluation TP & TA $\rightarrow$ export du pack rapport ZIP.

| Sortie (pack rapport WP2) | Contenu |
| :--- | :--- |
| `03_scanddm_gt_vs_renders/` & `07_scanpaths_json/` | Planches comparatives 4 panneaux (GT vs R) et trajectoires brutes `*_scans.json` (`gt`, `renders`, `gt_noisefloor`). |
| `01_metriques_csv/map_similarity_*.csv` | Métriques `CC`, `SIM`, `KL` par vue et synthèses par $\alpha$ (dont $\alpha = 0$ pour $V_{TD}$). |
| `01_metriques_csv/tp_*.csv` & `ta_*.csv` | Détails et synthèses TP (*scanpaths*, sensibilité à la marge, Wilcoxon, cartes) et TA (entropie, *hotspots*). |
| `02_figures_metriques/` | Courbes $TFP(k)$, `CC`/`SIM`/`KL` vs $\alpha$, *sanity checks* TP (boîtes + *scanpaths*) et *hotspots* TA. |

**Points de reproductibilité & synthèse ScanDDM :** la reproductibilité repose sur l'usage de la même graine (`SEED = 42`) pour GT et R, sur le contrôle du plancher de bruit (`SEED_NOISE_FLOOR = 43`), et sur la vérification visuelle systématique de l'alignement boîtes 2D / cartes $V_{TD}$ (*sanity checks*). Deux constats majeurs ressortent spécifiquement de ScanDDM :

1. **Cohérence GT / Rendus élevée mais dépendante de la présence de cible :** les cartes $V_{TD}$ restent quasi identiques entre GT et R lorsque la cible est visible, mais se montrent plus sensibles aux petites différences visuelles du rendu 3DGS sur les vues sans cible.
2. **Localisation fortement guidée par la visibilité de la cible :** le guidage sémantique permet une détection rapide sur la majorité des vues TP, les échecs provenant principalement des cibles très petites ou rasantes (limite intrinsèque de CLIPSeg) ainsi que de faux positifs focalisés sur les vues TA.

### 3.5. Résultats et analyse qualitative

Les figures ci-dessous présentent quatre vues de test représentatives pour le prompt *« keyboard »* (`seed = 42`, $N = 50$ observateurs). Sur chaque planche figurent, de gauche à droite : la carte a priori $V_{TD}$ sur la photo GT, $V_{TD}$ sur le rendu 3DGS, puis les fixations simulées (nuage des 50 observateurs en jaune et trajectoire #1 en rouge) sur GT et sur rendu.

![Résultat ScanDDM – vue 00015, cible keyboard](/Results/ScanDDM/00015_keyboard_gt_vs_render.png)

**3.5.1. Localisation réussie sur une cible tronquée en périphérie :** le clavier n'est que partiellement visible dans le coin inférieur gauche, alors qu'une sacoche noire volumineuse occupe le centre du bureau. Malgré ce distracteur central, CLIPSeg produit une activation $V_{TD}$ très nette et bien centrée sur le clavier, aussi bien sur la photographie GT que sur le rendu 3DGS. Dans les deux conditions, les *scanpaths* démarrent près du centre (fixation `1` sur le bas de la sacoche, traduisant le biais central initial) puis effectuent une saccade directe vers le clavier dès la fixation `2`, où se concentre la quasi-totalité des fixations suivantes.

![Résultat ScanDDM, cible keyboard](/Results/ScanDDM/00000_keyboard_gt_vs_render.png)

**3.5.2. Distracteur sémantique en angle rasant :** sous cet angle très rasant, le clavier en arrière-plan à gauche devient difficilement lisible tandis qu'une sacoche noire rectangulaire apparaît au centre-droit derrière le flacon blanc. CLIPSeg confond cet objet sombre avec la cible recherchée et y place un pic $V_{TD}$ unique et intense. En conséquence, après une première fixation sur la pochette au premier plan (`1`), les 50 observateurs convergent massivement vers la sacoche (`2` à `5+`). L'erreur étant rigoureusement identique sur GT et sur le rendu, elle relève d'une limite sémantique de CLIPSeg face au point de vue, et non d'un artefact 3DGS.

![Résultat ScanDDM, cible keyboard](/Results/ScanDDM/00025_keyboard_gt_vs_render.png)

![Résultat ScanDDM, cible keyboard](/Results/ScanDDM/00010_keyboard_gt_vs_render.png)

**3.5.3. Faux positifs en l'absence de cible visible :** lorsque le clavier n'apparaît pas dans le champ de vue, ScanDDM ne disperse pas uniformément ses fixations mais se focalise sur des distracteurs sombres posés sur le bureau. Sur la première vue, la pochette noire rectangulaire capte un fort faux positif de CLIPSeg et attire presque toutes les fixations dès la deuxième saccade, illustrant le *biais de contexte et de forme* du modèle. Sur la deuxième, l'activation principale se concentre sur le petit objet sombre accolé à la tasse blanche ; on note ici une légère nuance qualitative entre conditions, une faible activation secondaire verte visible sur le bord gauche de la photo GT s'atténuant sur le rendu 3DGS, sans toutefois modifier le foyer principal des fixations.

**Comparaison GT vs rendus 3DGS :** sur l'ensemble de ces vues, les cartes $V_{TD}$ et la répartition spatiale des 50 observateurs simulés restent remarquablement cohérentes entre photographies réelles et rendus 3DGS. Les rares écarts visibles au niveau de la trajectoire individuelle #1 (ordre exact ou léger décalage autour d'un même foyer) restent compatibles avec la variabilité stochastique intrinsèque du modèle Drift-Diffusion. Surtout, les cas d'échec observés se produisent de manière identique sur GT et sur rendu : la reconstruction 3DGS préserve donc fidèlement le guidage sémantique *top-down* de ScanDDM, les limites principales provenant de CLIPSeg lui-même (confusion avec des objets sombres rectangulaires sur le bureau).

---

## 4. Fusion UniRare + ScanDDM

Afin de combiner l'attention *top-down* (guidée par la cible) et l'attention *bottom-up* (guidée par la saillance visuelle), on redimensionne à la résolution native puis on normalise par min-max dans $[0, 1]$ la carte a priori de ScanDDM ($\tilde{V}_{\text{TD}}$) et la carte de saillance d'UniRare ($\tilde{S}_{\text{BU}}$, issue de `TempSal/saliency_Itti`), avant de les fusionner pour cinq valeurs de pondération selon la formule :

$$
S_\alpha = (1 - \alpha)\,\tilde{V}_{\text{TD}} + \alpha\,\tilde{S}_{\text{BU}}, \qquad \alpha \in \{0,\ 0{,}25,\ 0{,}5,\ 0{,}75,\ 1\}
$$

La carte fusionnée $S_\alpha$ évolue ainsi progressivement en fonction du paramètre $\alpha$ :

- **$\alpha = 0$ (purement *top-down*) :** la carte correspond intégralement à la carte a priori $\tilde{V}_{\text{TD}}$ de ScanDDM. La *heatmap* se concentre uniquement sur l'objet recherché (lorsque celui-ci est correctement localisé), sans tenir compte des distracteurs visuels.
- **$0 < \alpha < 1$ (combinaison intermédiaire) :** plus $\alpha$ augmente, plus la contribution d'UniRare ($\tilde{S}_{\text{BU}}$) gagne en importance sur la *heatmap*, faisant progressivement apparaître les éléments visuellement saillants de la scène.
- **$\alpha = 1$ (purement *bottom-up*) :** le prompt cible n'est plus pris en compte et le résultat correspond uniquement à la sortie $\tilde{S}_{\text{BU}}$ d'UniRare.

---

## 5. Questions d'analyse

Afin de conclure cette partie du projet, nous répondons aux deux questions de recherche posées au début de ce chapitre, en confrontant le comportement des modèles sur photographies réelles (*Ground Truth*, GT) et sur rendus 3D Gaussian Splatting (3DGS, R) à travers l'ensemble des **103 vues de test** réparties sur les quatre configurations du jeu de données (**Layout A** et **Layout B**, chacun en conditions **TP** et **TA**).

---

### 5.1. Est-ce que l'algorithme trouve la cible ?

Pour répondre à cette première question, nous évaluons la capacité de localisation des cibles recherchées (**clavier** dans le Layout A, **souris** dans le Layout B) selon trois approches complémentaires : la recherche guidée *top-down* par trajectoires simulées (**ScanDDM**), la saillance purement visuelle *bottom-up* (**UniRare**), et la **fusion pondérée** $S_\alpha$ combinant ces deux sources d'information.

#### Protocole expérimental et définition des métriques

##### 1. Dispositif expérimental commun

L'évaluation couvre **quatre configurations** issues de deux agencements distincts de la scène (*layouts*) :

| Configuration | Agencement | Cible recherchée | Résolution | Vues totales | Vues TP (cible visible) | Vues TA (sans cible) | Aire moyenne / médiane de la cible (min – max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Scène épurée (~6 objets) | Clavier (`keyboard`) | $457 \times 838$ | 26 | **16** | **10** | 10,02 % / 6,77 % (0,71 % – 30,19 %) |
| **Layout A — TA** | Scène épurée (sans cible) | Clavier (`keyboard`) | $456 \times 834$ | 25 | **0** | **25** | — |
| **Layout B — TP** | Scène encombrée (~20 objets) | Souris (`mouse`) | $456 \times 837$ | 26 | **14** | **12** | 0,93 % / 0,82 % (0,32 % – 2,89 %) |
| **Layout B — TA** | Scène encombrée (sans cible) | Souris (`mouse`) | $456 \times 837$ | 26 | **0** | **26** | — |

Le second agencement cumule ainsi **deux difficultés majeures** par rapport au premier : un encombrement visuel beaucoup plus élevé (environ vingt distracteurs) et une cible **près de 11 fois plus petite en surface apparente moyenne** (**0,93 %** contre **10,02 %** de l'image). Au total, l'évaluation porte sur **30 vues TP** (soit 1 500 trajectoires simulées par condition) et **73 vues TA** (22 vues hors-champ au sein des scènes TP et 51 vues issues des deux séquences TA dédiées).

Les photographies originales (GT) et les rendus 3DGS (R) sont soumis à un protocole strictement symétrique : pour chaque vue, ScanDDM simule **$N = 50$ observateurs virtuels** avec une graine aléatoire fixe identique entre les deux conditions (`seed = 42`). Un second tirage indépendant sur les photographies originales (*Noise Floor*, `seed = 43`) estime la variabilité stochastique intrinsèque du modèle — c'est-à-dire la part d'aléatoire propre au processus de diffusion, par opposition à un comportement déterministe.

##### 2. Vues avec cible présente (*Target Present*, TP)

- **Définition du *Target Hit* :** chaque cible visible est délimitée par une boîte englobante 2D $B = [x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$ issue des annotations LabelMe du WP1. Une fixation simulée de coordonnées $(x, y)$ est comptabilisée comme un ***Target Hit*** lorsqu'elle tombe dans cette boîte élargie d'une **marge fixe uniforme $m = 15$ pixels** de chaque côté :
  $$x \in [x_{\min} - m,\; x_{\max} + m] \quad \text{et} \quad y \in [y_{\min} - m,\; y_{\max} + m]$$
  Cette marge uniforme tient compte de la zone de vision nette autour du point fixé (tolérance fovéale) ainsi que des légères imprécisions de détourage. Elle est volontairement fixée en pixels (et non en pourcentage de la boîte) afin de rester indépendante de la taille de l'objet ; une étude de sensibilité sur $m \in \{5, 10, 15, 20, 30\}$ pixels vérifie ensuite que les conclusions ne dépendent pas de ce seuil. Chaque trajectoire est évaluée sur un budget maximal de **$K_{\max} = 10$ fixations**.

- **Probabilité cumulée $TFP(k)$ et aire normalisée ($TFP\text{-}AUC$) :** conformément au protocole standard *COCO-Search18*, la probabilité cumulée de fixation de la cible (*Target Fixation Probability*) mesure, pour chaque rang $k \in \{1, \dots, 10\}$, la proportion des $N$ trajectoires ayant déjà atteint la cible en au plus $k$ fixations :
  $$TFP(k) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\!\left[k_{\text{hit}, i} \le k\right]$$
  Cette courbe monotone croissante indique à la fois la détection immédiate ($TFP(1)$) et le taux de réussite final ($TFP(10)$). Pour résumer toute la dynamique en un seul score capable de distinguer une recherche rapide d'une recherche tardive à taux final égal, on calcule l'aire sous la courbe par la **méthode des trapèzes**, puis on la normalise par l'aire maximale théorique ($K_{\max} - 1 = 9$) afin d'obtenir un indice compris dans $[0, 1]$ :
  $$TFP\text{-}AUC = \frac{1}{K_{\max} - 1} \sum_{k=1}^{K_{\max} - 1} \frac{TFP(k) + TFP(k+1)}{2}$$
  Plus $TFP\text{-}AUC$ se rapproche de $TFP(10)$, plus la cible est trouvée tôt dans la séquence.

- **Nombre de fixations et temps jusqu'à la cible :** pour chaque trajectoire qui atteint la cible, on relève le rang $k_{\text{hit}}$ de la première fixation gagnante ainsi que le temps cumulé avant détection, défini comme la somme des durées des fixations **précédant** ce *hit* ($0\,\text{s}$ si la cible est touchée dès $k = 1$). Ces deux indicateurs sont calculés **uniquement sur les trajectoires réussies** : attribuer une valeur arbitraire aux échecs mélangerait en effet deux phénomènes distincts (le taux d'échec, déjà mesuré par $TFP(10)$, et l'efficacité temporelle lorsque la cible est trouvée).

- **Localisation sur les cartes de saillance (UniRare, $V_{TD}$ et fusion $S_\alpha$) :** les cartes continues issues d'UniRare ($S_{BU}$), du prior *top-down* de ScanDDM ($V_{TD}$) et de leur fusion pondérée $S_\alpha = (1-\alpha)\tilde{V}_{TD} + \alpha\tilde{S}_{BU}$ ($\alpha \in \{0 ; 0{,}25 ; 0{,}50 ; 0{,}75 ; 1\}$) sont évaluées sur la boîte stricte $B$ (et vérifiées avec $+15$ pixels) selon quatre critères cohérents avec la section 2.3 :
  - **Part de masse dans la boîte (*Target mass*, $\text{Mass}_{\text{box}}$) :** fraction de l'énergie totale de la carte concentrée sur la cible,
    $$\text{Mass}_{\text{box}} = \frac{\sum_{(x,y) \in B} S(x,y)}{\sum_{\text{tous } (x,y)} S(x,y)}$$
  - **Facteur d'enrichissement par rapport au hasard :** rapport $\text{Mass}_{\text{box}} / \text{Aire}_{\text{box}}$, où $\text{Aire}_{\text{box}}$ (*Box area fraction*) est la fraction de surface occupée par la boîte. Une valeur de $1\times$ correspond à une carte uniforme (niveau de chance) ; ce ratio est indispensable pour comparer équitablement le clavier du Layout A (10,0 %) et la souris du Layout B (0,93 %).
  - **Pic maximal dans la boîte (*Max-in-box* / *Peak hit*) :** indicateur binaire vérifiant si le maximum global $\arg\max_{(x,y)} S(x,y)$ tombe à l'intérieur de la boîte cible, moyenné sur l'ensemble des vues TP.
  - **Couverture cible au seuil 0,5 (`Cov@0.5`) :** proportion de pixels de la boîte dont la saillance normalisée dans $[0, 1]$ atteint au moins $0{,}5$.

##### 3. Vues sans cible visible (*Target Absent*, TA)

En l'absence de cible, la notion de *Target Hit* n'a plus lieu d'être : on évalue alors comment l'algorithme explore la scène et quelles régions attirent son attention.

- **Entropie spatiale des fixations :** l'ensemble des fixations simulées (dans la limite des $K_{\max} = 10$ premières fixations) est projeté sur une grille spatiale fixe de **$16 \times 9$ cellules** ($M = 144$ cellules, adaptée au ratio portrait des images afin d'obtenir des cellules quasi carrées). En notant $p_c$ la proportion de fixations tombant dans la cellule $c$, l'entropie de Shannon (en bits) et sa version normalisée dans $[0, 1]$ s'écrivent :
  $$H = -\sum_{c=1}^{M} p_c \log_2(p_c), \qquad H_{\text{norm}} = \frac{H}{\log_2(M)} \quad (\text{avec } \log_2(144) \approx 7{,}17\text{ bits})$$
  Une entropie **faible** révèle un verrouillage sur un petit nombre de faux positifs, tandis qu'une entropie **élevée** traduit une exploration large et dispersée de la scène.
- **Biais central et zones attractrices (distracteurs) :** l'entropie est complétée par la distance moyenne au centre (normalisée par la demi-diagonale), la dispersion radiale (en pixels) et la part de fixations concentrée sur la cellule dominante (**hotspot principal**).

---

#### Résultats TP — Trajectoires simulées (ScanDDM : Layout A vs Layout B)

Le tableau suivant synthétise les performances de recherche de ScanDDM sur les **16 vues TP du Layout A** (clavier), les **14 vues TP du Layout B** (souris) et l'ensemble agrégé des **30 vues TP** :

| Scène / Agrégat | Condition | Vues TP (trajectoires) | `TFP@1` | `TFP@2` | `TFP@10` | `TFP-AUC` | Fixations avant cible (moy. / méd.) | Temps avant cible (moy. / méd.) | Wilcoxon Rendu − GT (`AUC` / `TFP@10`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A (clavier)** | **Photos (GT)** | 16 (800) | 28,0 % | 75,5 % | **76,8 %** | **0,738** | 1,67 / 2,0 | 0,347 s / 0,258 s | — |
| **Layout A (clavier)** | **Rendus 3DGS** | 16 (800) | 27,8 % | 74,1 % | **75,2 %** | **0,723** | 1,67 / 2,0 | 0,358 s / 0,265 s | $\Delta = 0{,}000$, $p = 0{,}496$ / $p = 0{,}180$ |
| **Layout A (clavier)** | **Plancher de bruit** | 16 (800) | 28,1 % | 75,2 % | **76,6 %** | **0,735** | 1,68 / 2,0 | 0,370 s / 0,260 s | — |
| **Layout B (souris)** | **Photos (GT)** | 14 (700) | 6,3 % | 23,4 % | **25,3 %** | **0,240** | 1,84 / 2,0 | 0,361 s / 0,308 s | — |
| **Layout B (souris)** | **Rendus 3DGS** | 14 (700) | 5,7 % | 33,4 % | **41,0 %** | **0,379** | 2,10 / 2,0 | 0,512 s / 0,390 s | $\Delta = +0{,}010$, **$p = 0{,}028$** / **$p = 0{,}025$** |
| **Layout B (souris)** | **Plancher de bruit** | 14 (700) | 6,6 % | 21,3 % | **24,0 %** | **0,227** | 1,84 / 2,0 | 0,381 s / 0,321 s | — |
| **Total agrégé (A + B)** | **Photos (GT)** | 30 (1 500) | 17,9 % | 51,2 % | **52,7 %** | **0,505** | 1,71 / 2,0 | 0,350 s / 0,264 s | — |
| **Total agrégé (A + B)** | **Rendus 3DGS** | 30 (1 500) | 17,5 % | 55,1 % | **59,3 %** | **0,563** | 1,81 / 2,0 | 0,407 s / 0,304 s | — |
| **Total agrégé (A + B)** | **Plancher de bruit** | 30 (1 500) | 18,1 % | 50,1 % | **52,1 %** | **0,498** | 1,72 / 2,0 | 0,372 s / 0,284 s | — |

##### 1. Layout A (scène épurée, cible « clavier ») : localisation rapide et très fiable dès que la cible est lisible

- **Dynamique rapide :** un peu plus d'un quart des trajectoires touchent déjà le clavier dès la 1re fixation (sur les vues en gros plan où l'objet est centré), puis la détection bondit dès la 2e fixation (**75,5 %** sur GT, **74,1 %** sur rendus) pour culminer à **76,8 %** (GT) et **75,2 %** (rendus) en 10 fixations. Sur les essais réussis, la cible est trouvée en moyenne en **1,67 fixation** (médiane de 2 fixations, soit **~0,26 s**).
- **Seuil net de taille apparente :** sur photographies, **12 vues sur 16** (toutes celles où le clavier couvre au moins **2,9 %** de l'image) atteignent **100 %** de réussite, **1 vue** intermédiaire (cible à **1,9 %**) reste partielle (**28 %** sur GT, **26 %** sur rendus), et **3 vues** échouent totalement (**0 %**). Ces trois échecs correspondent systématiquement aux plus petites boîtes (entre **0,71 %** et **1,28 %** de l'image, sous angle rasant), traduisant une limite intrinsèque de CLIPSeg.
- **Équivalence GT vs rendus et robustesse à la marge :** les tests appariés de Wilcoxon ne montrent aucune dégradation significative liée au 3DGS ($p = 0{,}496$ sur l'AUC, $p = 0{,}180$ sur `TFP@10`). L'écart moyen (−1,5 point) vient presque d'une seule vue (cible à 4,6 %) qui passe de **100 % à 78 %**. En faisant varier la marge de **5 à 30 pixels**, `TFP-AUC` évolue très régulièrement de **0,725 à 0,764** (GT) et de **0,711 à 0,752** (rendus).

##### 2. Layout B (scène encombrée, cible « souris ») : forte chute liée à la petite taille et à l'encombrement, avec un effet inattendu du rendu 3DGS

- **Chute drastique des performances absolues :** dans la scène encombrée, la souris ne couvre en moyenne que **0,93 %** de l'image (toutes les boîtes sauf une restent sous 1,3 %, soit précisément la zone de taille qui faisait déjà échouer le Layout A). Le taux final `TFP@10` recule ainsi à **25,3 %** sur photographies originales (**51,5 points** de moins que sur le Layout A, `AUC = 0,240`) et **41,0 %** sur rendus 3DGS (`AUC = 0,379`). La détection dès la première fixation devient rare (**6,3 %** sur GT, **5,7 %** sur rendus), et même lorsque la souris est atteinte, elle demande un peu plus d'exploration (**1,84** à **2,10** fixations ; **0,361 s** à **0,512 s**).
- **Un profil fragmenté :** contrairement au Layout A très binaire, les performances sur le Layout B sont beaucoup plus dispersées : sur GT, seule **1 vue sur 14** atteint 100 %, **6 vues** obtiennent une détection partielle et **7 vues** échouent totalement (0 %). Sur rendus 3DGS, **3 vues sur 14** atteignent 100 %, **6 vues** sont partielles et **5 vues** restent à 0 %.
- **Hausse statistiquement significative sur rendus 3DGS :** contrairement au Layout A, les rendus 3DGS obtiennent ici un score significativement plus élevé que les photos réelles (`+15,7` points sur `TFP@10`, Wilcoxon $p = 0{,}025$ ; `+0,139` sur l'AUC, $p = 0{,}028$, avec jusqu'à `+80` points sur la vue la plus favorable pour une cible à 0,96 % de l'image). Ce résultat ne signifie pas que la souris est physiquement mieux reconstruite en 3DGS, mais illustre la **sensibilité non linéaire de CLIPSeg en régime limite** : dans une scène très encombrée, le léger lissage des textures haute fréquence d'arrière-plan par le 3DGS réduit ponctuellement la réponse de distracteurs voisins, ce qui renforce la masse relative sur la souris (**11,2 % $\rightarrow$ 16,0 %**) et suffit à faire franchir le seuil de décision Drift-Diffusion sur plusieurs vues. Là encore, la sensibilité à la marge (`5 → 30 px`) confirme la stabilité du constat (`TFP-AUC` : **0,217 $\rightarrow$ 0,278** sur GT contre **0,350 $\rightarrow$ 0,419** sur rendus).

---

#### Résultats TP — Cartes de saillance (UniRare, prior *top-down* et fusion $S_\alpha$)

| Layout (aire moyenne cible) | Modèle / Pondération | $\text{Mass}_{\text{box}}$ moy. (`GT` / `R`) | Enrichissement vs hasard (`GT` / `R`) | `Max-in-box` strict (`GT` / `R`) | `Max-in-box` $+15$ px (`GT` / `R`) | `Cov@0.5` (`GT` / `R`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A** (10,02 %) | **Prior *top-down* seul ($\alpha = 0$)** | **71,7 %** / **69,1 %** | **11,39×** / **8,82×** | **81,2 %** / **68,8 %** | 81,2 % / 68,8 % | 33,3 % / 25,7 % |
| **Layout A** | **Fusion $\alpha = 0{,}25$** | 37,9 % / 36,8 % | 4,55× / 3,86× | **81,2 %** / **68,8 %** | 81,2 % / 68,8 % | 35,7 % / 27,5 % |
| **Layout A** | **Fusion $\alpha = 0{,}50$** | 26,0 % / 25,5 % | 2,87× / 2,58× | **75,0 %** / **68,8 %** | 81,2 % / 68,8 % | 39,8 % / 33,1 % |
| **Layout A** | **Fusion $\alpha = 0{,}75$** | 19,5 % / 19,3 % | 2,05× / 1,94× | 31,2 % / 25,0 % | 31,2 % / 25,0 % | 23,5 % / 18,2 % |
| **Layout A** | **UniRare TempSal ($\alpha = 1$)** | 15,3 % / 15,2 % | 1,56× / 1,54× | 12,5 % / 12,5 % | 12,5 % / 12,5 % | 10,5 % / 10,5 % |
| **Layout A** | *UniRare — TranSalNetDense / Res / Unisal* | 14,0–17,4 % / 13,8–17,3 % | 1,57–1,88× / 1,52–1,88× | 6,2–12,5 % / 12,5 % | 6,2–12,5 % / 12,5 % | 2,2–11,4 % / 3,0–10,7 % |
| **Layout B** (0,93 %) | **Prior *top-down* seul ($\alpha = 0$)** | **11,2 %** / **16,0 %** | **9,31×** / **14,06×** | **21,4 %** / **21,4 %** | 21,4 % / 21,4 % | 23,2 % / 27,4 % |
| **Layout B** | **Fusion $\alpha = 0{,}25$** | 4,7 % / 5,5 % | 4,28× / 5,00× | **21,4 %** / **21,4 %** | 21,4 % / 21,4 % | 23,8 % / 33,6 % |
| **Layout B** | **Fusion $\alpha = 0{,}50$** | 3,2 % / 3,5 % | 3,17× / 3,43× | 14,3 % / **21,4 %** | 14,3 % / 21,4 % | 32,7 % / 42,8 % |
| **Layout B** | **Fusion $\alpha = 0{,}75$** | 2,6 % / 2,7 % | 2,67× / 2,77× | 14,3 % / **21,4 %** | 21,4 % / 28,6 % | 45,7 % / 48,1 % |
| **Layout B** | **UniRare TempSal ($\alpha = 1$)** | 2,2 % / 2,2 % | 2,39× / 2,41× | **0,0 %** / **0,0 %** | 7,1 % / 7,1 % | 32,7 % / 34,1 % |
| **Layout B** | *UniRare — TranSalNetDense / Res / Unisal* | 2,1–3,0 % / 2,0–3,0 % | 2,47–3,46× / 2,43–3,44× | 0,0–7,1 % / 7,1–14,3 % | 0,0–14,3 % / 7,1–14,3 % | 14,1–43,2 % / 13,2–41,0 % |

- **Rôle décisif du guidage *top-down* sur les deux layouts :** même si la masse brute sur le Layout B paraît faible (**11,2 %** sur GT, **16,0 %** sur rendus) à cause de la taille minuscule de la souris (0,93 %), son **facteur d'enrichissement reste du même ordre que sur le Layout A** (**9,31×** à **14,06×** le hasard, contre **8,82×** à **11,39×** sur le clavier). CLIPSeg repère donc bien un signal sur la souris, mais trop faible face aux nombreux distracteurs pour placer le pic global dans la boîte dans plus de **3 vues sur 14** (21,4 %, contre 13/16 = 81,2 % sur le Layout A).
- **Insuffisance du *bottom-up* pur (UniRare) :** sans connaissance du prompt, aucun des quatre modèles UniRare ne localise la cible de manière fiable — le taux *Max-in-box* strict plafonne à **6,2 %–12,5 %** sur le Layout A et tombe à **0 %–14,3 %** sur le Layout B (`0 %` pour le modèle de fusion `TempSal`), bien que la souris bénéficie d'un léger contraste local (`Cov@0.5` jusqu'à 43,2 % pour `TranSalNetDense`).
- **Compromis de la fusion $S_\alpha$ :** une pondération modérée ($\alpha \in [0{,}25 ; 0{,}50]$) conserve le taux *Max-in-box* du guidage *top-down* sur les deux layouts tout en améliorant la couverture cible (`Cov@0.5` passe de 33,3 % à 39,8 % sur Layout A GT, et de 23,2 % à 32,7 % sur Layout B GT à $\alpha = 0{,}50$). Sur le Layout B, lorsque le signal *top-down* est fragile, un poids *bottom-up* jusqu'à $\alpha = 0{,}75$ n'effondre même pas le pic cible (contrairement au Layout A où `Max-in-box` chute dès $\alpha = 0{,}75$).

---

#### Résultats TA — Comportement en l'absence de cible (vues hors-champ et scènes TA dédiées)

L'évaluation porte à la fois sur les **vues sans cible visible** des séquences TP et sur les **deux séquences TA dédiées** (73 vues TA au total) :

| Scène | Type TA | Condition | Vues TA | Entropie $H$ méd. (bits) | $H_{\text{norm}}$ méd. | Dist. au centre | Disp. radiale (px) | Hotspot `#1` | Wilcoxon $\Delta H_{\text{norm}}$ (R − GT) | $|\Delta H_{\text{norm}}|$ R vs Noise Floor (*p*) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | Vues hors-champ | `gt` / `renders` (`NF`) | 10 | 2,25 / 2,21 (2,22) | **0,313** / **0,309** (0,309) | 0,331 / 0,259 | 65,1 / 55,6 | **49,5 %** / **51,0 %** | $+0{,}0072$ ($p = 0{,}922$) | 0,0242 vs 0,0145 ($p = 0{,}106$) |
| **Layout A — TA** | Scène TA dédiée | `gt` / `renders` (`NF`) | 25 | 2,20 / 2,15 (2,23) | **0,307** / **0,299** (0,311) | 0,358 / 0,349 | 74,1 / 76,7 | **49,5 %** / **48,9 %** | $-0{,}0054$ ($p = 0{,}771$) | 0,0296 vs 0,0116 (**$p = 0{,}0003$**) |
| **Layout B — TP** | Vues hors-champ | `gt` / `renders` (`NF`) | 12 | 2,32 / 2,35 (2,32) | **0,323** / **0,328** (0,324) | 0,400 / 0,387 | 84,6 / 82,1 | **46,9 %** / **46,4 %** | $+0{,}0039$ ($p = 0{,}470$) | 0,0122 vs 0,0089 ($p = 0{,}129$) |
| **Layout B — TA** | Scène TA dédiée | `gt` / `renders` (`NF`) | 26 | 2,33 / 2,61 (2,35) | **0,324** / **0,364** (0,328) | 0,304 / 0,319 | 67,4 / 75,2 | **48,7 %** / **42,9 %** | $+0{,}0109$ ($p = 0{,}075$) | 0,0189 vs 0,0085 (**$p = 0{,}0007$**) |

- **Verrouillage persistant sur des faux positifs :** dans toutes les conditions TA — y compris les deux séquences dédiées sans cible — ScanDDM ne bascule jamais vers une exploration uniforme. L'entropie reste basse ($H_{\text{norm}} \in [0{,}30 ; 0{,}36]$, soit moins de 37 % du maximum théorique) et **43 % à 51 % des fixations** se concentrent sur une seule cellule de la grille.
- **Cohérence entre vues hors-champ et scènes TA dédiées :** les métriques mesurées sur les vues sans cible des scènes TP reproduisent fidèlement celles des scènes TA dédiées correspondantes. Le Layout B encombré affiche une entropie légèrement plus élevée ($H_{\text{norm}} \approx 0{,}32\text{--}0{,}36$ contre $\approx 0{,}30\text{--}0{,}31$ sur le Layout A) et un hotspot principal un peu moins dominant, car les nombreux objets sur la table créent plusieurs faux positifs concurrents.
- **Absence de biais directionnel, mais dispersion réelle liée aux cartes $V_{TD}$ :** aucune scène TA ne montre de décalage systématique de l'entropie entre photos et rendus ($p \ge 0{,}075$). En revanche, sur les deux grandes scènes TA dédiées ($n = 25$ et $n = 26$), l'amplitude absolue $|\Delta H_{\text{norm}}|$ entre rendus et photos dépasse significativement la variabilité interne du *Noise Floor* ($p = 0{,}0003$ sur Layout A ; $p = 0{,}0007$ sur Layout B), et s'explique directement par la dégradation ponctuelle des cartes $V_{TD}$ (corrélation de Spearman négative significative entre `CC(V_TD)` et $|\Delta H_{\text{norm}}|$ : $\rho = -0{,}485$, $p = 0{,}014$ sur Layout A TA ; $\rho = -0{,}508$, $p = 0{,}008$ sur Layout B TA).

#### Synthèse pour la question 1

Sur l'ensemble des 30 vues TP des deux layouts, ScanDDM atteint **`TFP@10` = 52,7 %** (`AUC = 0,505`) sur photographies et **59,3 %** (`AUC = 0,563`) sur rendus 3DGS, mais cette moyenne masque un **contraste majeur dicté par la taille apparente de la cible et l'encombrement de la scène**. Lorsque la cible reste visuellement lisible (**Layout A**, clavier couvrant en moyenne 10,0 % de l'image), **ScanDDM la localise efficacement et rapidement** (**76,8 %** sur GT, **75,2 %** sur rendus, 100 % sur toutes les vues où la cible dépasse 2,9 %). En revanche, face à une **petite cible dans un environnement encombré** (**Layout B**, souris couvrant 0,93 % parmi une vingtaine d'objets), le taux de réussite tombe à **25,3 %** sur photos (**41,0 %** sur rendus). Dans les deux agencements, **UniRare seul ne permet pas de localiser la cible** (`Max-in-box` $\le 14{,}3\,\%$), confirmant le rôle indispensable du guidage *top-down*, tandis qu'une fusion modérée ($\alpha \in [0{,}25 ; 0{,}50]$) conserve la localisation tout en stabilisant les cartes. En l'absence de cible (73 vues TA), ScanDDM reste verrouillé sur quelques distracteurs (~43 % à 51 % des fixations sur un seul hotspot). Les limites fondamentales de localisation proviennent donc avant tout du module **CLIPSeg** (cibles trop petites, distracteurs sémantiques et faux positifs en TA).

---

### 5.2. Est-ce que l'algorithme agit de la même manière entre les images (GT) et les rendus (R) ?

Pour répondre à cette seconde question de manière symétrique entre **UniRare** et **ScanDDM** sur les **103 paires de vues `(GT, Rendu)`**, nous croisons quatre niveaux d'analyse : (1) la qualité physique des rendus 3DGS (`PSNR`, `SSIM`), (2) la fidélité des cartes d'attention (`CC`, `SIM`, `KL`) pour les quatre architectures UniRare, ScanDDM et la fusion $S_\alpha$, (3) la similarité comportementale directe des trajectoires ScanDDM comparée au **plancher de bruit** (*Noise Floor*), et (4) les corrélations entre qualité de reconstruction et divergences algorithmiques.

#### 1. Qualité physique des rendus 3DGS et cohérence des cartes d'attention

Les quatre scènes bénéficient d'une reconstruction 3DGS globalement très fidèle, avec un PSNR médian compris entre **30,80 dB** et **32,42 dB** et un SSIM médian entre **0,947** et **0,954** (légèrement plus bas sur le Layout B TP en raison de sa densité d'objets) :

| Scène (vues) | Qualité 3DGS : `PSNR` méd. / `SSIM` méd. | ScanDDM $V_{TD}$ ($\alpha = 0$) : `CC` méd. (`min`, `< 0,75`) | `KL` méd. (`max`) | Fusion ($\alpha = 0{,}50$) : `CC` méd. (`min`) | UniRare `TempSal` ($\alpha = 1$) : `CC` méd. (`min`) | `SIM` méd. ($\alpha = 1$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** (26) | **32,42 dB** / **0,953** | 0,969 (0,171 ; 5 vues) | 0,076 (2,75) | **0,986** (0,869) | **0,995** (0,987) | 0,963 |
| **Layout A — TA** (25) | **32,07 dB** / **0,953** | 0,870 (−0,028 ; 5 vues) | 0,241 (17,96) | **0,971** (0,799) | **0,994** (0,972) | 0,961 |
| **Layout B — TP** (26) | **30,80 dB** / **0,947** | 0,964 (0,106 ; 6 vues) | 0,111 (10,61) | **0,985** (0,830) | **0,996** (0,961) | 0,967 |
| **Layout B — TA** (26) | **32,28 dB** / **0,954** | 0,959 (−0,032 ; 3 vues) | 0,098 (5,95) | **0,985** (0,825) | **0,994** (0,944) | 0,967 |

##### Comparaison des quatre architectures UniRare (*bottom-up*)

Sur l'ensemble des quatre scènes (103 paires GT/Rendu), les quatre modèles hôtes UniRare (`saliency_Itti`) affichent une invariance remarquable face aux rendus 3DGS, avec une hiérarchie parfaitement stable d'une scène à l'autre :

| Modèle UniRare (`saliency_Itti`) | `CC` médian (plage sur 4 scènes) | `CC` moyen global | `CC` min observé | `SIM` médian (plage) | `KL` médian (plage) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TempSal** *(référence fusion)* | **0,994 – 0,995** | **0,992** | 0,944 | **0,961 – 0,967** | **0,006 – 0,010** |
| **TranSalNetRes** | **0,993 – 0,994** | **0,991** | 0,926 | **0,960 – 0,966** | **0,006 – 0,009** |
| **TranSalNetDense** | **0,991 – 0,992** | **0,988** | 0,870 | **0,959 – 0,961** | **0,006 – 0,008** |
| **UNISAL** | 0,987 – 0,989 | 0,984 | 0,818 | 0,946 – 0,955 | 0,011 – 0,014 |

Ces mesures confirment quantitativement sur les deux layouts le constat de la section 2.3 : **TempSal**, **TranSalNetRes** et **TranSalNetDense** sont quasi insensibles au passage photo $\rightarrow$ rendu 3DGS, tandis qu'**UNISAL** reste bon mais systématiquement légèrement en retrait (corrélation plus basse, dispersion plus élevée et divergence `KL` environ deux fois plus forte).

##### Sensibilité conditionnelle de ScanDDM ($V_{TD}$) et effet stabilisateur de la fusion

- **Contraste selon la lisibilité de la cible :** sur le Layout A, `CC(V_TD)` passe de **0,997** sur les 16 vues où le clavier est visible à **0,916** sur les 10 vues hors-champ et **0,870** sur la scène TA dédiée. Sur le Layout B (où la souris est minuscule et difficile à distinguer des distracteurs), le schéma s'inverse : ce sont les **14 vues TP** qui présentent la plus forte instabilité (`CC(V_TD)` médian = **0,943**, dont 5 vues sous 0,75 et un minimum à 0,106), tandis que les vues TA restent autour de **0,959–0,976**. En d'autres termes, CLIPSeg devient sensible aux subtilités du rendu 3DGS **dès que son signal sémantique est ambigu** — soit parce que la cible est absente, soit parce qu'elle est trop petite dans une scène encombrée.
- **Régularisation par la fusion $S_\alpha$ :** alors que $V_{TD}$ seul compte 19 vues sur 103 sous le seuil `CC < 0,75` (avec des valeurs négatives jusqu'à $-0{,}032$ et des `KL` jusqu'à 17,96), **la fusion équilibrée ($\alpha = 0{,}50$) élimine totalement les décrochages sévères** : **0 vue sur 103** ne descend sous `0,75` (`CC` minimal compris entre **0,799** et **0,869**, `KL` médian $\le 0{,}020$).

#### 2. Similarité comportementale directe des trajectoires ScanDDM face au *Noise Floor*

Pour vérifier si les écarts sur $V_{TD}$ modifient concrètement les trajectoires oculaires au-delà de la variabilité aléatoire interne de ScanDDM, nous comparons pour chaque vue la densité spatiale des fixations entre **`GT vs Rendus`** et celle entre deux tirages sur les mêmes photographies (**`GT vs Noise Floor`**) :

| Scène | Sous-ensemble (vues) | Corrélation densité `FixGrid CC` (`Rendu` / `NF`, *p*) | Recouvrement `FixGrid SIM` (`Rendu` / `NF`, *p*) | Accord `Hotspot #1` (`Rendu` / `NF`) | Décalage centroïde méd. (`Rendu` / `NF`, *p*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | **Vues TP** (16) | **0,995** / 0,997 ($p = 0{,}051$) | **0,949** / 0,961 ($p = 0{,}034$) | 62,5 % / 81,2 % | **4,8 px** / 3,0 px ($p = 0{,}051$) |
| **Layout A — TP** | **Vues TA** (10) | 0,966 / 0,998 ($p = 0{,}010$) | 0,860 / 0,962 ($p = 0{,}010$) | 50,0 % / 100,0 % | 17,1 px / 1,8 px ($p = 0{,}020$) |
| **Layout A — TA** | **Scène TA** (25) | 0,917 / 0,999 ($p < 0{,}001$) | 0,788 / 0,976 ($p < 0{,}001$) | 36,0 % / 92,0 % | **25,8 px** / 1,9 px ($p < 0{,}001$) |
| **Layout B — TP** | **Vues TP** (14) | 0,925 / 0,998 ($p = 0{,}001$) | 0,793 / 0,960 ($p < 0{,}001$) | 50,0 % / 85,7 % | **36,5 px** / 2,1 px ($p = 0{,}001$) |
| **Layout B — TP** | **Vues TA** (12) | 0,993 / 0,998 ($p = 0{,}002$) | 0,934 / 0,966 ($p = 0{,}001$) | 66,7 % / 91,7 % | 6,1 px / 2,0 px ($p < 0{,}001$) |
| **Layout B — TA** | **Scène TA** (26) | 0,978 / 0,999 ($p < 0{,}001$) | 0,884 / 0,974 ($p < 0{,}001$) | 61,5 % / 88,5 % | 10,8 px / 2,4 px ($p < 0{,}001$) |

Ce contrôle par le *Noise Floor* apporte une nuance essentielle :

- **Forte ressemblance globale, mais écart réel supérieur au bruit stochastique :** dans l'absolu, les cartes de densité de fixations restent très corrélées entre photos et rendus (`FixGrid CC` médian de **0,917 à 0,995**). Toutefois, comme le plancher de bruit interne est extrêmement reproductible (`FixGrid CC` de **0,997 à 0,999**, décalage centroïde de seulement **1,8 à 3,0 px** et accord sur le hotspot principal de **81 % à 100 %**), le rendu 3DGS introduit un écart **statistiquement détectable** dans presque tous les sous-ensembles ($p \le 0{,}010$).
- **Les deux régimes extrêmes :** sur les **vues TP lisibles du Layout A** (clavier bien visible), l'effet du 3DGS devient marginal et frôle la non-significativité par rapport au bruit interne (`FixGrid CC = 0,995` vs `0,997`, décalage médian de **4,8 px** vs **3,0 px**, $p = 0{,}051$). À l'inverse, l'écart comportemental devient marqué dans les régimes d'incertitude de CLIPSeg : **25,8 px** de décalage médian et **36 %** d'accord hotspot sur `Layout A — TA`, et **36,5 px** de décalage médian sur les **vues TP du Layout B** (où la souris minuscule bascule entre détection et distraction selon le rendu, expliquant le saut de `TFP@10` de 25,3 % à 41,0 %).

#### 3. Lien entre qualité de reconstruction 3DGS (`PSNR` / `SSIM`) et divergences algorithmiques

L'analyse des corrélations de Spearman vue par vue révèle une **dissociation très nette entre les deux paradigmes** :

| Scène | `PSNR` vs `CC(UniRare)` | `SSIM` vs `CC(UniRare)` | `PSNR` vs `CC(V_TD)` | `PSNR` vs `FixGrid CC` | `PSNR` vs $|\Delta \text{AUC}|$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Layout A — TP** | **$\rho = +0{,}528$** ($p = 0{,}006$) | **$\rho = +0{,}427$** ($p = 0{,}030$) | $+0{,}142$ ($p = 0{,}489$) | $+0{,}220$ ($p = 0{,}281$) | $-0{,}159$ ($p = 0{,}556$) |
| **Layout A — TA** | **$\rho = +0{,}670$** ($p = 0{,}0002$) | **$\rho = +0{,}602$** ($p = 0{,}001$) | $+0{,}135$ ($p = 0{,}521$) | $+0{,}324$ ($p = 0{,}114$) | — |
| **Layout B — TP** | **$\rho = +0{,}688$** ($p = 0{,}0001$) | **$\rho = +0{,}795$** ($p < 10^{-5}$) | $-0{,}358$ ($p = 0{,}073$) | $-0{,}121$ ($p = 0{,}555$) | $-0{,}263$ ($p = 0{,}364$) |
| **Layout B — TA** | **$\rho = +0{,}566$** ($p = 0{,}003$) | $+0{,}351$ ($p = 0{,}079$) | $-0{,}168$ ($p = 0{,}412$) | $-0{,}032$ ($p = 0{,}878$) | — |

- **UniRare (*bottom-up*) suit directement la fidélité photométrique globale :** sur les **quatre scènes sans exception**, plus le `PSNR` (et dans trois scènes sur quatre le `SSIM`) du rendu 3DGS est élevé, plus la carte UniRare se rapproche de celle de la photographie originale ($\rho \in [+0{,}528 ; +0{,}688]$, $p \le 0{,}006$ pour le PSNR ; jusqu'à $\rho = +0{,}795$ pour le SSIM sur Layout B TP). Les petits écarts résiduels d'UniRare s'expliquent donc directement par le niveau global de flou ou d'artefacts visuels de chaque vue.
- **ScanDDM (*top-down*) est décorrélé du PSNR/SSIM global :** aucune corrélation monotone significative n'apparaît entre `PSNR`/`SSIM` et `CC(V_TD)`, `FixGrid CC` ou $|\Delta \text{AUC}|$ ($p > 0{,}07$ partout). Une vue très bien reconstruite en moyenne (PSNR > 32 dB) peut malgré tout provoquer un basculement sémantique local de CLIPSeg si une petite zone critique (la souris ou un distracteur ambigu) subit un léger lissage de texture.

#### Synthèse pour la question 2

Globalement, **les modèles se comportent de manière très cohérente entre photographies originales et rendus 3DGS, mais avec une sensibilité nettement différente selon l'approche** :

1. **UniRare (*bottom-up*)** est quasi invariant au passage au 3DGS sur les deux agencements (`CC` médian de **0,991 à 0,995** pour TempSal et TranSalNet, légèrement moindre pour UNISAL à **0,987–0,989**), et ses faibles écarts résiduels suivent directement la qualité globale `PSNR`/`SSIM` de la reconstruction.
2. **ScanDDM (*top-down*)** reste très fidèle lorsque la cible est bien visible (**Layout A TP** : aucune baisse significative de `TFP@10` ou d'`AUC`, décalage médian de 4,8 px proche du plancher de bruit à 3,0 px), mais la comparaison au *Noise Floor* montre que le rendu 3DGS induit des déplacements réels dès que le signal sémantique de CLIPSeg devient ambigu — en l'absence de cible (**Layout A TA**, décalage de 25,8 px) ou face à une cible minuscule en scène encombrée (**Layout B TP**, décalage de 36,5 px et hausse paradoxale de `TFP@10` de 25,3 % à 41,0 % par atténuation de distracteurs). Ces basculements étant locaux et sémantiques, ils ne sont pas prédits par le `PSNR`/`SSIM` global de l'image.
3. **La fusion pondérée ($S_\alpha$, $\alpha \in [0{,}25 ; 0{,}50]$)** combine efficacement les deux comportements : elle élimine les décrochages sévères de $V_{TD}$ (`0/103` vue sous `CC = 0,75` à $\alpha = 0{,}50$) tout en conservant le guidage vers la cible.
