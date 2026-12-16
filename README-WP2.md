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
- **Évaluation par annotations LabelMe :** le pipeline exploite les mêmes fichiers JSON LabelMe que pour UniRare. Sur les scènes `TP`, chaque vue contenant une boîte `keyboard` est évaluée en **TP** (métriques *scanpaths* $TFP(k)$, $TFP\text{-}AUC$, fixations/temps sur essais réussis, et métriques cartes $\text{Mass}_{\text{box}}$, enrichissement, *Max-in-box*), tandis que les vues dont la liste `shapes` est vide sont basculées automatiquement vers l'analyse **TA** (entropie spatiale sur grille $16 \times 9$, biais central et *hotspots* attracteurs). Sur les scènes `TA` dédiées, le chargement des boîtes `TP` est désactivé afin d'évaluer 100 % des vues en TA.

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

Afin de conclure cette partie du projet, nous répondons aux deux questions de recherche posées au début de ce chapitre, en confrontant le comportement des modèles sur photographies réelles (*Ground Truth*) et sur rendus 3D Gaussian Splatting (3DGS).

### 5.1. Est-ce que l'algorithme trouve la cible ?

Pour répondre à cette première question, nous évaluons la capacité de localisation de la cible recherchée (un **clavier**) selon trois approches complémentaires : la recherche guidée *top-down* par trajectoires simulées (**ScanDDM**), la saillance purement visuelle *bottom-up* (**UniRare**), et la **fusion pondérée** $S_\alpha$ combinant ces deux sources d'information.

#### Protocole expérimental et définition des métriques

##### 1. Dispositif expérimental commun

L'évaluation repose sur deux agencements distincts de la scène (*layouts*) comportant chacun environ vingt-cinq vues de test (26 vues pour le premier agencement, en résolution portrait $457 \times 838$ pixels). Le premier agencement reste épuré (environ 6 objets), tandis que le second est nettement plus encombré (une vingtaine d'objets), afin de tester également la robustesse des algorithmes en présence de nombreux distracteurs.

Les photographies originales (*Ground Truth*, GT) et les rendus 3DGS sont soumis à un protocole strictement symétrique : pour chaque vue, ScanDDM simule **$N = 50$ observateurs virtuels** avec une graine aléatoire fixe identique entre les deux conditions. Un second tirage indépendant sur les photographies originales (*Noise Floor*) permet d'estimer la variabilité stochastique intrinsèque du modèle — c'est-à-dire la part d'aléatoire propre au processus de diffusion, par opposition à un comportement déterministe.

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

- **Localisation sur les cartes de saillance (UniRare, $V_{TD}$ et fusion $S_\alpha$) :** les cartes continues issues d'UniRare ($S_{BU}$), du prior *top-down* de ScanDDM ($V_{TD}$) et de leur fusion pondérée $S_\alpha = (1-\alpha)\tilde{V}_{TD} + \alpha\tilde{S}_{BU}$ ($\alpha \in \{0 ; 0{,}25 ; 0{,}50 ; 0{,}75 ; 1\}$) sont évaluées sur la boîte stricte $B$ (et vérifiées avec $+15$ pixels) selon trois critères cohérents avec ceux de la section 2.3 :
  - **Part de masse dans la boîte (*Target mass*, $\text{Mass}_{\text{box}}$) :** fraction de l'énergie totale de la carte concentrée sur la cible,
    $$\text{Mass}_{\text{box}} = \frac{\sum_{(x,y) \in B} S(x,y)}{\sum_{\text{tous } (x,y)} S(x,y)}$$
  - **Facteur d'enrichissement par rapport au hasard :** rapport $\text{Mass}_{\text{box}} / \text{Aire}_{\text{box}}$, où $\text{Aire}_{\text{box}}$ (*Box area fraction*) est la fraction de surface occupée par la boîte. Une valeur de $1\times$ correspond à une carte uniforme (niveau de chance) ; ce ratio permet de comparer équitablement des cibles de tailles très différentes.
  - **Pic maximal dans la boîte (*Max-in-box* / *Peak hit*) :** indicateur binaire vérifiant si le maximum global $\arg\max_{(x,y)} S(x,y)$ tombe à l'intérieur de la boîte cible, moyenné sur l'ensemble des vues TP.

##### 3. Vues sans cible visible (*Target Absent*, TA)

En l'absence de cible, la notion de *Target Hit* n'a plus lieu d'être : on évalue alors comment l'algorithme explore la scène et quelles régions attirent son attention.

- **Entropie spatiale des fixations :** l'ensemble des fixations simulées (dans la limite des $K_{\max} = 10$ premières fixations) est projeté sur une grille spatiale fixe de **$16 \times 9$ cellules** ($M = 144$ cellules, choisie pour correspondre au ratio portrait $457 \times 838$ et obtenir des cellules quasi carrées). En notant $p_c$ la proportion de fixations tombant dans la cellule $c$, l'entropie de Shannon (en bits) et sa version normalisée dans $[0, 1]$ s'écrivent :
  $$H = -\sum_{c=1}^{M} p_c \log_2(p_c), \qquad H_{\text{norm}} = \frac{H}{\log_2(M)} \quad (\text{avec } \log_2(144) \approx 7{,}17\text{ bits})$$
  Une entropie **faible** révèle un verrouillage sur un petit nombre de faux positifs, tandis qu'une entropie **élevée** traduit une exploration large et dispersée de la scène.
- **Biais central et zones attractrices (distracteurs) :** l'entropie est complétée par la distance moyenne au centre (normalisée par la demi-diagonale), la dispersion radiale (en pixels) et la part de fixations concentrée sur la cellule dominante (**hotspot principal**). La superposition visuelle des principaux hotspots entre photographies originales et rendus 3DGS permet enfin d'identifier les distracteurs visuels (objets sémantiquement proches ou artefacts de reconstruction 3DGS) qui piègent le modèle en l'absence de cible.

---

#### Résultats sur le premier agencement (Layout A — scène épurée)

Sur les **26 vues de test** du premier agencement, **16 vues** présentent le clavier de manière visible (la boîte englobante couvre en moyenne **10,0 %** de l'image, avec une médiane de **6,8 %**, allant de **0,7 %** à **30,2 %**) et **10 vues** ne contiennent pas de cible visible (objet hors champ ou masqué).

##### 1. Trajectoires simulées (ScanDDM — vues TP)

| Condition | Réussite à 1 fixation (`TFP@1`) | Réussite en $\le 10$ fixations (`TFP@10`) | Aire normalisée (`TFP-AUC`) | Fixations avant cible (moy. / méd.) | Temps avant cible (moy. / méd.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Photographies originales (GT)** | 28,0 % | **76,8 %** | **0,738** | 1,67 / 2,0 | 0,347 s / 0,258 s |
| **Rendus 3DGS** | 27,8 % | **75,2 %** | **0,723** | 1,67 / 2,0 | 0,358 s / 0,265 s |
| **Plancher de bruit (GT, 2e tirage)** | 28,1 % | **76,6 %** | **0,735** | 1,68 / 2,0 | 0,370 s / 0,260 s |

- **Une détection rapide sur la majorité des vues :** dès la première fixation, un peu plus d'un quart des trajectoires touchent déjà le clavier (notamment sur les 3 vues en gros plan où l'objet est centré, qui atteignent 100 % dès $k = 1$). Dès la deuxième fixation, la probabilité de détection bondit à **75,5 %** sur photographies et **74,1 %** sur rendus, pour plafonner à **76,8 %** (GT) et **75,2 %** (rendus) au bout de 10 fixations. Lorsque la cible est trouvée, elle l'est en moyenne en **1,67 fixation** (médiane de 2 fixations, soit environ **0,26 s**).
- **Un comportement fortement binaire gouverné par la taille de la cible :** sur photographies originales, l'algorithme localise la cible dans **13 vues sur 16** (~81,3 %) : **12 vues** (où le clavier occupe au moins **2,9 %** de l'image) atteignent **100 %** de réussite, **1 vue** intermédiaire (cible à **1,9 %**) obtient une détection partielle (**28 %** sur GT, **26 %** sur rendus), et **3 vues** échouent totalement (**0 %**). Ces trois échecs complets correspondent systématiquement aux cibles les plus petites ou prises sous un angle rasant (entre **0,7 %** et **1,3 %** de la surface de l'image), traduisant une limite intrinsèque du prior visuel CLIPSeg plutôt qu'un défaut du rendu.
- **Stabilité entre photographies et rendus 3DGS :** les tests appariés de Wilcoxon vue par vue ne révèlent aucune dégradation globale statistiquement significative entre photographies et rendus, ni sur l'aire normalisée ($\Delta$ médian $= 0{,}000$, $p = 0{,}496$), ni sur le taux de réussite final ($\Delta$ médian $= 0{,}000$, $p = 0{,}180$). Le léger recul moyen sur rendus (−1,5 point de pourcentage sur `TFP@10`) provient presque entièrement d'une seule vue (cible couvrant 4,6 % de l'image) dont le taux de détection passe de **100 % à 78 %**.
- **Robustesse au choix de la marge :** en faisant varier la tolérance fovéale de **5 à 30 pixels**, l'aire normalisée évolue régulièrement de **0,725 à 0,764** sur photographies et de **0,711 à 0,752** sur rendus (avec un écart Rendu − GT constant entre $-0{,}012$ et $-0{,}017$), confirmant que le choix de 15 pixels n'introduit pas de biais artificiel.

##### 2. Cartes de saillance (UniRare, prior *top-down* et fusion $S_\alpha$)

Pour une boîte cible occupant en moyenne **10,0 %** de l'image (niveau attendu au hasard), la comparaison des cartes montre le rôle déterminant du guidage sémantique :

| Modèle / Pondération | Masse dans la boîte (`GT` / `Rendus`) | Enrichissement vs hasard (`GT` / `Rendus`) | Pic maximal dans la boîte (`GT` / `Rendus`) |
| :--- | :---: | :---: | :---: |
| **Prior *top-down* seul (ScanDDM, $\alpha = 0$)** | **71,7 %** / **69,1 %** | 11,4× / 8,8× | **81,2 %** (13/16) / **68,8 %** (11/16) |
| **Fusion dominante *top-down* ($\alpha = 0{,}25$)** | 37,9 % / 36,8 % | 4,6× / 3,9× | **81,2 %** / **68,8 %** |
| **Fusion équilibrée ($\alpha = 0{,}50$)** | 26,0 % / 25,5 % | 2,9× / 2,6× | **75,0 %** (81,2 % avec marge) / **68,8 %** |
| **Fusion dominante *bottom-up* ($\alpha = 0{,}75$)** | 19,5 % / 19,3 % | 2,0× / 1,9× | 31,2 % / 25,0 % |
| **Saillance *bottom-up* seule (UniRare, $\alpha = 1$)** | 15,3 % / 15,2 % | 1,6× / 1,5× | **12,5 %** (2/16) / **12,5 %** (2/16) |

- **Efficacité du guidage *top-down* :** le prior $V_{TD}$ seul concentre en moyenne **71,7 %** de sa masse sur la cible (médiane à **93,5 %**, soit plus de 11 fois le hasard) et place son pic maximal dans la boîte dans **13 vues sur 16** sur photographies (**11 sur 16** sur rendus, les deux bascules correspondant à la vue partiellement dégradée et à la cible la plus minuscule de 0,7 %).
- **Insuffisance du *bottom-up* pur :** sans information sur l'objet recherché, les quatre variantes d'UniRare testées (TempSal, TranSalNetDense, TranSalNetRes et Unisal) ne concentrent que **13,8 % à 17,4 %** de leur masse sur le clavier et n'y placent leur pic maximal que dans **1 à 2 vues sur 16** (6,2 % à 12,5 %). En contrepartie, leurs cartes restent pratiquement invariantes entre photographies et rendus (corrélation médiane de **0,995**).
- **Intérêt d'une fusion modérée :** jusqu'à $\alpha = 0{,}50$, la fusion préserve l'essentiel de la localisation du pic cible tout en profitant de la stabilité d'UniRare ; au-delà ($\alpha = 0{,}75$), le signal *bottom-up* dilue la cible et fait chuter la localisation.

##### 3. Comportement en l'absence de cible (vues TA)

Sur les **10 vues où le clavier est absent du champ**, ScanDDM ne bascule pas vers une exploration uniforme de la scène :

| Condition | Entropie médiane (bits) | Entropie normalisée médiane ($H_{\text{norm}}$) | Distance moyenne au centre | Dispersion radiale moyenne | Part du hotspot principal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Photographies originales (GT)** | 2,25 | **0,313** | 0,331 | 65,1 px | **49,5 %** |
| **Rendus 3DGS** | 2,21 | **0,309** | 0,259 | 55,6 px | **51,0 %** |
| **Plancher de bruit (GT, 2e tirage)** | 2,22 | **0,309** | 0,332 | 66,4 px | **48,2 %** |

- **Focalisation sur des faux positifs :** l'entropie reste faible (~31 % de l'entropie maximale) et **environ la moitié des fixations** se concentrent sur une seule cellule de la grille (**49,5 %** sur GT, **51,0 %** sur rendus). Sans cible réelle, CLIPSeg active malgré tout quelques zones distractrices sur lesquelles le modèle de diffusion se verrouille.
- **Sensibilité accrue de CLIPSeg sans cible :** aucun biais directionnel significatif n'apparaît entre rendus et photographies ($\Delta H_{\text{norm}}$ médian $= +0{,}0072$, Wilcoxon $p = 0{,}922$), et l'écart absolu médian (**0,0242**) reste statistiquement proche du plancher de bruit (**0,0145**, $p = 0{,}106$). Néanmoins, la corrélation médiane entre cartes $V_{TD}$ sur photographies et sur rendus chute de **0,997** sur les vues avec cible à **0,916** sur les vues sans cible, et les fixations sur rendus apparaissent légèrement plus resserrées vers le centre.

#### Résultats sur le second agencement (Layout B — scène encombrée) et scènes TA dédiées

> *[À compléter après exécution du second agencement (~20 objets) et des deux séquences dédiées sans cible : taux `TFP@10` et `TFP-AUC` (GT vs Rendus), masse et taux `Max-in-box` pour ScanDDM/UniRare/Fusion, entropie TA dédiée, et comparaison directe de l'impact des distracteurs entre le premier et le second agencement.]*

#### Synthèse pour la question 1

Sur le premier agencement, **ScanDDM parvient effectivement à localiser la cible dès lors que sa taille apparente reste suffisante** (**76,8 %** de réussite sur photographies et **75,2 %** sur rendus en au plus 10 fixations, avec **100 %** de réussite sur toutes les vues GT où le clavier couvre au moins 2,9 % de l'image), et sans dégradation globale significative liée au rendu 3DGS ($p = 0{,}496$). À l'inverse, **UniRare seul ne permet pas de localiser la cible** (pic maximal sur le clavier dans seulement 12,5 % des vues), confirmant le rôle essentiel du guidage *top-down*, tandis qu'une fusion modérée ($\alpha \in [0{,}25 ; 0{,}50]$) conserve la localisation tout en stabilisant les cartes. Les principales limites observées proviennent intrinsèquement du module **CLIPSeg** — échecs complets sur les très petites cibles rasantes et faux positifs très focalisés en l'absence de cible — bien plus que des artefacts de reconstruction 3DGS.

---

### 5.2. Est-ce que l'algorithme agit de la même manière entre les images (GT) et les rendus (R) ?

Pour répondre à cette seconde question de manière symétrique entre **UniRare** et **ScanDDM**, nous confrontons directement les cartes d'attention (`CC`, `SIM`, `KL`) ainsi que les comportements de recherche appariés vue par vue entre photographies réelles (GT) et rendus 3DGS (R), en prenant le **plancher de bruit** (*Noise Floor*) comme référence de variabilité interne.

#### 1. Cohérence des cartes d'attention (GT vs Rendus)

- **UniRare (*bottom-up*) — invariance quasi totale :** sur les quatre architectures évaluées, les cartes de saillance produites sur les rendus 3DGS restent très proches de celles obtenues sur photographies originales. Sur le premier agencement (modèle de référence `TempSal/saliency_Itti`), la corrélation linéaire `CC` atteint une médiane de **0,995** sur l'ensemble des 26 vues (minimum à **0,987**), aussi bien en présence qu'en l'absence de cible. Entre architectures, **TempSal**, **TranSalNetDense** et **TranSalNetRes** offrent une cohérence GT/R supérieure à celle d'**UNISAL**.
- **ScanDDM (*top-down*) — fidélité élevée en TP, plus vulnérable en TA :** sur le premier agencement, la corrélation médiane `CC` entre cartes $V_{TD}$ atteint **0,969** globalement, mais présente un fort contraste selon la visibilité de la cible : elle culmine à **0,997** sur les 16 vues avec cible présente, puis redescend à **0,916** sur les 10 vues sans cible (avec quatre vues sous 0,75 et un minimum à **0,171**). En l'absence d'objet correspondant clairement au prompt, CLIPSeg réagit davantage aux légères variations de texture ou de flou du rendu 3DGS.
- **Fusion pondérée ($S_\alpha$) :** l'introduction d'une composante *bottom-up* ($\alpha \in [0{,}25 ; 0{,}50]$) amortit ces écarts ponctuels de CLIPSeg sur les vues difficiles tout en préservant l'essentiel de la localisation de la cible.

#### 2. Équivalence comportementale sur les trajectoires et comparaison au plancher de bruit

- **En présence de la cible (TP) :** les tests appariés de Wilcoxon entre GT et rendus confirment l'absence de dégradation globale significative sur `TFP-AUC` ($p = 0{,}496$) comme sur `TFP@10` ($p = 0{,}180$), et la dynamique sur essais réussis reste identique (1,67 fixation ; 0,358 s contre 0,347 s, soit un écart inférieur à la variabilité interne du plancher de bruit à 0,370 s). Les écarts se concentrent sur **deux vues seulement** : une vue où `TFP@10` passe de 100 % à 78 % et où le pic $V_{TD}$ sort de la boîte, ainsi que la vue à la cible la plus minuscule (0,7 % de l'image, déjà non détectée en *scanpaths* sur GT) où le pic $V_{TD}$ bascule également hors boîte (expliquant le passage de *Max-in-box* de 81,2 % à 68,8 %).
- **En l'absence de cible (TA) :** le test de Wilcoxon ne révèle aucun biais directionnel sur l'entropie spatiale ($\Delta H_{\text{norm}}$ médian $= +0{,}0072$, $p = 0{,}922$). En valeur absolue, l'écart médian entre rendus et GT (**0,0242**) reste statistiquement proche de la variabilité stochastique interne de ScanDDM mesurée par le plancher de bruit (**0,0145**, $p = 0{,}106$). On observe uniquement un léger recentrage moyen des fixations sur rendus (distance au centre de **0,259** contre **0,331** ; dispersion radiale de **55,6 px** contre **65,1 px**).

#### 3. Extension au second agencement (Layout B) et métriques complémentaires

> *[À compléter après exécution du Layout B et des scènes TA dédiées : tableau consolidé `CC`/`SIM`/`KL` par layout et par modèle UniRare/ScanDDM/Fusion, comparaison de l'écart GT vs Rendus en scène encombrée (~20 objets), et éventuelle corrélation de Spearman avec PSNR/LPIPS ou similarité de trajectoires MultiMatch.]*

#### Synthèse pour la question 2

Globalement, **les algorithmes agissent de manière très similaire sur les photographies originales et sur les rendus 3DGS**. La saillance *bottom-up* d'UniRare est pratiquement insensible à la reconstruction 3DGS (avec un avantage pour TempSal et TranSalNet par rapport à UNISAL). Le guidage *top-down* de ScanDDM reste lui aussi très fidèle lorsque la cible est visible, sans dégradation statistiquement significative des performances de recherche, mais se montre plus sensible aux subtilités du rendu lorsque la cible est absente ou très petite.
