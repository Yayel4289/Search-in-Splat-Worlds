# WP2

## 1. But du module

Le but de ce module est d'évaluer des modèles simulant l'œil humain lors d'une tâche de recherche visuelle d'objet. On prend en compte le prompt (objet demandé), ainsi que les distracteurs présents sur l'image. Les modèles sont exécutés (sans réentraînement) sur deux types d'images : les *Ground Truth* (GT), qui sont les images réelles photographiées, et les *Renders* (R), qui sont les rendus 3DGS.
Pour cela, on va utiliser deux approches d'analyse d'image :

- **Bottom-up :** Implémentée au travers d'UniRare, elle est utilisée pour détecter les éléments saillants de l'image sans prendre en compte le prompt demandé. Par exemple, une couleur vive ou un objet imposant dans l'image sera mis en avant. Le but de ce modèle est de modéliser ce qui attire naturellement le regard (et peut distraire l'observateur) lorsqu'on découvre une image pour la première fois.

![Image de résultat d'UniRare (GT / R)](/Results/Unirare/00000_heatmap.png)

- **Top-down :** Implémentée au travers de ScanDDM, elle est utilisée pour créer une carte a priori guidée par la cible puis les parcours visuels (*scanpaths*), qui représentent la trajectoire de l'œil jusqu'à l'objet demandé.

![Image de résultat de ScanDDM (GT / R)](/Results/ScanDDM/00000_keyboard_gt_vs_render.png)

## 2. UniRare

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

Ce *workflow* sera appliqué sur les GT ainsi que sur les R.

Premièrement, pour chaque image, on la fait passer dans le modèle pré-entraîné choisi (UNISAL, TempSal, TranSalNetDense ou TranSalNetRes). Ces modèles fonctionnent sur le principe d'encodeur CNN et de décodeur de saillance, c'est-à-dire que l'image traverse un empilement de couches convolutionnelles (convolutions + fonctions d'activation + réduction de résolution) avant que le décodeur ne construise la carte de saillance.

Plus on **avance** dans ces couches, plus la **résolution baisse**.

Ainsi, initialement, chaque case (champ récepteur) ne voit que peu de pixels (grande grille et peu de canaux) : on y regarde alors les contours et les couleurs visibles. Ensuite, dans les couches intermédiaires comprenant une zone plus importante, on s'intéressera aux coins ou à des parties d'un objet.

Enfin, dans les couches les plus profondes (petite grille mais nombreux canaux), on a des zones plus grandes de l'image qui peuvent comprendre un objet et son environnement. La localisation est moins précise, mais l'information y est claire : on sait ce qui se trouve dans la zone.

En parallèle, `RarityNetwork` extrait les *feature maps* de certaines couches intermédiaires de l'encodeur (par exemple les couches 3, 4 et 5) et fonctionne en 5 étapes, sans aucun entraînement :

1. Pour chacune des $C_l$ cartes d'activation issues du tenseur de forme $(C_l, H_l, W_l)$ de la couche $l$, on construit un histogramme des valeurs d'activation découpé en intervalles réguliers (classes $i$, par exemple $[0; 0.9[$, $[0.9; 1.8[$, ...), puis on le normalise pour obtenir la probabilité d'apparition $p(i)$ de chaque classe dans la carte.
2. On calcule ensuite le score de rareté (auto-information) de chaque classe $i$ :
   $$R(i) = -\log(p(i))$$
   Une activation fréquente sur une grande partie de l'image ($p(i)$ élevé) obtient un score $R(i)$ proche de $0$, tandis qu'une activation limitée à une petite zone ($p(i)$ faible) obtient un score $R(i)$ élevé.
3. On reconstruit une carte de rareté 2D $M_c$ de taille $H_l \times W_l$ en remplaçant chaque pixel par le score $R(i)$ de la classe à laquelle son activation appartient. Un seuillage permet éventuellement de ne conserver que les activations les plus rares.
4. Pour fusionner les $C_l$ cartes de rareté d'une même couche sans diluer les signaux pertinents dans le bruit, chaque carte $M_c$ est pondérée selon la règle de *Laurent Itti* :
   $$w_c = \bigl(\max(M_c) - \text{mean}(M_c)\bigr)^2$$
   Une carte uniforme ou bruitée reçoit un poids quasi nul, alors qu'une carte présentant un pic localisé très net pèse fortement dans la somme. On obtient ainsi une DLCM (*Deep Layer Conspicuity Map*) par couche sélectionnée.
5. Les DLCM des différentes couches sont ré-échantillonnées vers une résolution commune puis fusionnées entre elles pour former la carte de rareté finale $S_{\text{rarity}}$.

Enfin, UniRare normalise et combine la carte de saillance du décodeur ($S_{\text{sal}}$) avec la carte de rareté ($S_{\text{rarity}}$) via sa fusion interne (`+`, `×`, `-` ou Itti) afin de produire la carte de saillance *bottom-up* finale $S_{BU}$. Dans notre cas, nous avons évalué les méthodes `+`, `×` et Itti, mais pour ce rapport nous allons utiliser la méthode Itti pour fusionner les cartes de saillance et de rareté.

Pour nos expériences, nous avons retenu **TranSalNetDense** comme modèle hôte pour deux raisons complémentaires : son encodeur **DenseNet** réutilise les caractéristiques couche après couche et fournit ainsi des *feature maps* multi-échelles riches à `RarityNetwork`, tandis que ses blocs **Transformer** capturent le contexte global de la scène pour produire une carte initiale $S_{\text{sal}}$ plus fiable dans les scènes encombrées.

### 2.3. Résultats et analyse qualitative

Voici trois exemples représentatifs issus des 25 images de test (à gauche : image *Ground Truth* $I_k$ ; à droite : rendu 3DGS $\hat{I}_k$) :

![Carte de saillance UniRare – vue 00010 (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00010_heatmap.png)

Sur cette première vue, on observe deux zones principales : le petit objet coloré au premier plan ainsi que le détail rouge/orange sur l'objet cylindrique blanc, qui ressortent fortement par contraste visuel. On constate également que la carte de saillance est continue (et non binaire) : des éléments secondaires comme la souris, le bloc du chargeur, le câble à gauche ou une zone du tableau en arrière-plan reçoivent une activation plus faible (bleu à vert).

D'autres résultats sous des angles de vue différents confirment ce comportement :

![Carte de saillance UniRare – vue 00015 (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00015_heatmap.png)

Sous cet angle plus plongeant, le cylindre blanc et l'objet adjacent conservent le pic d'attention le plus élevé, ce qui illustre la cohérence du modèle *bottom-up* malgré le changement de point de vue. Les objets environnants (clavier en bas à gauche, souris et sac sombre au centre) sont détectés avec une intensité intermédiaire.

![Carte de saillance UniRare – vue 00025 (GT à gauche, rendu 3DGS à droite)](/Results/Unirare/00025_heatmap.png)

Sur cette troisième vue, la saillance se concentre nettement sur l'objet contrasté au centre de la table, tandis que la pochette sombre, le chargeur en bas à droite et les pieds de chaises en arrière-plan n'attirent qu'une attention marginale.

**Comparaison GT vs rendus 3DGS :** qualitativement, les cartes de saillance $S_{BU}$ générées sur les photos réelles et sur les rendus 3DGS sont très proches. Les pics principaux au premier plan sont fidèlement préservés, ce qui indique que le rendu 3DGS conserve bien les contrastes et indices visuels dominants. Les rares écarts visibles restent faibles et se localisent principalement dans les zones périphériques ou d'arrière-plan (par exemple en haut à gauche sur les vues `00010`, `00015` et `00025`), où la reconstruction 3DGS présente un léger flou ou de petits artefacts.

## 3. Implémentation du pipeline UniRare (notebook Kaggle)

Cette section décrit le notebook `unirare-final.ipynb` utilisé pour exécuter UniRare sur les images du WP2, comparer les cartes de saillance entre les photos réelles et les rendus 3DGS, puis évaluer les cartes par rapport aux annotations disponibles.

> **Périmètre du notebook :** le notebook analysé implémente le pipeline UniRare (*bottom-up*) et l'évaluation par annotations. Le README présente également ScanDDM comme approche *top-down*, mais le code de ce notebook ne contient pas l'implémentation de ScanDDM ni le calcul de scanpaths.

### 3.1. Environnement et dépendances

Le notebook est exécuté dans Kaggle. Il commence par cloner le dépôt UniRare, installer ses dépendances et télécharger les poids pré-entraînés. Il ajoute ensuite le dépôt au chemin Python afin de pouvoir importer les modules du projet.

Les bibliothèques utilisées dans le notebook comprennent notamment :

- **PyTorch** pour charger et exécuter les réseaux ;
- **OpenCV** pour lire et redimensionner les images ;
- **NumPy** pour manipuler les cartes de saillance ;
- **Pandas** pour organiser les résultats et exporter les fichiers CSV ;
- **Matplotlib** pour générer les graphiques de comparaison.

Le notebook ne réentraîne pas les modèles : il charge leurs poids pré-entraînés et effectue l'inférence.

### 3.2. Configuration des données et des expériences

Les principaux paramètres sont regroupés dans la cellule de configuration :

| Paramètre | Rôle |
|---|---|
| `PROJECT_ROOT` | Emplacement du dépôt UniRare cloné dans Kaggle. |
| `WORK` | Dossier principal des résultats (`/kaggle/working/wp2_results`). |
| `MAP_ROOT` | Dossier des cartes générées et enregistrées au format `.npy`. |
| `NORM_ROOT` | Dossier des cartes normalisées. |
| `METRIC_ROOT` | Dossier des métriques et des tableaux CSV. |
| `ANNOTATION_ROOT` | Dossier contenant les annotations JSON. |
| `MODELS` | Modèles évalués : `Unisal`, `TranSalNetDense`, `TranSalNetRes` et `TempSal`. |
| `MAP_KIND` | Type de carte utilisé pour les comparaisons principales : `saliency_Itti`. |
| `LAYERS_INDEX` | Couches sélectionnées pour l'extraction des caractéristiques utilisées par `RarityNetwork` : couches 3, 4 et 5. |
| `RUN_INFERENCE` | Si `True`, lance l'inférence ; si `False`, réutilise les cartes déjà présentes. |

Quatre ensembles d'images sont déclarés : `LayoutA_TP`, `LayoutA_TA`, `LayoutB_TP` et `LayoutB_TA`. Pour chacun, le notebook définit deux côtés :

- `GT` : photographies réelles (*Ground Truth*) ;
- `RENDER` : rendus issus de la reconstruction 3DGS.

Les chemins d'accès sont propres à l'arborescence Kaggle utilisée dans cette expérience. Ils doivent être adaptés si le jeu de données est déplacé ou renommé.

### 3.3. Organisation et identification des images

Plusieurs fonctions utilitaires préparent les données :

- `images_in(folder)` parcourt récursivement un dossier et repère les images PNG, JPG et JPEG ;
- `frame_key(path, root)` construit une clé relative à partir du chemin de l'image ;
- `safe_key(key)` transforme cette clé en nom de fichier compatible avec le système de stockage ;
- `image_index(root)` associe chaque clé à son fichier image ;
- `map_path(dataset, model, side, key, kind)` construit le chemin de sauvegarde d'une carte `.npy`.

L'utilisation d'une clé relative permet d'associer les images et les cartes produites, tout en conservant l'identification du dataset, du modèle et du côté GT/RENDER.

### 3.4. Inférence UniRare et sauvegarde des cartes

La fonction `inference()` parcourt les quatre modèles, les quatre ensembles de données, les deux côtés (GT et RENDER) et les images disponibles.

Pour chaque modèle, le réseau est chargé une seule fois, puis réutilisé pour traiter les images. Pour chaque image :

1. Le modèle hôte produit une carte de saillance `saliency` et les activations intermédiaires `layers`.
2. `RarityNetwork` exploite les activations des couches sélectionnées pour calculer une carte de rareté `rarity`.
3. Le notebook construit plusieurs variantes de fusion :
   - `saliency` : carte du modèle hôte ;
   - `rarity` : carte de rareté ;
   - `saliency_Add` : fusion additive ;
   - `saliency_Prod` : fusion multiplicative ;
   - `saliency_Itti` : fusion selon la méthode d'Itti.
4. Les cartes sont enregistrées au format NumPy `.npy`, dans une arborescence séparant dataset, modèle et côté.

Le paramètre `MAP_KIND = 'saliency_Itti'` indique que les comparaisons GT/RENDER et la normalisation décrites ci-dessous utilisent la carte issue de la fusion Itti. Les autres variantes sont également sauvegardées par l'étape d'inférence.

Les erreurs rencontrées pendant l'inférence sont consignées dans `inference_errors.csv`. Le modèle est supprimé après son utilisation et le cache CUDA est libéré lorsque cela est possible.

### 3.5. Comparaison des cartes GT et RENDER

La fonction `pair_metrics(gt, render)` compare deux cartes correspondant à la même vue, l'une calculée sur la photo réelle et l'autre sur le rendu 3DGS.

Avant le calcul, les deux cartes sont converties en matrices 2D et normalisées par min-max. Si leurs dimensions diffèrent, la carte RENDER est redimensionnée à la taille de la carte GT.

Trois métriques sont calculées :

- **CC (Correlation Coefficient)** : corrélation linéaire entre les valeurs des deux cartes. Une valeur élevée indique que leurs variations spatiales sont similaires.
- **SIM (Similarity)** : somme des minima entre les deux distributions de saillance normalisées en probabilités. Une valeur élevée indique un fort recouvrement des distributions.
- **KL (Kullback–Leibler divergence, GT vers RENDER)** : mesure l'écart entre la distribution GT et la distribution RENDER. Une valeur faible indique des distributions proches. Cette divergence est directionnelle : le notebook calcule `KL_GT_to_RENDER`.

La fonction `evaluate()` parcourt les clés d'images communes aux dossiers GT et RENDER, pour chaque modèle et chaque dataset. Les paires dont une carte est absente ou dont le calcul échoue sont consignées dans `missing_pairs.csv`.

Les résultats sont exportés dans `metrics_per_frame.csv`, dans un CSV par dataset, puis dans `summary_by_dataset_model.csv` avec la moyenne et l'écart-type des métriques. Des graphiques de comparaison sont également générés pour CC, SIM et KL.

### 3.6. Normalisation des cartes

La fonction `minmax()` ramène les valeurs d'une carte dans l'intervalle [0, 1]. Si la carte est constante, elle renvoie une carte nulle afin d'éviter une division par zéro.

La fonction `normalize_all()` applique cette normalisation aux cartes correspondant à `MAP_KIND`, puis les enregistre dans `NORM_ROOT`. Cette étape produit une copie normalisée des cartes ; elle ne remplace pas les cartes originales.

### 3.7. Évaluation à partir des annotations JSON

Le notebook dispose d'une seconde évaluation, qui mesure la position de la saillance par rapport aux régions annotées comme objets cibles.

#### Format des annotations

Les fichiers fournis utilisent le format JSON de type LabelMe. Une annotation est stockée dans la liste `shapes`. Chaque forme contient notamment :

- `label` : classe de l'objet (par exemple `keyboard`) ;
- `points` : coordonnées des sommets du rectangle ;
- `shape_type` : type de forme, ici `rectangle`.

Le fichier contient aussi `imagePath`, `imageWidth` et `imageHeight`. La fonction `annotation_entries()` convertit les sommets en boîte englobante au format `(x_min, y_min, x_max, y_max)`. Le lecteur contient également des branches pour certains formats COCO et dictionnaires personnalisés, mais le jeu d'annotations examiné dans cette expérience est de type LabelMe.

#### Association des annotations aux images

- `find_annotation_files()` recherche récursivement les fichiers JSON sous `ANNOTATION_ROOT`.
- `annotation_dataset(path)` déduit le dataset à partir du chemin et associe les annotations à `LayoutA_TP` ou `LayoutB_TP`.
- `annotation_entries()` extrait le nom de l'image, les coordonnées de la boîte et les dimensions de l'image.

Pour chaque boîte reconnue, le notebook recherche l'image correspondante dans les dossiers GT et RENDER, puis récupère la carte de saillance de chaque modèle lorsqu'elle existe.

#### Métriques par boîte

La fonction `target_scores(saliency, box, source_size)` normalise la carte, adapte les coordonnées de la boîte à la résolution de la carte, puis construit un masque binaire de la région cible.

Elle calcule :

- **Target mass** : somme de la saillance à l'intérieur de la boîte, divisée par la saillance totale de l'image. Une valeur élevée indique qu'une plus grande part de la saillance est située dans la région cible.
- **Target coverage at 0.5** : proportion de pixels de la boîte dont la saillance normalisée est supérieure ou égale à 0,5.
- **Peak hit** : vaut 1 si le pixel de saillance maximale de toute l'image se trouve dans la boîte, et 0 sinon.
- **Box area fraction** : proportion de la surface de l'image couverte par la boîte. Cette valeur est une information descriptive complémentaire.

Les métriques sont calculées séparément pour chaque modèle et pour les côtés GT et RENDER. Le résumé regroupe ensuite les résultats par dataset, modèle et côté, et calcule les moyennes.

#### Images sans annotation et interprétation

Le jeu d'annotations examiné contient **52 fichiers JSON : 30 contiennent au moins un rectangle et 22 ont une liste `shapes` vide**. Un fichier sans boîte ne permet pas de calculer les métriques liées à une cible. Il ne faut donc pas lui attribuer artificiellement une valeur nulle : il doit être comptabilisé séparément et exclu des moyennes des métriques par boîte.

Dans la version corrigée du traitement, les fichiers sans boîte sont enregistrés séparément dans `annotation_no_boxes.csv`, tandis que `annotation_unresolved.csv` est réservé aux problèmes réels (JSON illisible, dataset non identifiable, image non appariée, carte manquante ou erreur de calcul). Les résultats par boîte et leur résumé sont enregistrés dans `annotation_metrics_per_box.csv` et `annotation_summary.csv`.

> Les nombres 30 et 22 décrivent le contenu du lot de 52 JSON inspecté. Ils ne signifient pas que chaque modèle possède 30 observations indépendantes : les lignes du CSV dépendent aussi des cartes disponibles pour chaque modèle et chaque côté.

### 3.8. Ordre d'exécution et fichiers produits

Le point d'entrée du notebook exécute les étapes suivantes :

1. Affichage du nombre d'images GT et RENDER dans chaque dataset.
2. Inférence UniRare si `RUN_INFERENCE=True`.
3. Comparaison des cartes GT/RENDER avec `evaluate()`.
4. Normalisation des cartes avec `normalize_all()`.
5. Évaluation des annotations avec `evaluate_annotations()`.
6. Création d'une archive ZIP avec `zip_outputs()`.

Principaux fichiers produits dans `wp2_results/` :

| Fichier | Contenu |
|---|---|
| `maps/` | Cartes de saillance, de rareté et cartes fusionnées au format `.npy`. |
| `normalized/` | Copies normalisées des cartes sélectionnées. |
| `metrics/metrics_per_frame.csv` | Métriques GT/RENDER par image et par modèle. |
| `metrics/summary_by_dataset_model.csv` | Moyennes et écarts-types par dataset et modèle. |
| `metrics/missing_pairs.csv` | Paires d'images ou cartes manquantes et erreurs de comparaison. |
| `metrics/inference_errors.csv` | Erreurs survenues pendant l'inférence. |
| `metrics/annotation_metrics_per_box.csv` | Métriques calculées pour chaque boîte annotée. |
| `metrics/annotation_summary.csv` | Moyennes des métriques d'annotation par dataset, modèle et côté. |
| `metrics/annotation_no_boxes.csv` | Fichiers JSON dont la liste `shapes` est vide (dans la version corrigée). |
| `metrics/annotation_unresolved.csv` | Problèmes d'analyse ou d'association restant à examiner. |

L'archive `/kaggle/working/wp2_results.zip` regroupe le contenu du dossier de résultats.

### 3.9. Points d'attention pour la reproductibilité

- Vérifier les chemins dans `DATASETS` et `ANNOTATION_ROOT` avant l'exécution.
- Vérifier que les poids pré-entraînés sont disponibles et que les versions des dépendances sont compatibles avec l'environnement Kaggle.
- Utiliser `RUN_INFERENCE=False` uniquement si les cartes attendues existent déjà pour tous les couples dataset/modèle/côté.
- Les comparaisons GT/RENDER ne portent que sur les clés d'images présentes des deux côtés.
- L'association des annotations utilise le nom de l'image (`imagePath`) et le numéro de vue. Les noms doivent donc être cohérents entre annotations, photos et rendus.
- Dans le notebook fourni, les annotations sont associées à `LayoutA_TP` ou `LayoutB_TP`. Les dossiers `TA` ne sont pas inclus dans cette évaluation par annotations.
- Les moyennes d'annotation doivent être lues avec le nombre d'observations `N_boxes` : les cartes manquantes ou les annotations non exploitables peuvent réduire le nombre de mesures disponibles.
- Les métriques d'annotation évaluent la localisation de la saillance par rapport aux boîtes ; elles ne constituent pas une mesure de performance de détection d'objet.

## 4. Synthèse

Le pipeline permet d'étudier deux aspects complémentaires :

1. **La cohérence GT/RENDER** : Les métriques calculées montre que les saillances sont très semblables entre les images réelles et les rendus 3DGS. Au niveau des modèles, on constate que Unisal donne de moins bon résultats que les trois autres modèles.
2. **La localisation de la saillance par rapport aux cibles annotées** : Pour définir que le maximum se trouve dans la box il faut vérifier le *Peak Hit* qui vaut 1 si le pic se trouve vraiment à l'intérieur de la box. Pour définir que la majorité de la saillance se trouve dans la box, il suffit d'analyser la *Target Mass* et de vérifier qu'elle est supérieure à 50%. Il convient cependant de vérifier la place que prend la box sur l'image. En effet, si la box recouvre toute l'image il est normal que la saillance se trouve à l'intérieure de cette dernière.

La première analyse compare des distributions de saillance entre deux représentations d'une même scène. La seconde confronte chaque carte à une région cible annotée. Ces deux analyses sont complémentaires et leurs métriques ne doivent pas être confondues.

## ScanDDM

![Schéma de ScanDDM](/assets/scanddm.png)
