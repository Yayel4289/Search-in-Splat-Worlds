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

## ScanDDM

![Schéma de ScanDDM](/assets/scanddm.png)
