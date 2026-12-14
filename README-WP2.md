# WP2

## 1. But du module

Le but de ce module est d'entraîner des modèles à simuler l'oeil humain pour la reconnaissance d'objet. On prend en compte le prompt (objet demandé), ainsi que les distractions présentent sur l'image. Les modèles sont entraînés sur deux types d'images, les "Ground truth" (GT) images réelles photographiées et les "Renders" (R) qui sont les images rasteurizées de COLMAP.
Pour cela on va utiliser deux analyse d'image :

- **Bottom-up:** Implémenté au travers de Unirare, il est utilisé pour détecter les éléments importants de l'image sans prendre en compte le prompt demandé. C'est-à-dire une couleur vive, un objet imposant dans l'image sera mis en avant. Le but de ce modèle est d'implémenter la distraction quand on découvre une image pour la première fois.

![Image de résultat de Unirare (GT / R)](/Results/Unirare/00000_heatmap.png)

- **Top-down:** Implémenté au travers de ScanDDM, il est utiliser pour créer les chemins de scanner (scanpath), qui représente le chemin de l'oeil jusqu'au prompt demandé.

![Image de résultat de Unirare (GT / R)](/Results/ScanDDM/00000_keyboard_gt_vs_render.png )

## 2. Unirare

![Schéma de Unirare](/assets/unirare.png)

Le schéma ci-dessus représente comment Unirare fonctionne. Pour ce dernier, on va utiliser des modèles pré-entraîner tel que Unisal, TempSal et TranSalNet pour créer la carte de saillance ainsi que les feature maps.

### 2.1. Description

***Pour rappel :***

- **La carte de saillance du modèle (S<sub>sal</sub>)** est  une matrice 2D Numpy (.npy) de taille de l'image étudiée indiquant les valeurs des zones de l'images, une valeur basse indique une zone où l'oeil de l'observateur a peu de chance de se poser. On peut la voir comme une "heatmap" que l'on vient poser au dessus de notre image, comme on peut le voir dans la partie d'explication des modèles [bottom-up](#but-du-module).
- **Les feature maps** sont des cartes de détections 2D produite par un filtre du réseaux. Par exemple, pour une image classique trois canaux se superposent, rouge, vert et bleu. La feature map "Rouge" n'indique que les élément comprennant du rouge.
Les features map choisies pour RarityNetwork proviennent des couches intermédiaires (par exemple toutes les features map des couches 3-4-5).

### Fonctionnement du modèle hôte

![Schéma de d'un modèle Hôte](/assets/host-model.jpeg)

Ce 'workflow' sera appliqué sur les GT ainsi que les R.

Premièrement, pour chaque image, on la fait passer dans le modèle pré-entraîné choisis (Unisal, TempSal, TranSalNetDense ou TranSalNetRes). Ces modèles fonctionnent sous le principe d'encodeur CNN et décodeur de saillance, c'est-à-dire que l'image vient traverser un empilement de couches convolutionnelles (convolutions + fonctions d'activation + réduction de résolution) avant que le décodeur ne reconstruise la carte de saillance.

Au plus on **avance** dans ses couches plus la **résolution baisse**.

Ainsi, initialement, chaque case (champ récepteur) ne voit que peu de pixels (grande grille et peu de canaux) on y regarde alors les contours, les couleurs visible, ensuite on s'interresserra, dans les couches intermédiaires comprennant une zone plus importante, au coin ou une partie d'un objet.

Enfin, dans les couches les plus profondes (petite grille mais nombreux canaux) on a des zones plus grandes de l'image qui peuvent comprendre un objet et son evironement. La localisation est moins précise mais l'information y est claire, on sait ce qui se trouve dans la zone.

En parrallèle, on extrait les features map des couches intermédiaires (ex: 3-4-5) afin d'alimenter le **RarityNetwork**, ce dernier fonctionne en 5 étapes:

1) Pour chaque carte d'activation C<sub>l</sub>, obtenu par le tenseur de forme (C<sub>l</sub>, H<sub>l</sub>, W<sub>l</sub>) qui comprennent  C<sub>l</sub> feature maps, on construit un histogramme des valeurs et on le normalise pour avoir la probabilité d'apparition p(i) de chaque classe i dans la carte, chaque classe étant un intervalle régulier de l'histogramme ([0; 0.9[, [0.9, 1.8[, ...).
2) On calcule ensuite le score de rarité R(x) donné pour chaque classe i:
$$R(i) = -log(p(i))$$
Lorsqu'une activation est fréquence sur une grande partie de l'image alors p(i) est grand et R(i) est proche de 0. Alors que s'il n'apparaît que dans une petite zone alors on a un R(i) élevé.
3) On reconstruit la carte de rareté de taille H<sub>l</sub> x W<sub>l</sub> et on remplace chaque pixel par la valeur de R(i) de la classe à laquelle son activation appartient. On peut ensuite filtrer pour ne plus garder que les plus rares.
4) Pour fusionner toutes ces couches on utilise la formule suivante afin de montrer les pics net :
$$w_c = \bigl(\max(M_c) - \text{mean}(M_c)\bigr)^2$$
Une carte uniforme ou bruitée reçoit un poids quasi nul, alors qu'une carte présentant un pic localisé très net pèse fortement dans la somme. On obtient alors une DLCM (Deep Layer Conspicuity Map) qui consiste en un carte de conspicuité par couche.
5) 

## ScanDDM

![Schéma de ScanDDM](/assets/scanddm.png)
