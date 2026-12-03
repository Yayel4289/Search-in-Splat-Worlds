<div align="center">

# ScanDDM

*Intégration de ScanDDM sur Google Colab et pipeline d'évaluation (WP1–WP2)*

</div>

---

## Prérequis

Disposer d'un compte Google Drive contenant une archive `data.zip` (regroupant les images) placée dans un dossier `data-zip/` à la racine de **Mon Drive** (`/content/drive/MyDrive/data-zip/data.zip`).

---

## Avancée sur la méthode

Les tests de **ScanDDM** sont globalement concluants, bien que la méthode reste lente et relativement peu précise par défaut. Il est possible d'ajuster les paramètres (temps de recherche plus long ou nuage de points plus dense) pour améliorer la précision, mais cela augmente encore le temps d'exécution.

---

## Configuration de l'environnement (Google Colab)

### 1. Vérification du GPU et de PyTorch

```python
!nvidia-smi

import sys, torch
print("Python :", sys.version)
print("PyTorch :", torch.__version__, "| CUDA dispo :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
```

### 2. Clonage du dépôt `phuselab/scanDDM`

Importation de `os` pour gérer les dossiers au premier lancement et clonage du dépôt de base :

```python
import os

REPO_DIR = "/content/scanDDM"
if not os.path.exists(REPO_DIR):
    !git clone [https://github.com/phuselab/scanDDM.git](https://github.com/phuselab/scanDDM.git) {REPO_DIR}
else:
    print("Le dépôt est déjà cloné :", REPO_DIR)

%cd {REPO_DIR}
```

> *Note : exécuter ensuite les deux blocs d'installation des dépendances de l'environnement.*

### 3. Montage de Google Drive et extraction des données

Connexion au Drive pour accéder à l'archive `data.zip`, puis décompression dans `/content/scanDDM/data` :

```python
from google.colab import drive
drive.mount('/content/drive')
!ls "/content/drive/MyDrive"
```

```python
!unzip -q "/content/drive/MyDrive/data-zip/data.zip" -d /content/scanDDM/data
```

---

## Implémentation de la logique depuis `main.py`

### Patch automatique NumPy et import de la classe `scanDDM`

Ce bloc résout **trois problèmes techniques** rencontrés avec le dépôt `phuselab/scanDDM` dans un environnement Jupyter / Google Colab :

1. Une **collision de noms** lors de l'import Python.
2. Une **incompatibilité avec les versions récentes de NumPy**.
3. La persistance du **cache d'imports** en mémoire dans Jupyter.

```python
# === 0. PATCH AUTO NUMPY + IMPORT DE LA CLASSE scanDDM ===
from pathlib import Path
import sys

%cd /content/scanDDM
if "/content/scanDDM" not in sys.path:
    sys.path.insert(0, "/content/scanDDM")

scan_py = Path("/content/scanDDM/scanDDM.py")
src = scan_py.read_text(encoding="utf-8")
old_line = "curr_fix = (int(x),int(y))"
new_line = "curr_fix = (int(x.item()) if hasattr(x, 'item') else int(x), int(y.item()) if hasattr(y, 'item') else int(y))"
if old_line in src:
    scan_py.write_text(src.replace(old_line, new_line), encoding="utf-8")
    print("Patch NumPy appliqué sur scanDDM.py")

for mod in list(sys.modules):
    if mod == "scanDDM" or mod.startswith("scanDDM."):
        del sys.modules[mod]

from scanDDM import scanDDM
```

#### Détail des étapes

1. **Résolution de la collision de noms (`%cd` et `sys.path`)**
   * `%cd /content/scanDDM` définit le répertoire courant afin que les chemins relatifs du dépôt restent valides.
   * **Origine du conflit :** le dépôt contient un dossier `scanDDM/`, qui contient un fichier `scanDDM.py`, qui définit lui-même une classe `scanDDM`. Depuis `/content`, `from scanDDM import scanDDM` importe le *module* au lieu de la classe, ce qui provoque `TypeError: 'module' object is not callable`.
   * Insérer `"/content/scanDDM"` à l'indice `0` de `sys.path` force Python à résoudre directement le fichier `scanDDM.py` pour en extraire la classe.

2. **Patch automatique de l'incompatibilité NumPy (`scanDDM.py`, ligne 54)**
   * **Cause :** `np.random.multivariate_normal(...)` retourne `x` et `y` sous forme de tableaux NumPy 1D à un élément (ex. `array([120.])`). Les versions récentes de NumPy lèvent une `TypeError: only 0-dimensional arrays can be converted to Python scalars` lors d'un `int(...)` direct.
   * **Correction :** `.item()` extrait proprement le scalaire Python avant la conversion en `int`, tout en gardant un fallback via `hasattr(x, 'item')`.
   * **Idempotence :** `if old_line in src:` garantit que le patch n'est appliqué qu'une seule fois par session Colab.

3. **Purge du cache d'imports (`sys.modules`)**
   * Python met en cache les modules importés dans `sys.modules`. Sans purge, un nouvel `import` renverrait l'ancienne version non patchée en mémoire.
   * L'itération sur `list(sys.modules)` crée une copie des clés pour supprimer `scanDDM` et ses sous-modules sans déclencher de `RuntimeError`.

4. **Import propre de la classe**
   * Une fois `sys.path[0]` configuré, `scanDDM.py` patché et le cache vidé, `from scanDDM import scanDDM` charge directement la classe prête à être instanciée.

---

## Architecture du projet (WP1–WP2)

```mermaid
%%{init: {'flowchart': {'padding': 20, 'nodeSpacing': 35, 'rankSpacing': 45}}}%%
flowchart TD
    A["Photos brutes<br/>(4 scènes : A/B × TP/TA)"] --> B["COLMAP (convert.py)<br/>Poses caméras + nuage 3D épars<br/>+ photos dédistordues"]

    B -->|"7/8 (train)"| C["Entraînement 3DGS original"]
    C --> D["Modèle 3D (.ply)"]

    B -->|"1/8 (test)"| E["Rendu (render.py)<br/>aux poses du 1/8 → Î_orig"]
    D --> E

    E --> F["Triplets appariés (I_k, Î_orig) + boîtes 2D (TP)<br/>Chacune des 3 images traitée séparément<br/>avec les mêmes réglages"]

    F --> G["UniRare → S_BU"]
    F --> H["ScanDDM (N ≥ 50)<br/>→ V_TD + Scanpaths"]

    G --> I["Normalisation"]
    H -->|"V_TD"| I
    H -->|"Scanpaths"| J["Métriques scanpaths<br/>TFP, hits, MultiMatch<br/>vs noise floor"]

    I --> K["Fusion : S = (1 - α)V_TD + αS_BU<br/>α ∈ {0, 0.25, 0.5, 0.75, 1}"]
    K --> L["Métriques cartes<br/>(masse boîte, CC, KL, SIM)<br/>+ corrélation PSNR / LPIPS"]
```

## Questions WP2
```mermaid
%%{init: {'flowchart': {'padding': 20, 'nodeSpacing': 35, 'rankSpacing': 50}}}%%
flowchart TD
    subgraph IN["Entrées pour chaque vue test k"]
        A["Scanpaths ScanDDM<br/>(N ≥ 50 obs : x, y, durée)"]
        B["Cartes<br/>(UniRare, V_TD, Fusion S_α)"]
        C["Boîte 2D cible<br/>+ PSNR / LPIPS"]
    end

    subgraph Q1["Question 1 : Trouve-t-il la cible ? (TP)"]
        Q1A["Scanpaths<br/>Target hit, TFP(k), AUC,<br/>fixations & temps jusqu'à la cible"]
        Q1B["Cartes<br/>Masse dans boîte,<br/>pic dans boîte"]
        Q1C["Vues TA<br/>Entropie spatiale<br/>+ distracteurs"]
    end

    subgraph Q2["Question 2 : Comportement identique Photo GT vs Rendu 3DGS ?"]
        Q2A["Cartes (pysaliency)<br/>CC, SIM, KL"]
        Q2B["Scanpaths<br/>MultiMatch / ScanMatch<br/>(vs Noise Floor seed 1 vs 2)"]
        Q2C["Statistiques<br/>Wilcoxon apparié + IC<br/>+ Spearman"]
    end

    A --> Q1A
    B --> Q1B
    C --> Q1

    Q1 -->|"Calculé sur I_k, Î_orig, Î_alt"| Q2
    C --> Q2
```
