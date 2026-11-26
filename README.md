<!-- markdownlint-disable MD033 -->
<div align="center">

# **ScanDDM**

## Requirements

Avoir un Google Drive avec les images dans un dossiers data.zip à l'intérieur d'un dossier data-zip

## Avancée sur la méthode

Les tests de ScanDDM sont assez concluants, bien que la fonction soit lente et assez peu précise.
On peut cependant modifier les paramètres pour lui donner un temps de recherche plus long ou un nuage de points plus élevé, mais le temps d'exécution augmente alors encore.

## Explication du code

Information par rapport au GPU utilisé ainsi qu'à la version de PyTorch

```python
!nvidia-smi

import sys, torch
print("Python :", sys.version)
print("PyTorch :", torch.__version__, "| CUDA dispo :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
```

Importation de `os` afin de pouvoir gérer la création des dossiers au premier lancement.
Et clone du git de scanDDM (phuselab) qui comprend un code de base utilisé dans l'implémentation.

```python
import os

REPO_DIR = "/content/scanDDM"
if not os.path.exists(REPO_DIR):
    !git clone https://github.com/phuselab/scanDDM.git {REPO_DIR}
else:
    print("Le dépôt est déjà cloné :", REPO_DIR)

%cd {REPO_DIR}
```

Il y a ensuite deux blocs de fichiers d'installation de l'environnement

Ici la connection au drive afin de pouvoir accéder au zip contenant les données.

```python
from google.colab import drive
drive.mount('/content/drive')
!ls "/content/drive/MyDrive"
```

Décompression des fichiers de data.zip vers ./scanDDM/data

```python
!unzip -q "/content/drive/MyDrive/data-zip/data.zip" -d /content/scanDDM/data
```

## Implémentation de la logique depuis main\.py  

### Patch Auto Numpy et import de la classe scanDDM


Ce bloc de code résout **trois problèmes techniques** rencontrés lors de l'utilisation du dépôt `phuselab/scanDDM` dans un environnement Jupyter / Google Colab :

1. Une **collision de noms** lors de l'import Python.
2. Une **incompatibilité avec les versions récentes de NumPy**.
3. La persistance du **cache d'imports** en mémoire dans Jupyter.

---

## Code concerné

```python
# === 0. PATCH AUTO NUMPY + IMPORT DE LA CLASSE scanDDM ===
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

---

### 1. Résoudre la collision de noms (`%cd` et `sys.path`)

```python
%cd /content/scanDDM
if "/content/scanDDM" not in sys.path:
    sys.path.insert(0, "/content/scanDDM")
```

* **`%cd /content/scanDDM`** : commande magique Jupyter qui définit le répertoire de travail courant afin que les chemins relatifs internes au dépôt restent valides.
* **Origine du conflit** : le dépôt comporte un **dossier** `scanDDM/`, contenant un **fichier** `scanDDM.py`, qui définit lui-même une **classe** `scanDDM`. Depuis `/content`, l'instruction `from scanDDM import scanDDM` importe le *module* `scanDDM.py` depuis le dossier, ce qui provoque l'erreur `TypeError: 'module' object is not callable` lors de l'instanciation.
* **Priorité dans `sys.path`** : `sys.path` liste les dossiers explorés par Python lors d'un import, par ordre de priorité. L'insertion de `"/content/scanDDM"` à l'indice `0` force Python à résoudre `scanDDM` directement comme le fichier `scanDDM.py`, puis à en extraire la classe.

---

### 2. Patcher automatiquement l'incompatibilité NumPy dans `scanDDM.py`

```python
scan_py = Path("/content/scanDDM/scanDDM.py")
src = scan_py.read_text(encoding="utf-8")
old_line = "curr_fix = (int(x),int(y))"
new_line = "curr_fix = (int(x.item()) if hasattr(x, 'item') else int(x), int(y.item()) if hasattr(y, 'item') else int(y))"
if old_line in src:
    scan_py.write_text(src.replace(old_line, new_line), encoding="utf-8")
    print("Patch NumPy appliqué sur scanDDM.py")
```

* **Pourquoi le code échoue sur Colab** : dans `scanDDM.py` (ligne 54), `np.random.multivariate_normal(...)` retourne `x` et `y` sous forme de tableaux NumPy 1D à un seul élément (par exemple `array([120.])`). Si les anciennes versions de NumPy toléraient `int(array([120.]))`, les versions récentes installées sur Colab lèvent une `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
* **Correction appliquée** : la méthode `.item()` extrait proprement le scalaire Python contenu dans un tableau NumPy à un élément avant la conversion en `int`. La condition `if hasattr(x, 'item')` garantit la compatibilité si la variable est déjà un nombre natif Python.
* **Idempotence** : la vérification `if old_line in src:` assure que le fichier n'est réécrit qu'une seule fois, même si la cellule est relancée plusieurs fois, tout en réappliquant automatiquement le correctif après chaque redémarrage de session Colab.

---

### 3. Vider le cache d'imports de Jupyter (`sys.modules`)

```python
for mod in list(sys.modules):
    if mod == "scanDDM" or mod.startswith("scanDDM."):
        del sys.modules[mod]
```

* En Python, chaque module importé est mis en cache dans le dictionnaire global `sys.modules`. Dans un notebook persistant, modifier `scanDDM.py` sur disque ou ajuster `sys.path` ne suffit pas : un nouvel `import` renverrait l'ancienne version conservée en mémoire.
* L'itération sur `list(sys.modules)` crée une **copie** des clés du dictionnaire (nécessaire pour éviter une `RuntimeError` lors de la suppression d'entrées en cours de boucle) afin de purger `scanDDM` et tous ses sous-modules du cache.

---

### 4. Importer proprement la classe `scanDDM`

```python
from scanDDM import scanDDM
```

Une fois `sys.path[0]` configuré, le fichier `scanDDM.py` patché sur disque et le cache `sys.modules` vidé, Python charge la version corrigée du fichier et importe directement la **classe** `scanDDM`, prête à être instanciée.

```python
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

</div>
