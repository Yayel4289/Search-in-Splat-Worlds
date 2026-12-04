# WP3 · Procedura per il laboratorio

## 1. Prepara gli input

Servono il CSV pubblico `user102_truck.csv` e il checkpoint originale
`point_cloud.ply` del modello 3DGS di `truck`. Tienili fuori dal
repository e usa i loro percorsi nei comandi. gsplat genera i fotogrammi
della scena e le mappe di profondità direttamente dal modello.

## 2. Crea l'ambiente Python

Esegui i comandi PowerShell dalla radice di `Search-in-Splat-Worlds`.
Usa Python 3.11 e installa la build CUDA di PyTorch compatibile con la
GPU del lab, seguendo [il configuratore ufficiale](https://pytorch.org/get-started/locally/).
Se gsplat deve compilare l'estensione CUDA, servono CUDA Toolkit e gli
strumenti C++ di Visual Studio compatibili con quella build.

```powershell
py -3.11 -m venv .\src\WP3\.venv
$python = '.\src\WP3\.venv\Scripts\python.exe'
```

Nel comando di installazione generato da PyTorch, sostituisci
`pip` con `& $python -m pip` così che venga usato lo stesso ambiente.
Poi installa le altre dipendenze.

```powershell
& $python -m pip install -r .\src\WP3\gaze_views\requirements-gaze-views.txt
```

## 3. Genera i video e il JSON

Aggiorna i percorsi di esempio secondo l'installazione del lab.

```powershell
$trace = 'D:\datasets\EyeNavGS_Rutgers_Dataset\dataset\truck\user102_truck.csv'
$ply = 'D:\scenes\truck\point_cloud\iteration_30000\point_cloud.ply'
$render = '.\src\WP3\gaze_views\render_gaze_views.py'
$out = '.\src\WP3\outputs'

# Anteprima breve per controllare l'effetto visivo.
& $python $render --trace $trace --model $ply --eye 0 --limit 150 --output-dir "$out\user102-left-preview"

# Export completo, un comando per occhio.
& $python $render --trace $trace --model $ply --eye 0 --output-dir "$out\user102-left"
& $python $render --trace $trace --model $ply --eye 1 --output-dir "$out\user102-right"
```

Questi comandi generano lo sfondo direttamente dal modello. Ogni
esecuzione richiede una nuova cartella di output. Nell'anteprima, segui
un punto mentre la camera ruota. Nel JSON, lo stesso identificativo
permette di verificare le corrispondenti transizioni di visibilità.
Il [README](README.md) descrive i file prodotti e come usarli per la AOI.
