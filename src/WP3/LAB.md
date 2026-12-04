# WP3 · Procedura per il laboratorio

## 1. Prepara gli input

Servono il CSV pubblico `user102_truck.csv` e il checkpoint originale
`point_cloud.ply` del modello 3DGS di `truck`. Tienili fuori dal
repository e usa i loro percorsi nei comandi. Per usare i video del
replay, serve anche l'installazione di EyeNavGS al lab.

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

## 4. Opzione con un replay EyeNavGS

Se vuoi usare EyeNavGS per lo sfondo, genera il replay desktop di
`user102` su una copia del CSV. Il viewer scrive i video accanto alla
copia. Aggiorna il percorso del viewer se il lab usa una build Debug o
un'installazione diversa.

```powershell
$modelDir = 'D:\scenes\truck'
$viewer = 'D:\EyeNavGS_Software\install\bin\SIBR_gaussianViewer_app.exe'
$replayDir = (New-Item -ItemType Directory -Path "$out\user102-replay" -ErrorAction Stop).FullName
$replayTrace = Join-Path $replayDir 'user102_truck.csv'
Copy-Item -LiteralPath $trace -Destination $replayTrace

Push-Location (Split-Path $viewer -Parent)
try {
    & $viewer -m $modelDir -in $replayTrace --rendering-mode 4 --rendering-size 1200 789
} finally {
    Pop-Location
}
```

Attendi la fine del replay prima di chiudere il viewer. Poi aggiungi
`--video` con l'MP4 dell'occhio corrispondente al comando di export.

```powershell
& $python $render --trace $trace --model $ply --eye 0 --video "$replayDir\user102_truckleft.mp4" --output-dir "$out\user102-left-from-replay"
& $python $render --trace $trace --model $ply --eye 1 --video "$replayDir\user102_truckright.mp4" --output-dir "$out\user102-right-from-replay"
```

Se il replay usa una risoluzione diversa, passa i valori del viewer con
`--replay-width` e `--replay-height`. Se EyeNavGS scrive fotogrammi extra,
individua quali sono prima di passarne gli indici a `--skip-video-frame`.
Gli indici partono da zero e l'opzione è ripetibile. Conserva gli MP4
senza overlay per il futuro detector di oggetti.
