# WP3 · Visualizzazione del gaze

La pipeline produce una traiettoria di gaze e uno scanpath delle fissazioni
ancorati alla scena 3D di `truck`. La sessione usata è `user102`, con
4.642 campioni di gaze per occhio. Per eseguire il lavoro al lab, segui la
[procedura operativa](LAB.md).

## Struttura

| Percorso | Funzione |
| --- | --- |
| [gaze_views/render_gaze_views.py](gaze_views/render_gaze_views.py) | Genera i video, il JSON di visibilità e la tabella delle fissazioni. |
| [gaze_views/gaze_scene.py](gaze_views/gaze_scene.py) | Carica il modello 3DGS, ricostruisce le camere del replay e stima la profondità con gsplat. |
| [gaze_views/prepare_gaze_rays.py](gaze_views/prepare_gaze_rays.py) | Legge pose, quaternioni e timestamp EyeNavGS. Il renderer lo usa direttamente. |
| [gaze_views/requirements-gaze-views.txt](gaze_views/requirements-gaze-views.txt) | Versioni delle librerie Python della pipeline. |

Quando si implementerà la AOI attention map, il suo codice potrà stare in
`src/WP3/aoi_attention_map/` e leggere il JSON prodotto da `gaze_views/`.

## Come funziona

1. Per ogni campione valido, la pipeline ricostruisce il raggio OpenXR e
   stima il punto di ancoraggio usando
   [la profondità attesa di gsplat](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html).
2. Rileva le fissazioni con
   [I‑VT di pymovements](https://pymovements.readthedocs.io/en/v0.26.2/reference/api/pymovements.events.detection.ivt.html)
   sulle velocità angolari dei raggi nello spazio della scena. Le impostazioni
   iniziali sono 20 gradi/s e 100 ms. Le durate vengono dai timestamp del CSV.
3. Riproietta i punti 3D nella camera di ogni fotogramma. Il punto può
   sparire se esce dall'inquadratura o viene occluso e riapparire quando
   torna visibile. La traiettoria conserva l'ultimo secondo per impostazione
   iniziale. Lo scanpath mantiene le fissazioni già concluse.

## Output per occhio

| File | Contenuto |
| --- | --- |
| `raw_gaze_trajectory.mp4` | Campioni recenti collegati in ordine temporale. |
| `fixation_scanpath.mp4` | Fissazioni numerate e collegate, con area del cerchio proporzionale alla durata. |
| `gaze_visibility.json` | Punti 3D, matrici della camera, coordinate in pixel e visibilità per fotogramma. |
| `events.csv` | Tempi, durate e punti 3D delle fissazioni. |
| `config.json` | Argomenti usati per generare gli output. |

## Dati per la AOI attention map

Per abbinare il gaze ai box o alle maschere del detector, usa
`frames[*].current_gaze.pixel_xy` quando lo stato è `visible`. I pixel
sono riferiti al frame di output con origine in alto a sinistra. Gli stati
`out_of_frame`, `behind_camera`, `occluded`, `no_scene_depth`,
`no_anchor` e `no_gaze` indicano perché un punto non è visibile.

Esegui il detector sui fotogrammi senza overlay. Unisci i record con
`source_video_frame_index` quando usi il replay EyeNavGS come input,
oppure con `frame_index` per frame già allineati all'export. Gli indici
partono da zero. Se il detector ridimensiona l'immagine, riporta box e
maschere alle coordinate dell'output prima del confronto.

`current_gaze.fixation_id` collega il campione alla fissazione attiva.
`raw_trail` e `fixation_scanpath` descrivono i punti storici della
visualizzazione. Per stimare il tempo di attenzione, usa i timestamp
della traccia anziché il tempo di riproduzione del video.
