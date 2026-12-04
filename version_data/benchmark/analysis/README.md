# Analyse benchmark — Network (ii) Vision Without LiDAR (run `SAC_CNN_GRU_PROGRESS_v2`)

Fichiers générés par `analyser_benchmark.py` (script d'analyse unifié de l'équipe),
exécuté sur les données complètes de la branche `v2` :
`episodes.csv` (6 767 épisodes train + 531 eval) et `steps.csv` fusionné
(7 061 405 steps, SHA-256 `8d2b562e...`).

## Reproduire l'analyse

```bash
# 1. Refusionner steps.csv à partir des parts (le script a besoin du fichier complet)
cat ../steps_full/steps.csv.part* > steps.csv

# 2. Lancer le script depuis le dossier benchmark
python3 analyser_benchmark.py \
    --run SAC_CNN_GRU_PROGRESS_v2 \
    --tag vision \
    --title "Network (ii): Vision Without LiDAR" \
    --events analysis/events_vision.csv \
    --converge-before 20261129_005431

Note : `--converge-before` place les tours "convergés" de la figure de
convergence spatiale sur les 20 derniers tours finis AVANT le début de la
session indiquée (ici 'Aggr. reward test', épisode 6033), au lieu des
derniers tours d'eval qui incluent les sessions de test de fin.
```

## Contenu

| Fichier | Description |
|---|---|
| `events_vision.csv` | Repères des changements importants (colonne `session`, `label`) ; tracés en lignes verticales + labels rotés sur `learning_curves` et `lap_times`. Éditable librement pour ajouter/renommer des jalons. |
| `summary_vision.txt` | Résumé chiffré (pics de complétion, best laps, échecs, vitesse, convergence). |
| `learning_curves_vision.*` | Courbes d'apprentissage (récompense, complétion, temps de tour) + repères d'événements. |
| `lap_times_vision.*` | Temps de tour train/eval + histogramme + repères d'événements. |
| `failure_analysis_vision.*` | Localisation des échecs (progrès au moment de l'échec). |
| `record_telemetry_vision.*` | Télémétrie du meilleur tour eval (50,70 s — tour non confirmé, le record archivé reste 51,10 s en entraînement). |
| `trajectory_convergence_vision.*` | Convergence spatiale (vitesse + direction, premiers tours vs politique convergée). |

## Note sur le record

- **50,70 s** : record retenu (épisode 2, session `20261130_091355`, 1014 steps, 0 collision, 303 km/h pic). Reproductible : 50,85 / 50,95 / 51,05 s dans trois autres sessions d'éval indépendantes.
- **51,10 s** : meilleur tour de la run de confirmation (20 épisodes, 17/20 tours, médiane 52,8 s) avec la même configuration.
