# Facial emotion representations and depressive symptoms

Data and code for a genetic-algorithm face task. Fifty-seven participants evolved faces in the 199-dimensional shape space of the Basel Face Model toward each of 13 emotions, and completed the Beck Depression Inventory-II (BDI-II).

## Contents

- `data/participants/S01`–`S57`: trial records, task settings and the shape coefficients of every face shown (`raw_arrays/shapeVals_emo{E}_gen{G}.csv`, 199 × faces)
- `data/bdi_items.csv`: BDI-II item scores and totals
- `analysis/`: analysis scripts; results are written to `analysis/outputs/`
- `task/`: the task (MATLAB, Psychtoolbox-3)

## Running

```
pip install -r requirements.txt
cd analysis
python single_axis.py
python trajectories.py
python full_space.py
python equivalence.py
python reliability.py
python pca.py
python figures.py
python render_faces.py /path/to/01_MorphableModel.mat
```

## Notes

- Emotion indices: 1 Embarrassment, 2 Awe, 3 Sadness, 4 Fear, 5 Happiness, 6 Disgust, 7 Amusement, 8 Anger, 9 Contempt, 10 Surprise, 11 Interest, 12 Pride, 13 Shame.
- Shape coefficients are in standard-deviation units. Texture was random and not evolved.
- Participant IDs are anonymized; no dates or demographic data are included.
- The Basel Face Model, needed only for the task and `render_faces.py`, is available from https://faces.dmi.unibas.ch/bfm/.

Code: MIT License. Data: CC BY 4.0.
