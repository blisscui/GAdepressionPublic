"""
Figure 1: final faces rendered with the Basel Face Model.
Usage: python render_faces.py /path/to/01_MorphableModel.mat
"""
import os, sys, numpy as np, scipy.io as sio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
HERE = os.path.dirname(os.path.abspath(__file__))
MAT = sys.argv[1]
OUT = os.path.join(HERE, "outputs", "Figure1_example_faces.png")
sys.path.insert(0, HERE)
from common.data_loader import discover_subject_folders, load_all_subjects
EMO = ["Embarrassment","Awe","Sadness","Fear","Happiness","Disgust","Amusement","Anger","Contempt","Surprise","Interest","Pride","Shame"]
m = sio.loadmat(MAT, variable_names=["tl","shapeMU","shapePC","shapeEV","texMU"])
tl = m["tl"].astype(int) - 1; MU = m["shapeMU"][:,0]; PC = m["shapePC"]; EV = m["shapeEV"][:,0]
col = (m["texMU"][:,0].reshape(-1,3) / 255.0).clip(0,1)
F = discover_subject_folders(); B = load_all_subjects()
ids = [s for s in sorted(F) if s in B and B[s].bdi_score is not None]
P = np.zeros((len(ids),13,199))
for i,s in enumerate(ids):
    for e in range(13):
        a = np.loadtxt(os.path.join(F[s],"raw_arrays",f"shapeVals_emo{e+1}_gen7.csv"),delimiter=",",skiprows=1).reshape(199,-1)
        P[i,e] = a.mean(1)
grp = np.array([B[s].group for s in ids])
# individual examples: participant whose prototypes are most typical of their group (closest to group mean) is uninformative;
# pick the participant with median BDI in each group for a neutral choice
def median_idx(g):
    idx = np.where(grp==g)[0]; b = np.array([B[ids[i]].bdi_score for i in idx]); return idx[np.argsort(b)[len(b)//2]]
rows = [("Low Risk mean", P[grp=="Low Risk"].mean(0)), ("At Risk mean", P[grp=="At Risk"].mean(0)),
        (f"Low Risk participant", P[median_idx("Low Risk")]), (f"At Risk participant", P[median_idx("At Risk")])]
cface = col[tl].mean(1)
def render(ax, coef):
    v = (MU + PC @ (coef * EV)).reshape(-1,3)
    tri = v[tl]; n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); n /= np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    n = -n  # BFM triangle winding points normals inward
    light = np.array([0.3,0.3,1.0]); light /= np.linalg.norm(light)
    shade = np.clip(n @ light, 0, 1)*0.75 + 0.25
    vis = n[:,2] > 0
    z = tri[:,:,2].mean(1); order = np.argsort(z[vis])
    polys = tri[vis][order][:,:,:2]; cols = (cface[vis][order]*shade[vis][order,None]).clip(0,1)
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", antialiased=False))
    ax.set_xlim(v[:,0].min(), v[:,0].max()); ax.set_ylim(v[:,1].min(), v[:,1].max()); ax.set_aspect("equal"); ax.axis("off")
fig, axes = plt.subplots(len(rows), 13, figsize=(26, 2.6*len(rows)), dpi=110)
for r,(lab,proto) in enumerate(rows):
    for e in range(13):
        render(axes[r,e], proto[e])
        if r==0: axes[r,e].set_title(EMO[e], fontsize=12)
    axes[r,0].text(-0.15,0.5,lab,transform=axes[r,0].transAxes,rotation=90,va="center",ha="center",fontsize=12)
plt.tight_layout(); plt.savefig(OUT, dpi=110, facecolor="white"); print("saved", OUT)
# how far group means sit from the average face vs individuals (norm of coefficient vector)
print("mean |coef| norm  group means: %.2f %.2f   individuals: %.2f" % (np.linalg.norm(rows[0][1],axis=1).mean(), np.linalg.norm(rows[1][1],axis=1).mean(), np.linalg.norm(P,axis=2).mean()))
