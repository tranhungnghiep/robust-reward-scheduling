"""Vector exhibits in the manuscript. Read only local data and generated CSVs."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

navy,teal,rust,grey='#173F68','#007B72','#B5441D','#596676'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':7,
    'axes.axisbelow':True,'axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlesize':9,'axes.grid':True,'grid.alpha':.20,'lines.linewidth':1.6})

def table(name):
    with (ROOT/'results'/(name+'.csv')).open() as fp:
        return list(csv.DictReader(fp))

def points(rows,key):
    return np.array([float(row[key]) for row in rows])

def save(fig,name):
    fig.savefig(ROOT/'manuscript'/'figures'/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,
                metadata={'CreationDate':None})
    plt.close(fig)
