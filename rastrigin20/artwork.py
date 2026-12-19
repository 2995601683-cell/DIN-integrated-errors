"""Plot the ten paired confirmation starts for the 20-cycle Rastrigin case."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

def draw(folder,language):
    obs=pd.read_csv(folder/'confirmation.csv')
    assert set(obs.seed)==set(range(1400,1410)) and len(obs)==40
    assert set(obs.dim)=={100} and set(obs.wave)=={'line20'} and set(obs.problem)=={'rastrigin'}
    pairs=obs.pivot(index=['channel','seed'],columns='method',values='minimum')
    assert np.isfinite(pairs.values).all() and (pairs.values>0).all()
    zh=language=='zh'
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ['FandolSong','SimSun','Noto Serif CJK SC'] if f in fonts),None) if zh else 'STIXGeneral'
    if not font: raise ValueError('A Chinese font is required for this export.')
    with plt.rc_context({'font.family':font,'font.size':8.4,'mathtext.fontset':'stix',
                         'pdf.fonttype':42,'axes.linewidth':.7}):
        fig,ax=plt.subplots(figsize=(3.48,2.95))
        fig.subplots_adjust(left=.19,right=.93,top=.84,bottom=.16)
        bounds=(.80,1.55)
        ax.set_aspect('equal',adjustable='box')
        ax.plot(bounds,bounds,c='#606060',lw=.85,ls=(0,(4,2.5)),zorder=1)
        for ch,color,m,label in [('F','#ad5028','s','外力' if zh else 'External force'),
                                  ('R','#00678c','D','梯度报告误差' if zh else 'Gradient-report error')]:
            points=pairs.loc[ch]*1e9
            assert points.to_numpy().min()>bounds[0] and points.to_numpy().max()<bounds[1]
            ax.scatter(points.HB,points.DIN,s=23,marker=m,edgecolors=color,facecolors='none',
                       linewidths=.9,label=label,zorder=3)
        ticks=[.8,1.,1.2,1.4]
        ax.set(xlim=bounds,ylim=bounds,xticks=ticks,yticks=ticks,
               xlabel=r'HB $m_T$ ($10^{-9}$)',ylabel=r'DIN $m_T$ ($10^{-9}$)')
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True);ax.grid(color='#e1e1e1',lw=.45)
        ax.tick_params(length=2.8)
        fig.legend(*ax.get_legend_handles_labels(),loc='upper center',frameon=False,ncol=2,
                   columnspacing=.9,handletextpad=.25)
        target=folder/'figures'/language
        target.mkdir(parents=True,exist_ok=True)
        for suffix in ['pdf','png']:
            fig.savefig(target/('Fig4_Rastrigin20.'+suffix),dpi=360,facecolor='white')
        plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--language',choices=['en','zh','both'],default='en')
    args=ap.parse_args()
    for lang in (['en','zh'] if args.language=='both' else [args.language]):
        draw(Path(__file__).resolve().parent,lang)
