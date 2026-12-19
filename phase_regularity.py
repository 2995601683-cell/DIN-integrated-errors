"""Plot the theorem's time exponent as a function of the full-budget decay."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from experiments.continuous_figures import STYLE, GREEN, ORANGE, BLUE

ROOT=Path(__file__).resolve().parent
def main():
    with plt.rc_context(STYLE):
        fig,axes=plt.subplots(1,3,figsize=(6.8,2.16),sharex=True,sharey=True)
        fig.subplots_adjust(left=.085,right=.985,bottom=.22,top=.72,wspace=.16)
        rows=[]
        handles=[Line2D([],[],color=color,linestyle=ls,label=lab) for color,ls,lab in
                 [(GREEN,':',r'$p=1$'),(ORANGE,'--',r'$p=3/2$'),(BLUE,'-',r'$p=2$')]]
        for ax,nu,lab in zip(axes,(0,.5,1),('0','1/2','1')):
            q0=(4+3*nu)/(2+2*nu)
            for p,color,ls in [(2,BLUE,'-'),(1.5,ORANGE,'--'),(1,GREEN,':')]:
                transition=nu*(1-1/p)/(4+3*nu)
                rho=np.unique(np.r_[np.linspace(0,.15,301),transition])
                q=np.maximum(q0,(4+nu*(5-2/p))/(2*(1+nu)*(1+2*rho)))
                rows.extend((nu,p,float(r),float(v),transition) for r,v in zip(rho,q))
                if nu==0 and p!=1:
                    continue
                if nu==0:
                    ax.plot(rho,q,color='#555555',lw=1.5)
                    ax.text(.075,1.96,'all three budgets',ha='center',fontsize=8)
                    break
                ax.plot(rho,q,color=color,ls=ls,lw=1.3)
                ax.plot(transition,q0,'o',color=color,ms=3,clip_on=False)
            ax.set(xlim=(0,.15),ylim=(1.72,2.04),xticks=[0,.05,.1,.15],title=rf'$\nu={lab}$',xlabel=r'Budget exponent $\rho$')
            ax.spines[['right','top']].set_visible(False)
            ax.tick_params(labelsize=7.3)
        axes[0].set_ylabel(r'Time exponent $q_*$')
        fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False)
        fig.savefig(ROOT/'figures/phase_regularity.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
        with (ROOT/'independent_results/phase_regularity.csv').open('w',newline='') as out:
            data=csv.writer(out)
            data.writerow(('nu','p','rho','q_star','rho_c'))
            data.writerows(rows)
if __name__=='__main__':
    main()
