from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from run import ROOT

colors=['#00678c','#ad5028','#397143','#865592','#7a6426']
blue,red=colors[:2]
def save(fig,name):
    folder=ROOT/'figures'/lang;folder.mkdir(exist_ok=True,parents=True)
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
def say(a,b):return b if lang=='zh' else a
import argparse
args=argparse.ArgumentParser()
args.add_argument('--language',choices=['en','zh','both'],default='en')
requested=args.parse_args().language
for lang in (['en','zh'] if requested=='both' else [requested]):
    zhfont=next((f.name for f in font_manager.fontManager.ttflist if f.name in ['SimSun','Noto Serif CJK SC']),None)
    if lang=='zh' and not zhfont:raise RuntimeError('Install a CJK serif font for Chinese figure export')
    plt.rcParams.update({'font.family':['STIXGeneral',zhfont] if lang=='zh' else ['STIXGeneral'],'font.size':9,'mathtext.fontset':'stix','pdf.fonttype':42,
         'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False,'legend.frameon':False})
    fig,ax=plt.subplots(figsize=(6.55,1.72))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,label):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.007,rounding_size=.01',fill=False,edgecolor=blue))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    def arrow(x,y,X,Y):
        ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='->',lw=1,color='#333333',shrinkA=0,shrinkB=0))
    box(.015,.34,.22,.29,say('Gradient module','梯度模块')+'\n'+r'$g(x)=\nabla f(x)$')
    box(.335,.32,.32,.34,r'$\dot x=z-\beta u$'+'\n'+r'$\dot z=-\gamma z-\delta u+r$')
    box(.755,.32,.23,.34,say('Online average','在线平均')+'\n'+r'$\dot v=\gamma(x-x_0-v)$')
    arrow(.24,.49,.326,.49);ax.text(.300,.535,r'$u$',ha='center')
    arrow(.663,.49,.748,.49);ax.text(.708,.53,r'$x$',ha='center')
    arrow(.258,.84,.258,.49);ax.text(.245,.89,say(r'Report error $\eta$','报告误差 η'),ha='center')
    arrow(.51,.84,.51,.67);ax.text(.51,.89,say(r'Force $r$','外力 r'),ha='center')
    ax.plot([.70,.70,.12],[.48,.15,.15],color='#333333',lw=.8);arrow(.12,.15,.12,.327)
    ax.text(.41,.015,say('Position feedback','位置反馈'),ha='center')
    ax.text(.86,.17,r'$\bar x=x_0+v/h$',ha='center');save(fig,'scheme')
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.15),constrained_layout=True)
    g=.3;w=np.geomspace(.03,300,400);ls=['-','--',':']
    for i,b in enumerate([0,.4,.8]):
        x=np.geomspace(.05,12,200);axs[0].semilogx(x,(g+b*x)/(2*np.sqrt(x)),ls[i],color=colors[i],label=rf'$\beta={b:g}$')
        den=np.abs(1-w*w+1j*(g+b)*w)
        axs[1].loglog(w,1/den,ls[i],color=colors[i]);axs[2].loglog(w,np.hypot(1,b*w)/den,ls[i],color=colors[i])
    axs[0].axhline(1,color='.65',lw=.7);axs[0].legend(fontsize=7,loc='upper left')
    for a,t,xx in zip(axs,[r'(a) $\zeta_\lambda$',r'(b) $|G_F(i\omega)|$',r'(c) $|G_R(i\omega)|$'],[r'$\lambda$',r'$\omega$',r'$\omega$']):
        a.set_title(t,loc='left',fontsize=9);a.set_xlabel(xx);a.grid(axis='y',alpha=.2)
    save(fig,'response')
    # Figure 5 uses the within-horizon minimum. Supplementary Fig. S5
    # compares that statistic with the endpoint on exactly the same runs.
    table=pd.read_csv(ROOT/'checks/wave_pairs.csv',dtype={'wave':str})
    waves=['1','5','10','20','40','pulse','fourier']
    panels=['Rastrigin',say('Coupled','耦合目标')]
    channels=[say('force','外力'),say('gradient report','梯度报告误差')]
    def heading(r,j):
        return '('+'abcd'[r*2+j]+') '+panels[j]+'  /  '+channels[r]
    assert len(table)==280 and not table.duplicated(['obj','ch','wave','seed']).any()
    for endpoints in (False,True):
        height=3.90 if endpoints else 3.65
        fig,axs=plt.subplots(2,2,figsize=(7.1,height),sharex=True,sharey=True)
        fig.subplots_adjust(top=.837 if endpoints else .940,bottom=.125 if endpoints else .12,
                            left=.084,right=.99,hspace=.35 if endpoints else .31,wspace=.175)
        ticks=[.001,.01,.1,1,10] if endpoints else [.01,.1,1,10]
        limits=(.0002,40) if endpoints else (.006,40)
        markers=[('m','D',blue,-.11 if endpoints else 0,
                  say(r'Best up to the horizon $m_T$','全程最小残差'))]
        if endpoints:
            markers.append(('end_m','s',red,.11,
                 say(r'At the endpoint $\|\nabla f(\bar{x}(T))\|$','终点平均位置的梯度范数')))
        for r,ch in enumerate('FR'):
            for j,o in enumerate('RC'):
                a=axs[r,j]
                a.set_title(heading(r,j),loc='left',fontsize=9,pad=4)
                dat=table[(table.obj==o)&(table.ch==ch)]
                a.set_xscale('log');a.set_xlim(*limits);a.set_ylim(len(waves)-.5,-.5)
                a.set_xticks(ticks,[f'{x:g}' for x in ticks])
                a.set_yticks(range(len(waves)),waves[:5]+[say('Pulse','脉冲'),say('Mix','混合')])
                a.tick_params(axis='both',labelsize=8,length=2,pad=3)
                a.tick_params(axis='y',labelleft=True,length=0);a.minorticks_off()
                a.set_axisbelow(True);a.grid(axis='x',color='.91',lw=.45)
                a.axvline(1,color='.3',ls='--',lw=.8,zorder=1)
                a.axhline(4.5,lw=.4,color='.8')
                for k,wave in enumerate(waves):
                    d=dat.loc[dat.wave==wave]
                    assert sorted(d.seed)==list(range(2400,2410))
                    if endpoints:
                        a.plot(d[['m','end_m']].median().values,[k-.11,k+.11],color='.65',lw=.75,zorder=2)
                    for col,mk,clr,dy,lab in markers:
                        v=np.sort(d[col].values);med=np.median(v)
                        assert np.isfinite(v).all() and (v>0).all()
                        assert limits[0]<v[1]<=med<=v[-2]<limits[1]
                        a.errorbar(med,k+dy,xerr=[[med-v[1]],[v[-2]-med]],fmt=mk,ms=3.5,mew=.85,
                             mfc='white' if col=='end_m' else clr,color=clr,capsize=1.1,lw=.85,
                             label=lab if k==0 else None,zorder=3 if col=='end_m' else 4)
        if endpoints:
            fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,1.02),ncol=2,fontsize=9)
            title=say('Paired residual ratio (DIN / HB)','配对残差比（DIN / HB）')
        else:
            title=say(r'Paired ratio $m_T^{\mathrm{DIN}} / m_T^{\mathrm{HB}}$','全程最小残差的配对比（DIN / HB）')
        fig.text(.53,.004,title,ha='center')
        save(fig,'outputs' if endpoints else 'inputs')
