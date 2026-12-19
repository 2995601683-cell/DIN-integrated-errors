from pathlib import Path
import pandas as pd,numpy as np
p=Path(__file__).resolve().parent
root=p.parent
gc=pd.read_csv(root/'coupled20/friction_check/budget93_choices.csv')
dc=pd.concat([pd.read_csv(root/'coupled20/friction_check'/f'budget93_{x}.csv') for x in 'FG'])
print(gc.to_string(index=False))
dc=dc.merge(gc[['channel','method','gamma']],on=['channel','method','gamma'])
r=pd.read_csv(root/'rastrigin20/confirmation.csv');r['obj']='R';dc['obj']='C'
x=pd.concat([r,dc]);x=x[x.phase=='test']
k=['obj','channel','seed'];h=x.pivot(index=k,columns='method',values=['minimum','avg_endpoint_gradient','tmin'])
m=pd.DataFrame({key:h[key].DIN/h[key].HB for key in ['minimum','avg_endpoint_gradient']})
m['tDIN']=h.tmin.DIN;m['tHB']=h.tmin.HB
print(m.groupby(level=[0,1]).median().to_string())
print(m.lt(1).groupby(level=[0,1]).sum())
m.to_csv(p/'original20.csv')
w=pd.read_csv(p/'wave_metrics.csv')
print('flips',w.flip.sum(),'of',len(w)); print(w[w.wave=='pulse'])
