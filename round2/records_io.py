"""Check exact experiment keys before using archived or regenerated batches."""
import io
import zipfile
import numpy as np
import pandas as pd

from run import ROOT, cases
from pulse import ON, OFF


def experiments():
    for case in cases():
        yield 'round2/records',case
        if case[0]=='A':
            yield 'round2/checks/records',('check',*case[1:10],1e-12,case[-1])


def expected_batches():
    items={folder+'/case_'+'_'.join(map(str,c))+'.csv':c for folder,c in experiments()}
    if len(items)!=158:
        raise ValueError('Unexpected number of batches')
    return items


def validate(frame, case):
    group,obj,ch,wave,T,rho,beta,g,seed,n,rtol,rule=case
    metadata=dict(group=group,obj=obj,ch=ch,wave=wave,T=T,rho=rho,beta=beta,gamma=g,rtol=rtol,
                  rule=rule,atol=rtol*1e-20 if wave=='pulse' else rtol/100)
    for col,v in metadata.items():
        if not (frame[col]==v).all():
            raise ValueError(('metadata mismatch',case,col))
    spacings=[.25,.125,.0625] if group=='C' else ([.0625] if group=='check' else [.25])
    keys={(j,h) for j in range(seed,seed+n) for h in spacings}
    if len(frame)!=len(keys) or set(zip(frame.seed,frame.spacing))!=keys:
        raise ValueError(('invalid seeds or spacings', case))
    cols=['norm','grid','m','tmin','steps','accepted']
    if group in ('A','check'):
        cols.append('end_m')
        if not ((frame.end_m>0)&(frame.m<=frame.end_m*(1+1e-10))).all():
            raise ValueError(('invalid terminal result', case))
    if wave=='pulse':
        cols.extend(['m_onset','onset','withdrawal'])
        if not ((frame.onset==T*ON)&(frame.withdrawal==T*OFF)).all():
            raise ValueError(('bad pulse support',case))
        for k,lo,hi in [('pre',0.,ON*T),('active',ON*T,OFF*T),('post',OFF*T,T)]:
            cols.extend(['m_'+k,'t_'+k])
            if not frame['t_'+k].between(lo,hi).all():
                raise ValueError(('invalid time window',case,k))
        np.testing.assert_allclose(frame.m,frame[['m_pre','m_active','m_post']].min(axis=1),
                                   rtol=1e-12,atol=0)
        location=np.zeros(len(frame),dtype=bool)
        for tag in ('pre','active','post'):
            location |= ((frame['m_'+tag]==frame.m)&(frame['t_'+tag]==frame.tmin)).to_numpy()
        if not location.all():
            raise ValueError(('minimum and its reported time disagree',case))
        if not ((frame.m_post<=frame.end_m*(1+1e-10)) &
                (frame.m_pre<=frame.m_onset*(1+1e-10)) &
                (frame.m_active<=frame.m_onset*(1+1e-10))).all():
            raise ValueError(('window misses a boundary',case))
    if (not np.isfinite(frame[cols]).all().all() or not frame.tmin.between(0,T).all()
            or not ((frame.m>0)&(frame.m<=frame.grid*(1+1e-10))).all()):
        raise ValueError(('invalid residuals',case))
    np.testing.assert_allclose(frame.norm,.2*T**(-rho),rtol=1e-12,atol=0)


def read(data, case):
    frame=pd.read_csv(io.BytesIO(data),dtype={'wave':str},float_precision='round_trip')
    validate(frame,case)
    return frame


def unpack():
    """Use a complete archive in an empty workspace. Never fill holes in old runs."""
    root=ROOT.parent
    batch=expected_batches()
    with zipfile.ZipFile(ROOT/'batches.zip') as z:
        if len(z.namelist())!=len(batch) or set(z.namelist())!=set(batch):
            raise ValueError('Archive members do not match the experiment design')
        for name,case in batch.items():
            path=root/name
            payload=z.read(name)
            read(payload,case)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as out:
                out.write(payload)


def validate_files(root=ROOT.parent):
    batch=expected_batches()
    actual={p.relative_to(root).as_posix() for d in ['round2/records','round2/checks/records']
            for p in (root/d).glob('*.csv')}
    if actual!=set(batch):
        raise ValueError(('missing or extra batches',set(batch)^actual))
    for name,case in batch.items():
        read((root/name).read_bytes(),case)


def pack():
    """Build the release archive only after validating both full runs."""
    validate_files()
    dest=ROOT/'batches.zip'
    tmp=dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(expected_batches()):
            item=zipfile.ZipInfo(name)
            z.writestr(item,(ROOT.parent/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(dest)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('unpack','pack','check'))
    action=parser.parse_args().action
    {'unpack':unpack,'pack':pack,'check':validate_files}[action]()
    print('Validated all 158 batches against the prescribed cases.')
