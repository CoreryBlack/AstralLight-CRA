"""Diagnose readout vs. transition errors from the deployed graph. Read-only."""
from switch import *
def align(s,get,alt=False):
    world=World(s,'first',get)
    if alt:
        m=World(s,'machine',get)
        g='later' if alt=='late' else 'alternate'
        world.pool=list(records(get(g+'/pool')))
        world.responses=list(chunks(get(g+'/feedback'),4))
        world.observed=[real(v.w,v.k,u)[1]for u,v in zip(world.pool,[world]*512+[m]*512)]
    else:
        a=json.loads(get('course/order'))
        for name in ['pool','responses','observed']:
            old=getattr(world,name);setattr(world,name,[old[i]for i in a])
    return world
def read_training(s,get,pred,alt=False,known=None):
    if known is None:
        v=align(s,get,alt);d=facts(v,len(v.pool));a=canonical(v,d,d['history'])
    else:v,a=known
    total,hits,add=counts()
    assert len(pred)==8192
    for i,(seq,raw,y)in enumerate(zip(v.observed,chunks(pred,8),v.responses)):
        now=0;c=v.k['cue'].index(v.pool[i][0]);prefix='old'if i<512 else'new'
        add(prefix+'_train_exact',raw[::2]==y)
        for j,(u,st,o)in enumerate(zip(seq,chunks(raw,2),y)):
            sym,nu=st
            t=a[c*10+nu];b=a[c*10+now]
            add(prefix+'_train_positions',sym==o)
            if j<3:
                add(prefix+'_train_inner',sym==o)
                add(prefix+'_train_state',t==u[4])
                if b==u[2]and t==u[4]:add(prefix+'_train_given',sym==o)
            now=nu
    return stats(total,hits)
if __name__=='__main__':
    for s in SEEDS['dev']:
        get=lambda k:(ROOT/'tmp'/str(s)/'data'/k).read_bytes()
        for p in sorted((ROOT/'tmp/devFutureSwitch').glob(str(s)+'-*LongJointScopeTemporal')):
            pred=(p/'exam/graph').read_bytes()
            r=read_training(s,get,pred,True)
            print(p.name,*(f'{k}={v:.4f}'for k,v in r.items()if 'new_'in k),flush=True)
