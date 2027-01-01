"""Comparisons registered before opening either ranked cohort. Fractions, not percent."""
from panel import *
def hypotheses():
    out=[]
    def add(group,taskname,metrics,methods,margin=0,direction=1):
        t=taskname
        for metric in metrics:
            for m in methods:
                out.append([group,t,metric,label(t,m),margin,direction])
    add('history','math',['L'],['Locked-Mean','Locked-Trace','Inherited-Mean','Inherited-Trace','E-Mean','E-Trace','Adaptive007','Speed007','LongContrast@Free','LongContrast@ScopeHold','LongContrast@ScopeQuick'])
    tf=['Tf'+tag+'LongContrast@'+kind for tag in ('','Prior') for kind in ('ScopeDelayed','Free','ScopePost')]
    frozen=['LongContrast@Free','LongContrast@ScopePost']
    quick='LongContrast@ScopeQuick'
    post='LongContrast@ScopePost'
    for t in TASKS:
        same=t=='math'
        for group,margin in [('parity',.02),('superiority',0)]:
            add(group,t,['L','X'] if same else ['new_Mixed'],tf,margin)
        add('protection',t,['H3','L','R'] if same else ['old_H3','old_L','R'],
            (['Locked-Trace','Inherited-Trace','Adaptive007']if same else[])+frozen,.02)
        add('own_history',t,['L'if same else 'new_Mixed'],[quick,post,'LongContrast@ScopeDelayShuffled','LongContrast@ScopeDelayFrozen','LongContrast@ScopeDelayNegated'])
        # on-policy comparisons on identical branches, before a different pick alters later history
        add('forecast',t,['B_regret'],['vote-Quick','vote-Post'],direction=-1)
        add('forecast',t,['B_mse'],['vote-Post'],direction=-1)
        add('terminal',t,['L','X','R','CL']if same else['new_Mixed','old_L','R'],
            ['flip-each','single-Quick','single-Post'])
        add('separation',t,['L'if same else 'new_Mixed'],['Long@ScopeDelayed','LongContrast@Delayed','MidContrast@ScopeDelayed'])
        add('shared_memory',t,['R','CL']if same else['R'],tf)
    return out
if __name__=='__main__':
    from collections import Counter
    tests=hypotheses()
    for g,t,k,m,margin,sign in tests:
        assert m in names('K',t) or g in ('forecast','terminal')
    print(Counter(v[0] for v in tests))
    write(ROOT/'cfg/tests.json',dump(tests))

