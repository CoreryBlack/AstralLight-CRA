"""Offline, self-contained, mean and individual learning-curve browser."""
from publication import *
GRID=['warm','point0','point1','point2','point3','final']
LABELS=['CRA 延迟','CRA 长试训','CRA 短判','CRA 固定图','TF 同图','TF 写前键','TF 直接']
COLORS=['#007461','#8255B4','#637583','#CB6C26','#2164B0','#AF3B65','#756458']
KEYLIST={'math':['L','H3','Mixed','R','Near'],'switch':['new_Mixed','new_H3','old_L','old_H3','R','Near']}
KEYLIST['late']=KEYLIST['switch']
def slim(v):return None if v is None else round(float(v),8)
def lines(d):
    result={}
    episodes=load(ROOT/'review/crossover'/d.phase/'records.csv')
    trials={(r['batch'],r['seed'],r['task'],int(r['round'])-1):r for r in episodes if r['student']==MAIN}
    def hits(h,t,v):
        counts=trials[h,v['seed'],t,int(v['round'])]
        n=int(counts['n'])
        by=[[int(counts[f'{arm}_{step}'])for step in (8,88,232,376)] for arm in ('base','edit')]
        for k,step in enumerate((8,88,232,376)):
            assert abs((by[1][k]-by[0][k])/n-float(v['gap_'+str(step)]))<1e-10
        return [n,*by]
    for h in d.batches:
        points=blocks(d.trajectories[h],['budget','method','seed'])
        unit=dict(label=BNAME[h],seeds=list(map(str,SEEDS[h])),curves={},final={},log={},seen={},evidence={})
        for t in TASKS:
            for b in ('K','F'):
                task=b+'-'+t;graphs={};end={};look={}
                for i,m in enumerate(PLOT_NAMES):
                    rows=[points[b,label(t,m),str(s)]for s in SEEDS[h]]
                    for r in rows:
                        assert [y['point']for y in r]==GRID
                        v=[int(y['seen'])for y in r]
                        assert unit['seen'].setdefault(t,v)==v
                    for key in KEYLIST[t]:
                        values=graphs.setdefault(key,[[]for _ in LABELS])
                        values[i]=[[slim(r[key])for r in x]for x in rows]
                    for key in (['L','X','H3','R','CL','XR','instructions','tail']if t=='math'else['new_Mixed','new_H3','old_L','old_H3','R','instructions','tail']):
                        end.setdefault(key,[[]for _ in LABELS])[i]=[slim(x)for x in d.indiv(h,t,key,m,b)]
                for method in [*PEERS,*MIRROR]:
                    for k in ['L','X'] if t=='math'else ['new_Mixed']:
                        for group in ('parity','superiority','own_history','history'):
                            q=d.pair.get((h,b,group,t,k,label(t,method)))
                            if q:look.setdefault(k,[]).append([compact(method),group,*[slim(q[i])for i in ('difference','lo','hi','holm')],q['decision']])
                unit['curves'][task]=graphs;unit['final'][task]=end;unit['evidence'][task]=look
            unit['log'][t]=[{
                's':r['seed'],'i':int(r['round']),'b':r['before'],'e':r['alternative'],'route':r['selected'],'trials':hits(h,t,r),
                **{k:slim(r[k])for k in ('quick','post','chosen','fast_score','late_score','forecast','b_actual',
                     'gap_8','gap_88','gap_232','gap_376','terminal_value','terminal_flipped','terminal_gap',
                     'b_new','b_old','b_wm','b_wm_old')}}for r in d.addon(h,t,'contrasts')]
        result[h]=unit
    return result
def svg(dataset):
    width=1392;height=1225;body=[]
    def rect(x,y,w,h,fill,r=0):body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')
    def text(x,y,content,sz=16,tone='#173037',weight=400,align='start'):
        body.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{sz}" font-weight="{weight}" fill="{tone}">{escape(str(content))}</text>')
    def path(points,c,w,style=''):
        val=' '.join(f'{x:.2f},{y:.2f}'for x,y in points)
        body.append(f'<polyline points="{val}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" {style}/>')
    def dot(x,y,c,rad):
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{c}" stroke="white" stroke-width="1.3"/>')
    def avg(graph,j):return [mean(x)for x in zip(*graph[j])]
    lines=[0,1,3,4,5]
    rect(0,0,width,height,'#F4F6F4',15)
    text(52,53,'陌生题与记忆在训练中怎样变化',32,weight=650)
    text(1340,48,'CRA   /   008      +      K',15,'#59716F',600,'end')
    text(52,87,'每个点均为独立读出。横轴按检查点排列，纵轴为答对比例。最后一段只继续训练，没有新反馈。',18,'#526861')
    for u,j in enumerate(lines):
        x=58+u*233
        path([(x,128),(x+38,128)],COLORS[j],3.5);dot(x+19,128,COLORS[j],5)
        text(x+53,134,LABELS[j],18,COLORS[j],600)
    titles=[('math','L','连续进借位整题','L'),('switch','new_Mixed','早换课 · 新机器混合长题','new_Mixed'),
        ('late','new_Mixed','晚换课 · 新机器混合长题','new_Mixed'),('math','R','延迟双问全对','R')]
    for b,cohort in enumerate(dataset.values()):
        base_x=48+661*b
        text(base_x,183,cohort['label']+'   /   '+str(len(cohort['seeds']))+' 个体均值',20,weight=600)
        for q,(task,name,description,k) in enumerate(titles):
            base_y=202+q*244
            rect(base_x,base_y,635,231,'#FFFFFF',13)
            text(base_x+24,base_y+32,description,18,weight=600)
            text(base_x+608,base_y+31,k,14,'#69817D',500,'end')
            x=lambda a:base_x+81+a*99.0
            y=lambda p:base_y+190-131*p
            rect(x(4),y(1)-5,x(5)-x(4),141,'#F0F4F1')
            for v in [0,.5,1]:
                path([(x(0),y(v)),(x(5),y(v))],'#CFDCD9',1)
                text(base_x+63,y(v)+5,str(round(100*v))+'%',14,'#627874',400,'end')
            for i,v in enumerate(['初学','第 1 轮','第 2 轮','第 3 轮','第 4 轮','终局']):
                text(x(i),base_y+216,v,14,'#526861',500,'middle')
            chart=cohort['curves']['K-'+task][name]
            for j in reversed(lines):
                seq=avg(chart,j)
                style={1:'stroke-dasharray="6 4"',3:'stroke-dasharray="2 4"',4:'stroke-dasharray="12 4"',5:'stroke-dasharray="6 4 2 4"'}.get(j,'')
                path([(x(i),y(a))for i,a in enumerate(seq)],COLORS[j],3.4 if j==0 else 2.35,style)
                for i,a in enumerate(seq):dot(x(i),y(a),COLORS[j],4.65 if not j else 3.45)
    text(52,1201,'相同位置的线可能重叠。完整曲线、每个种子和选择反转记录均在同目录的 explorer.html。',17,'#526861')
    return '<svg xmlns="http://www.w3.org/2000/svg" width="1392" height="1225" viewBox="0 0 1392 1225" font-family="PingFang SC,Microsoft YaHei,sans-serif" role="img" aria-label="主检验及独立复核的整题和双问记忆曲线">'+''.join(body)+'</svg>'
def chart(phase,output):
    d=Paper(phase,output);result=lines(d)
    template=(ROOT/'review/explorer.template').read_text()
    blob=json.dumps(dict(data=result,methods=LABELS,colors=COLORS),separators=(',',':'),ensure_ascii=False,allow_nan=False)
    assert '</'not in blob
    d.send('explorer.html',template.replace('/*ARCHIVE*/',blob))
    d.send('figures/learning.svg',svg(result))
    print(d.n,'seeds per condition, dashboard bytes',len(blob.encode()))
if __name__=='__main__':chart(sys.argv[1],sys.argv[2])

