"""Which correct sets are retained? Report and independently decode the real witnesses."""
from after import *
from sets import describe
from metrics import verify_packet
from guard import World
from itertools import chain
ORDER=('gain','same','loss','mixed')
def num(q,key):
    seq=Counter(r[key]for r in q)
    assert not(set(seq)-set(ORDER))
    return '/'.join(str(seq[x])for x in ORDER)
def verify(h):
    get=lambda f:rows('sets',h,f+'.csv')
    group=lambda f:blocks(get(f),['seed'])
    selected=group('outcomes');details=group('detail');cases=group('witness')
    recap={r['seed']:r for r in get('proof')}
    assert set(recap)==set(map(str,SEEDS[h]))
    for _,n,org in list_seeds(h):
        seed=str(n);p=recap[seed];base=REVIEW/'sets'/h/f'{seed}.zip'
        assert sha(base.read_bytes())==p['sha256']
        z,idx,read=read_track(base);old,_,data=read_track(org)
        with z,old:
            raw=lambda k:data('data/'+k)
            v=World(n,'first',raw);u=World(n,'machine',raw)
            verify_packet(z,idx,read)
            ways=selected[seed,];arr=details[seed,];words=cases[seed,]
            assert len(ways)==120 and len(arr)==480 and len(words)==int(p['witness'])
            assert len(gzip.decompress(read('intersection.gz')))==56*int(p['counts'])
            assert int(p['counts'])==64*len(arr)and int(p['comparisons'])==len(arr)
            assert len(read('directions.bin'))==130*480
            assert list(csv.DictReader(io.StringIO(read('witness.csv').decode())))==words
            inside=json.loads(read('pairs.json'));assert len(inside)==120
            for aa,bb in zip(inside,ways):
                assert all(str(value)==bb[k]for k,value in aa.items())
            q={}
            for a in arr:
                assert a['sign']==describe(int(a['gain_width']),int(a['loss_width']))
                for d in ('gain','loss'):
                    if int(a[d+'_width']):
                        q[a['pair'],a['context'],a['domain'],d]=int(a[d+'_width'])
            assert len(q)==len(words)
            logs=json.loads(read('costs.json'))
            assert len(logs)==int(p['deploy'])and len(idx)==5+3*len(logs)
            assert sum(k['inst']for k in logs)==int(p['inst'])
            answers={}
            for log in logs:
                k=log['id'];x=read(k+'.input');y=read(k+'/graph');r=json.loads(read(k+'/run.json'))
                assert log['input']==sha(x)==r['inputs'][0]and log['model']==r['checkpoint']and log['output']==sha(y)==r['output']['graph']
                assert r['probe']=='normal'and r['inputs'][1:]==4*[sha(b'')]
                count=0
                while x:
                    length=x[0];i=2*length;k=2+i
                    key=(log['key'],x[:k])
                    assert key not in answers
                    answers[key]=y[:i]
                    x=x[k:];y=y[i:];count+=1
                assert not y and count==log['cases']
            assert len(answers)==int(p['real'])
            used=set()
            for r in words:
                x=bytes.fromhex(r['input'])
                assert x[0]==len(r['l'])==int(r['length'])==q.pop((r['pair'],r['context'],r['domain'],r['side']))
                assert len(x)==2+2*x[0]and x[1]==v.k['cue'][int(r['c'])]
                human=[(v.k['left'].index(a),v.k['right'].index(b)) for a,b in struct.iter_unpack('BB',x[2:])]
                assert list(zip(map(int,r['l']),map(int,r['r'])))==human
                assert r['domain']=='all'or all(t in v.ban for t in human)
                if r['context']!='new':
                    a,b,y=[int(r[k][::-1])for k in ('l','r','truth')]
                    assert y==(a+b if r['c']=='0'else a-b)
                else:
                    z=0;y=[]
                    for lft,rgt in human:
                        a,b=u.k['u'][lft],u.k['v'][rgt]
                        if r['c']=='0':a,b=b,a
                        y.append(str(a^z));z^=int(b<5)
                    assert r['truth']==''.join(y)
                for role,key in [('a','left'),('b','right')]:
                    k=r[key],x;used.add(k)
                    output=answers[k]
                    assert r[role]==''.join(str(v.k['glyph'].index(b))for b in output[::2])
                    assert r[role+'_states']==''.join(map(str,output[1::2]))
                    assert (r[role]==r['truth'])==((r['side']=='gain')==(role=='a'))
            assert not q and used==set(answers)
    print('verified',h,len(recap),'seeds',sum(map(len,cases.values())),'directional witnesses',add(recap.values(),'real'),'native responses',flush=True)
def write_sets(phase,dest):
    H=groups(phase)
    records={h:rows('sets',h,'outcomes.csv')for h in H}
    meta=[r for h in H for r in rows('sets',h,'proof.csv')]
    sides={h:rows('sets',h,'witness.csv')for h in H}
    written=[]
    for h in H:
        for t in TASKS:
            flips=picked(records[h],kind='flip',task=t)
            assert len(flips)==4*len(SEEDS[h])
            for name,cases in [('全部',flips),('改判',picked(flips,revised=1))]:
                ties=[r for r in cases if float(r['diff'])==0.]
                written.append([BNAME[h],TNAME[t],name,len(cases),num(cases,'all'),num(cases,'held'),num(cases,'all_with_R'),
                  num(cases,'all_with_CL')if t=='math'else'—',len(ties),sum(r['all']!='same'for r in ties),sum(r['all_with_R']!='same'for r in ties)])
    p=['# 总分相同，哪些题只剩一条路径能做对',
       '[研究结论](FINDINGS.md) · [核查方案](../review/SETS.md) · [Rust 最短反例](../review/inclusion.rs) · [两路共同正确计数](../scripts/sets.py) · [全部结果](../review/sets) · [两路计数前提](RANGE.md)',
       '这是事后检查。对每个冻结检查点，取两个上下文中所有合法的 1 至 64 位输入，保留答对整题的集合。例如，甲能算对乙做对的所有题，另有至少一道乙做错的题，就称甲只多。若甲也丢掉任何一道乙能做对的题，就归为互有得失。两边的回答不同但都错，不计为能力差。每个输入都保留上下文标记，不允许用新任务的进步抵消旧任务退步。',
       '**每格四个数依次为只多 / 相同 / 只少 / 互有得失。** 全域列使用每位全部 100 个数对，留出列只用 22 个从未用于反馈的数对。加 R 在相应全域基础上另要求保住对方原来做对的延迟双问。加 CL 再要求保住对方的读取后计算。R 与 CL 只检查原试卷中的 160 组与 144 题。严格集合关系对极少数例外也敏感，和平均命中率回答不同问题。这里没有使用新的显著性标准。',
       '## 同一次决定，到训练结束究竟多会了什么',
       '把主 CRA 的 K 终局和只反转某一次决定的真实终局相对照。全部表示每人四次，改判只取个人经历使当次决定不同于长试训的情形。后三列的同分按原整题 L 或新任务 new_Mixed 的总分判断。末两列统计同分时，两条路径在完整的两种关系上、再含双问时能做对的题有所不同的次数。完整集合多出原考卷以外的输入，也包括另一上下文。不能据此推断原卷内两边一定做错了不同题。统计单位是同一批学习个体，每名个体的四次决定不独立。',
       md(['批次','课程','范围','决定','全域','留出','加 R','加 CL','原分同','全域异','加 R 异'],written)]
    snapshots=[]
    for h in H:
        for t in TASKS:
            q=picked(records[h],kind='branch',task=t)
            for n in (8,88,232,376):
                a=picked(q,step=n)
                assert len(a)==4*len(SEEDS[h])
                snapshots.append([BNAME[h],TNAME[t],n,len(a),num(a,'all'),num(a,'held'),
                                  *[num(a,'all_'+f)for f in (('add','sub')if t=='math'else('old','new'))]])
    p+=['## 同一次分叉的学习过程',
        '以第 232 步实际作出的决定为方向，在四个时点对两条路径分别计数。8 步和 88 步的模型还不知道以后的决定。376 步两路已经获得 A，均未使用 B 训练。双运算两侧依次为加、减，换课两侧依次为旧、新。晚换课的前两轮对新任务没有任何反馈，掩码全空时的相同输出不表示学会了新任务。',
        md(['批次','课程','步','决定','全域','留出','第一侧','第二侧'],snapshots)]
    shifted=[]
    for h in H:
        for name,rr in [('接触前',(0,1)),('接触后',(2,3))]:
            group=[x for x in picked(records[h],kind='flip',task='late')if int(x['round'])in rr]
            for scope,subset in [('全部',group),('改判',picked(group,revised=1))]:
                shifted.append([BNAME[h],name,scope,len(subset),num(subset,'all_new'),num(subset,'all_old'),num(subset,'R'),num(subset,'all_with_R')])
    p+=['## 在新任务还没有出现时作出的决定',
        '只看晚换课。前两轮均用旧任务，第三、四轮已经接触新任务。仍比较训练完的真实终局。接触前的反转可能经由后来几轮选择与权重更新影响结局，不意味当时已经知道未来的题型。',
        md(['批次','决定时段','范围','决定','新任务','旧任务','R','同时'],shifted)]
    for b in ('K','F'):
        data=[]
        for t in TASKS:
            for m in MODELS[1:]:
                for h in H:
                    peers=picked(records[h],kind='peer',task=t,budget=b,other=m)
                    assert len(peers)==len(SEEDS[h])
                    data.append([BNAME[h],TNAME[t],compact(m),num(peers,'all'),num(peers,'held'),num(peers,'R'),
                       num(peers,'all_with_R'),num(peers,'all_with_CL')if t=='math'else'—'])
        p+=[f'## {b}　与完整训练对照相比',
            '分子方向为主 CRA 对表中方法。这次比较每个体独立跑完相应对照的完整流程。R 列仅看记忆，最后两列才同时要求保住另一方法能解出的算题。直接 Transformer 依赖序列内连续状态，不适用于这里的离散闭包。',
            md(['批次','课程','对照','全域','留出','R','加 R','加 CL'],data)]
    w=[]
    for h in H:
        people=records[h]
        pairdata=blocks(sides[h],['seed','pair'])
        for t in TASKS:
            q=picked(people,task=t,kind='flip',revised=1)
            for row in q:
                diff=[x for x in pairdata[row['seed'],row['pair']]if x['domain']=='all']
                for item in diff:
                    name=item['context']
                    order=lambda value:value if name=='new'else value[::-1]
                    sym={'add':'＋','sub':'−','old':['＋','−'][int(item['c'])],'new':'→'}[name]
                    w.append([BNAME[h],TNAME[t],row['seed'],int(row['round'])+1,name,'主路'if item['side']=='gain'else'反转',
                              order(item['l'])+sym+order(item['r']),order(item['truth']),order(item['a']),order(item['b'])])
    p+=['## 历史改判后只剩一边能答对的最短实例',
        '每个改判按上下文和方向各给一个最短合法例子。只在两路能力确有差异时列出。加减采用普通书写顺序。新机器用两条解码输入序列，箭头分开左右侧，各自按先后顺序书写。原始匿名输入、原始状态及所有范围的结果保存在 witness.csv。答对集合不相同只能说明保留的能力有差异，不足以确定内部失误的唯一原因。']
    if w:p.append(md(['批次','课程','种子','轮','关系','答对方','两输入','应答','主路','反转'],w))
    else:p.append('本组没有这样的整题。')
    p+=['## 两套检查',
        'Rust 从共同起点追踪参照状态、甲方状态和乙方状态。寻找甲方独有的正确题时，只保留甲仍正确的前缀，乙一旦写错便进入吸收态。固定宽度算术要求最后没有溢出，遇到错位还须能补全合法输入。反向再查乙方独有的题。另一套计数只跟踪两方都对的前缀，按转移重数得到共同正确数，再与两路的逐宽计数相减。两套程序独立计算首个存在单方正确题的长度。',
        f"正式主张以[原始统计](REPORT.md)为准。本页使用 {len(meta)} 粒种子，{add(meta,'comparisons'):,} 组分上下文、分范围的检查，{add(meta,'counts'):,} 个长度计数，找到 {add(meta,'witness'):,} 个有方向的最短实例。同一输入、同一快照去重后，原冻结推理程序真实作答 {add(meta,'real'):,} 次，额外支出 {add(meta,'inst'):,} 条指令。新构造的反例均未交给训练程序，没有因此改变任何模型。"]
    writepage(Path(dest),'SETS',p)

if __name__=='__main__':
    mode,phase=sys.argv[1:3]
    if mode=='verify':
        for h in groups(phase):verify(h)
    elif mode=='report':write_sets(phase,sys.argv[3])
    else:raise ValueError(mode)
