"""Bind independent replay signatures and summary counts to every archived output key."""
from publication import *
from panel import jobname,jobs,probes
from replay import PORT,OLD
from metrics import verify_packet
def archive_check(h,s,path,check_demo=True):
    archive=sha(path.read_bytes())
    logs=ROOT/'review'/h/str(s)
    proof=json.loads((logs/'manifest.json').read_bytes())
    assert proof['archive']==archive and proof['replay']==hashes(PORT)and proof['legacy']==hashes(OLD)
    assert proof['panel']==sha((ROOT/'cfg/panel.json').read_bytes())
    stats=ROOT/'evidence'/h/str(s)
    ci=json.loads((stats/'verified.json').read_bytes())
    assert ci['resources']==219 and ci['scores']==1491 and ci['inversions']==12
    test=load(stats/'independent.csv')
    assert len(test)==1 and test[0]['seed']==str(s)
    pack=ROOT/'review/paired'/h/str(s)
    sides=json.loads((pack/'proof.json').read_bytes())
    assert sides['raw']==archive and sides['archive']==sha((pack/'prefix.zip').read_bytes())
    z,idx,get=read_track(pack/'prefix.zip')
    with z:
        verify_packet(z,idx,get)
        before={k:v for k,v in idx.items()if k.endswith('.ckpt')or k.endswith('evidence.json')}
        assert len(before)==297
        assert sha(dump(before))==(pack/'pre.sha256').read_text()
        assert sides['predictions']==288 and sides['derived']['checked']==2208
    counter=Counter()
    list0=load(logs/'verified.csv')
    assert [tuple(x[j] for j in ('budget','method','mode'))for x in list0]==[(b,m,'retrain')for b,m in jobs()]+[(b,primary(t),'resume') for b in C['budgets'] for t in TASKS]
    by_dir=defaultdict(dict)
    z,idx,get=read_track(path)
    with z:
        for name,v in idx.items():
            if name.startswith(('readout/','jobs/')):
                section,key,detail=name.split('/',2);by_dir[section,key][detail]=v
        for row in list0:
            assert int(row['seed'])==s
            b,m,mode=[row[k]for k in ('budget','method','mode')]
            cont=mode=='resume';key=jobname(b,m)
            required={}
            for name,v in by_dir['jobs',key].items():
                if name in ('fit.json','audit'):continue
                if cont and (name.startswith(('r0/','r1/'))or name in ('warm.ckpt','point0.ckpt','point1.ckpt','loss.json')):continue
                required['jobs/'+key+'/'+name]=v
            checkpoints=sum(name.endswith('.ckpt')for name in required)
            assert required['jobs/'+key+'/final.ckpt'][0]==row['deployed']
            n=len(required)
            reads=0;size=0
            for name,v in by_dir['readout',key].items():
                if cont and name.startswith(('warm/','point0/','point1/')):continue
                if name.endswith('/run.json'):
                    reads+=1;continue
                required['readout/'+key+'/'+name]=v
                size+=v[1]
            assert sha(dump(required))==row['signature'],(s,m,b,mode)
            amounts=dict(reads=reads,train_files=n,checkpoints=checkpoints,prediction_files=len(required)-n,prediction_bytes=size)
            for name,v in amounts.items():
                assert int(row[name])==v
                counter[mode+'_'+name]+=v
            counter[mode]+=1
        if check_demo and s==SEEDS[h][0]:
            folder=ROOT/'models'/h;ui=ROOT/'demo/cra-horizon-demo'
            align=load(folder/'checkpoints.csv')
            files=sorted(folder.glob('*/*/proof.json'))
            assert len(files)==len(align)==14
            for r in files:
                q=json.loads(r.read_bytes());assert q['seed']==s and q['cli']==sha(ui.read_bytes())
                assert get(q['entry'])==(r.parent/'model.ckpt').read_bytes()
                samples=sp.run([ui,r.parent,r.parent/'questions.jsonl'],capture_output=True,check=True)
                assert [json.loads(t)for t in samples.stdout.splitlines()]==[json.loads(t)for t in (r.parent/'output.jsonl').read_bytes().splitlines()]
                assert q['exact']and q['repeated']
                counter['demo']+=1
                counter['demo_items']+=sum(q.get(k,0)for k in ['graph','events','compound','far','distant'])
    assert counter['retrain']==219 and counter['resume']==6 and counter['retrain_reads']==1491
    return dict(batch=h,seed=s,sha256=archive,bytes=path.stat().st_size,files=len(idx),truth_groups=int(test[0]['groups']),
       truth_values=int(test[0]['checked']),decisions=ci['choices'],errors=ci['errors'],extra_branch_bytes=sides['bytes'],
       extra_branch_seconds=sides['seconds'],extra_predictions=sides['predictions'],extra_values=sides['derived']['checked'],
       demo=counter.pop('demo',0),demo_items=counter.pop('demo_items',0),**counter)
def receipt(phase,target):
    grouped={}
    for h in groups(phase):
        row=[archive_check(h,s,f)for _,s,f in list_seeds(h)]
        grouped[h]={k:sum(v[k]for v in row)for k in row[0].keys()-{'batch','seed','sha256'}}
        table(target/(h+'.csv'),row)
        print('certified',h,grouped[h]['retrain'],grouped[h]['resume'],grouped[h]['retrain_reads'],grouped[h]['demo_items'],flush=True)
    return grouped
def render(phase,out,base):
    batches=groups(phase)
    def totals(h):
        rows=load(base/(h+'.csv'))
        assert [int(r['seed'])for r in rows]==SEEDS[h]
        return {k:sum(float(z[k])for z in rows)for k in rows[0].keys()-{'batch','seed','sha256'}}
    a={h:totals(h)for h in batches}
    units=[(h,t)for h in batches for t in ('retrain','resume')]
    counts=md(['批','模式','完整路径','训练文件','检查点','推理组','预测文件','预测字节'],[
        [BNAME[h],'重训' if t=='retrain'else'续训',pretty(a[h][t],0),*[pretty(a[h][t+'_'+k],0)for k in ('train_files','checkpoints','reads','prediction_files','prediction_bytes')]]
        for h,t in units])
    checks=md(['批','原始 ZIP GiB','逻辑文件','决策记录','独立评分组','复核数值','中间分支预测','分支复核值','CLI 题与问句'],[
      [BNAME[h],pretty(v['bytes']/2**30,3),*[pretty(v[k],0)for k in ('files','decisions','truth_groups','truth_values','extra_predictions','extra_values','demo_items')]]for h,v in a.items()])
    textfile(out/'REPRODUCTION.md',f"""# 复现与验证

[研究报告](REPORT.md) · [入口和命令](../README.md) · [文件格式](FORMAT.md) · [核对代码](../scripts/provenance.py)

## 固定项

正式两批各 20 个预登记种子。3 个开发种子均单列。每粒种子有 219 个拟合和 1,491 组推理。这里的拟合数量含两种预算、历史方法、三类课程、禁用和知情对照及终局反转。它不表示一个体同时考察了 219 个候选。相同协议、硬件与依赖下的独立种子复核不能代表外部团队或跨平台复现。

- 冻结摘要为 {sha((ROOT/'cfg/freeze.sha256').read_bytes())}，覆盖 351 项。见[封存时间](../logs/freeze.log)与[明细](../cfg/freeze.sha256)。
- 工程验证把 [30 个文件的补丁](../integration/cra-general-horizon.patch) 应用于原仓库的临时源码副本。摘要为 {sha((ROOT/'integration/cra-general-horizon.patch').read_bytes())}。以 [port-deploy.log](../logs/port-deploy.log) 为实际部署依据。带有较早 final 字样的开发日志对应此前修订，不作为本轮二进制依据。
- 训练和推理的原始计费记录保留。外部评分、封包、复核、额外推理和单点反转有单独开销，不作为选择器可用算力。约束训练内四轮更新、决策和预算的是 [Rust 驱动](../src/bin/horizon.rs)。动态预算重跑会受硬件影响，能精确重建的对象是已存的训练时钟与尾部步数。

## 重新训练和从第二轮恢复

{counts}

新版本用完整仓库副本上的独立构建，006 和 007 沿用各自的移植程序。重训从配对初值、四个已暴露材料文件和既定的尾部步数开始，不传入结构答案、选择历史或检查点。另在每个个体的三种课程和两种预算中各恢复一次主法，从第二轮结束后的 life.bin 出发。之后的承诺、优化器状态、完整终态和所有可用时点的预测都要与原运行相同。

训练文件列含检查点，续训不重复核对中断以前的文件。程序核对可重建部分的逐字节摘要，单独比较包含时钟的记录里的确定性字段。实测秒数、硬件计数、进程内存等不要求重放相同。每个比较清单的签名又从原 ZIP 的索引按应有路径独立重建，避免只比对最终文件。

## 评分和补充分析

{checks}

- 评分读取完整 ZIP，校验顺序、暴露材料、旧题保留、分支选择、图结构、预算和所有模型原始预测。外部 Rust 核算器独立重建数值、符号及人工机器真值。训练材料自身的 seen 诊断不包含在独立评分组中。每种子这部分 1,300 组、8,454 个复核值，并非所有表格字段都由第二个评分器生成。
- 每包重算并保存错误索引。独立代码按时间揭示历史，重新解线性问题和预测，复核所有单点反转。开发时的时序扰动只测试因果隔离，见[负对照](../logs/final-gates.log)。
- [分支重建](../review/PLAN.md)使用原生训练器和每轮之前的共同起点。额外分支复核总用时 {pretty(sum(x['extra_branch_seconds']for x in a.values()),1)} 秒，派生归档 {pretty(sum(x['extra_branch_bytes']for x in a.values())/2**20,1)} MiB。第 88 步原运行没有单独存优化器，只核对实际预测和后续状态，不能主张那个时刻所有隐藏值单独得证。
- 历史作用和状态覆盖由补充清单分别锁定，见[历史](../review/influence.sha256)、[分支](../review/prefix.sha256)、[覆盖与推理](../review/extension.sha256)。这些项目对主结论没有替换权。
- [独立统计实现](../scripts/stat_audit.py)从逐种子表重算配对差、均值、样本标准差、10,000 次同序重采样、精确符号交换、Holm 校正与通过判定。每批核对 K 的 173 行和 F 的 143 行。每个种子的四次决定先在个体内汇总。不能把题数、位置数、读出点或反转次数当作独立样本量。
- [推理示例](../models)每批按登记次序取第一个个体，共 14 个方法和课程组合。CLI 与原评测对直接数学、记忆、读取后计算及可用扩展卷逐字节一致，另测重问、非法输入、读写选择和恢复。

## 证据索引

{' · '.join(f'[{BNAME[h]}封包和复现清单](../review/packets/{h}.csv)'for h in batches)} · [原始记录](../raw/experiments/2027.01.01_长期选择_CRAN-B-270101-001) · [开工核查](../logs/before.log) · [收尾核查](../logs/parents-after.log)

原仓库相对 001 清单少 61 个已识别的旧调试编译文件，工作开始前即存在。其余源码、Git 引用、旧试验和 UCB 逐项核查。此轮没有把补丁施加到原仓库。SHA-256 和本机时间提供一致性记录，不具备第三方时间戳效力。
""")
if __name__=='__main__':
    if sys.argv[1]=='check':receipt(sys.argv[2],Path(sys.argv[3]))
    elif sys.argv[1]=='report':render(sys.argv[2],Path(sys.argv[3]),ROOT/'review/packets')
    else:raise ValueError(sys.argv[1])

