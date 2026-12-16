import csv,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODELS=['ouro1.4b','ouro2.6b','think14','think26','rllama1.4b','huginn3.5b','loopedmoe8.8b']
LABEL=['Ouro 1.4B','Ouro 2.6B','Thinking 1.4B','Thinking 2.6B','R-Llama 1.4B','Huginn 3.5B','LoopedMoE 8.8B']
NAMES=['BF16','W4 RTN','W4 loop-cal','W4 loop-cal + late hi','W4 RTN + KV3 direct','full','full, 4-bit cache','full, weighted bits','full, weighted bits, 4-bit cache']
CONFIG={'ppl':[0,1,2,4,5,7],'gsm':[0,1,2,4,5,6,7,8]}
OUT=ROOT/os.getenv('LQ_SEVEN_OUT','results/seven')
CONFIG['lam']=CONFIG['ppl']
CONFIG['gsm']=[0,1,2,4,5,7,6,8]
def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(p)
def archive(m,key):
    return read(ROOT/'results'/m/(key+'.json'))
def file(m,k,i):
    return OUT/m/f'{k}_{i}.json'
def complete(d,k,n=None):
    if k=='ppl':
        return bool(d.get('nll')) and d.get('ppl',0)>0
    hits=d.get('hits' if k=='gsm' else 'lambada_hits',[])
    return len(hits)==(n or (200 if k=='gsm' else 1000)) and all(x in (0,1) for x in hits)

def get(m,k,i):
    for row in archive(m,'exp5_'+('gsm8k' if k=='gsm' else 'combined')).get('rows',[]):
        if row['config']==NAMES[i]:
            n=500 if k=='lam' and m not in ('ouro1.4b','think14') else None
            if complete(row,k,n):return row,'archive'
    path=file(m,k,i)
    row=read(path)
    return (row,'new') if row else ({},'-')
def done(m,k,i):
    row,source=get(m,k,i)
    return source=='archive' or complete(row,k)

def missing(m,k):
    assert m in MODELS
    return [i for i in CONFIG[k] if not done(m,k,i)]

def report():
    OUT.mkdir(exist_ok=True)
    audit=[['model','metric','config','source','n','value','revision']]
    md=['PPL / LAMBADA (%). Window and example counts vary by row. Compare within a model.',
        'GSM8K uses the first 200 examples. LoopedMoE historical revision unverified. Newly filled cache-4 cells use IFM 500B.','']
    def emit(name,rows):
        tmp=OUT/(name+'.tmp')
        with tmp.open('w',newline='') as f:csv.writer(f).writerows(rows)
        tmp.replace(OUT/(name+'.csv'))
    def show(name,rows,title):
        emit(name,rows)
        md.extend(['## '+title,''])
        for j,row in enumerate(rows):
            md.append('| '+' | '.join(str(x) if x!='' else '-' for x in row)+' |')
            if j==0:md.append('|'+'---|'*len(row))
        md.append('')
    main=[['Model','T','Windows','LAMBADA n']+[NAMES[i] for i in CONFIG['ppl']]+['Cache bits']]
    gsm=[['Model']+[NAMES[i] for i in CONFIG['gsm']]]
    for m,label,T in zip(MODELS,LABEL,[4,4,4,4,32,32,8]):
        values={}; counts={}
        for k,ids in CONFIG.items():
            ns=set()
            for i in ids:
                row,source=get(m,k,i)
                seq=row.get(dict(ppl='nll',lam='lambada_hits',gsm='hits')[k],[])
                val=''
                if source=='archive' or complete(row,k):
                    val=('%.2f'%row['ppl'] if k=='ppl' else '%.1f'%(100*sum(seq)/len(seq)))
                    ns.add(len(seq))
                values[k,i]=val
                audit.append([m,k,NAMES[i],source,len(seq),val,row.get('revision','')])
            assert len(ns)<=1,(m,k,ns)
            counts[k]=next(iter(ns),'')
        pairs=[' / '.join([values['ppl',i] or '-',values['lam',i] or '-']) for i in CONFIG['ppl']]
        b=get(m,'ppl',5)[0].get('kv_avg_bits')
        main.append([label,T,counts['ppl'],counts['lam']]+pairs+['%.2f'%b if b else ''])
        gsm.append([label]+[values['gsm',i] for i in CONFIG['gsm']])
    show('slide24',main,'Slide 24   WikiText-2 PPL / LAMBADA (%)')
    show('slide27',gsm,'Slide 27   GSM8K (%)')
    emit('audit',audit)
    msg='\n'.join(md)
    (OUT/'tables.md').write_bytes(msg.encode())
    print(msg)
if __name__=='__main__':
    if sys.argv[1:2]==['missing']:
        print(*missing(*sys.argv[2:]))
    elif sys.argv[1:2]==['plan']:
        for m in MODELS: print(m,{k:missing(m,k) for k in CONFIG})
    else:report()
