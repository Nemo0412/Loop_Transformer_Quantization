"""Stage pinned public files on a network-enabled host. No remote Python is executed here."""
import os,sys,json,shutil
from pathlib import Path
from huggingface_hub import hf_hub_download,snapshot_download
import pyarrow.parquet as pq

models={
    'loopedmoe8.8b':('IFM/LoopedLM-P1-moe-huginn-500b','f1321d5272a11348d5093ad7ab1d310eb9de2e11'),
    'rllama1.4b':('irafm-llm/Recurrent-Llama-3.2-1B','eefd08cd0caead1ea5db6cf62a06ccb69cf8d638'),
    'huginn3.5b':('tomg-group-umd/huginn-0125','bb6621b65e90b6a4b9b29ef88dc83866d450470c'),
    'think14':('ByteDance/Ouro-1.4B-Thinking','3aaa2224253a92ca45cf2e3d427c360e1ef9c93d'),
    'think26':('ByteDance/Ouro-2.6B-Thinking','f1edd81e7ac41355db670500ceaf204e0f73af68'),
    'ouro1.4b':('ByteDance/Ouro-1.4B','574fa66cb8bf5abdc979642d01cf2b79b16bfab1'),
    'ouro2.6b':('ByteDance/Ouro-2.6B','1ed04250da1a9936042725d302e81c8fa2ab5abd')
}
root=Path(os.environ['LOOPQUANT_DATA'])
root.mkdir(parents=True,exist_ok=True)
def stage(repo,sha,filename,name,columns,n):
    if name.endswith('.jsonl'):
        if (root/name).exists() and len((root/name).read_text().splitlines())==n: return
    elif (root/name).exists() and pq.ParquetFile(root/name).metadata.num_rows==n: return
    src=hf_hub_download(repo,filename,repo_type='dataset',revision=sha)
    table=pq.read_table(src,columns=columns)
    if len(table)!=n:
        raise ValueError((repo,filename,len(table),n))
    dest=root/name
    tmp=dest.with_suffix('.tmp')
    if name.endswith('.jsonl'):
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in table.to_pylist()))
    else:
        shutil.copyfile(src,tmp)
    tmp.replace(dest)
    print(dest,len(table))
for split,n in [('train',36718),('test',4358)]:
    stage('Salesforce/wikitext','b08601e04326c79dfdd32d625aee71d232d685c3',
          'wikitext-2-raw-v1/'+split+'-00000-of-00001.parquet','wt2_'+split+'.parquet',['text'],n)
if os.environ.get('GROUP')=='main':
    stage('EleutherAI/lambada_openai','900124bf3b8235c6daf21033af9948b3f07346c4','en/test/en.parquet','lambada_test.jsonl',['text'],5153)
else:
    stage('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main/test-00000-of-00001.parquet','gsm8k_test.parquet',['question','answer'],1319)
for name in sys.argv[1:] or models:
    repo,sha=models[name]
    path=root/'models'/name
    stamp=path/'revision'
    if stamp.exists() and stamp.read_text().strip()!=sha: raise ValueError(f'Unexpected revision in {path}')
    if not stamp.exists():
        print('Downloading',name,flush=True)
        snapshot_download(repo,revision=sha,local_dir=path,allow_patterns=['*.py','*.safetensors','*.json','*.txt'],max_workers=3)
    cfg=json.loads((path/'config.json').read_text())
    idx=path/'model.safetensors.index.json'
    files=set(json.loads(idx.read_text())['weight_map'].values()) if idx.exists() else {'model.safetensors'}
    assert sum((path/f).stat().st_size for f in files)>2_000_000_000
    if name.startswith(('ouro','think')): assert cfg['total_ut_steps']==4
    if name.startswith('looped'): assert (path/'tokenizer/tokenizer.json').exists()
    if not stamp.exists(): stamp.write_text(sha)
    print(name,sha,flush=True)
