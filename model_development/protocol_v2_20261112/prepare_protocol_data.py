"""Create a NEW train/valid prompt version, never changing source data or completions."""
import argparse,csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('data/local/aci-bench')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    protocol=json.loads((HERE/'generation_protocol.json').read_text())
    out=args.output_dir.resolve();out.mkdir(exist_ok=False)
    report={}
    for split,n in [('train',67),('valid',20)]:
        with (ROOT/'data'/f'{split}.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        old=[json.loads(l) for l in (ROOT/'finetune_data'/f'{split}.jsonl').read_text().splitlines()]
        assert len(rows)==len(old)==n
        records=[]
        for row,previous in zip(rows,old):
            assert previous['completion']==row['note']
            assert previous['prompt']==protocol['original_training_instruction']+row['dialogue']
            records.append({'prompt':protocol['user_instruction']+row['dialogue'],'completion':row['note']})
        path=out/f'{split}.jsonl'
        with path.open('x',encoding='utf-8') as f:
            for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        report[split]={'records':n,'completion_unchanged':True,'dialogue_unchanged':True,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    with (out/'preparation_manifest.json').open('x') as f:json.dump({'protocol':protocol['protocol_id'],'splits':report,'test1_accessed':False},f,indent=2)
    print(json.dumps(report,indent=2))
