"""Run the same three tasks from the prepared CSVs (no mapping file needed)."""
from pathlib import Path
import argparse,json
import pandas as pd
from experiment_core import TASKS,evaluate,tables
p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('data_private'));p.add_argument('--out-dir',type=Path,default=Path('results'));a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
results={}; metrics=[]; folds=[]
for name,spec in TASKS.items():
    task=evaluate(pd.read_csv(a.data_dir/spec['file'],encoding='utf-8-sig'),name);results[name]=task
    m,f=tables(task,name);metrics.append(m);f.insert(0,'task',name);folds.append(f)
pd.concat(metrics,ignore_index=True).to_csv(a.out_dir/'metrics.csv',index=False,encoding='utf-8-sig')
pd.concat(folds,ignore_index=True).to_csv(a.out_dir/'folds.csv',index=False,encoding='utf-8-sig')
(a.out_dir/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print(pd.concat(metrics,ignore_index=True).to_string(index=False))
