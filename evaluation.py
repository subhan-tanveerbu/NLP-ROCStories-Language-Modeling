"""Common evaluation utilities and result-table starter."""
import json, math
from pathlib import Path
import pandas as pd
from statistical_lm import CountLanguageModel

def load_sequences(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def evaluate_count_models(processed='processed',out='results'):
    root=Path(processed); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    tr=load_sequences(root/'train.jsonl'); te=load_sequences(root/'test.jsonl'); rows=[]
    configs=[('Chain Rule',1,True),('Bigram',2,False),('Trigram',3,False),('4-gram',4,False)]
    for name,order,full in configs:
        for smooth in ['none','add_k']:
            lm=CountLanguageModel(tr,order=order,smoothing=smooth,k=.1,full_history=full)
            ppl,z=lm.perplexity(te); a1,a5=lm.accuracy(te)
            rows.append({'model':name+(' unsmoothed' if smooth=='none' else ' add-k'),'context': 'full' if full else order-1,'parameters':'N/A','training_seconds':'N/A','test_perplexity':ppl,'zero_probability_rate':z,'top1_accuracy':a1,'top5_accuracy':a5})
    pd.DataFrame(rows).to_csv(out/'statistical_results.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': evaluate_count_models()
