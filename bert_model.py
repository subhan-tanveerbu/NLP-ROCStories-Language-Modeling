"""DistilBERT masked-language-model fine-tuning on ROCStories."""
import argparse, os
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset-dir',default='dataset'); p.add_argument('--output-dir',default='bert_finetuned'); p.add_argument('--model',default='distilbert-base-uncased'); p.add_argument('--epochs',type=int,default=2); p.add_argument('--limit',type=int,default=40000); a=p.parse_args()
    paths=[os.path.join(a.dataset_dir,n) for n in ['train-00000-of-00001.parquet','validation-00000-of-00001.parquet']]
    frames=[pd.read_parquet(x) for x in paths]; texts=[]
    for df in frames:
        if 'text' in df: texts.extend(df.text.dropna().astype(str).tolist())
        else: texts.extend((df.prompt.fillna('').astype(str)+' '+df.continuation.fillna('').astype(str)).tolist())
    texts=texts[:a.limit]; tokenizer=AutoTokenizer.from_pretrained(a.model); model=AutoModelForMaskedLM.from_pretrained(a.model)
    ds=Dataset.from_dict({'text':texts}).train_test_split(test_size=.1,seed=42)
    def tok(batch): return tokenizer(batch['text'],truncation=True,max_length=128)
    tokenized=ds.map(tok,batched=True,remove_columns=['text']); collator=DataCollatorForLanguageModeling(tokenizer=tokenizer,mlm=True,mlm_probability=.15)
    args=TrainingArguments(output_dir=a.output_dir,eval_strategy='epoch',save_strategy='epoch',learning_rate=5e-5,per_device_train_batch_size=8,per_device_eval_batch_size=8,num_train_epochs=a.epochs,weight_decay=.01,logging_steps=100,load_best_model_at_end=True,report_to='none')
    trainer=Trainer(model=model,args=args,train_dataset=tokenized['train'],eval_dataset=tokenized['test'],data_collator=collator,tokenizer=tokenizer)
    trainer.train(); trainer.save_model(a.output_dir); tokenizer.save_pretrained(a.output_dir); print(trainer.evaluate())
if __name__=='__main__': main()
