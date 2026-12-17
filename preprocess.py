"""ROCStories preprocessing pipeline for the NLP Complex Computing Assignment."""
from __future__ import annotations
import argparse, json, re, unicodedata, random
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

SPECIAL = ["<PAD>", "<UNK>", "<s>", "</s>"]
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
HTML_RE = re.compile(r"<[^>]+>")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", re.I)

def clean_text(text: str, lowercase: bool = True) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" URLTOKEN ", text)
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    # Replace emoji/symbols not useful to this English story corpus with spaces.
    text = re.sub(r"[^\w\s.,!?;:'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if lowercase: text = text.lower()
    return text

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text)

def load_parquet_files(dataset_dir: Path) -> list[str]:
    files = [dataset_dir / n for n in ["train-00000-of-00001.parquet", "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet"]]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset file(s):\n" + "\n".join(missing) + "\nDownload all three ROCStories parquet files into dataset/.")
    docs = []
    for path in files:
        df = pd.read_parquet(path)
        if "text" in df.columns:
            docs.extend(df["text"].dropna().astype(str).tolist())
        elif {"prompt", "continuation"}.issubset(df.columns):
            docs.extend((df["prompt"].fillna("").astype(str) + " " + df["continuation"].fillna("").astype(str)).tolist())
        else:
            raise ValueError(f"Unsupported columns in {path.name}: {list(df.columns)}")
    return docs

def split_documents(docs, seed=42):
    # Assignment requires an 80/10/10 split. Recombine the provided official splits,
    # then make a deterministic random split before fitting the vocabulary.
    train, temp = train_test_split(docs, test_size=0.20, random_state=seed, shuffle=True)
    valid, test = train_test_split(temp, test_size=0.50, random_state=seed, shuffle=True)
    return train, valid, test

def stem_lemma_demo(words):
    try:
        from nltk.stem import PorterStemmer, WordNetLemmatizer
        from nltk.corpus import wordnet
        stemmer, lemmatizer = PorterStemmer(), WordNetLemmatizer()
        rows=[]
        for w in words[:20]:
            try: lemma=lemmatizer.lemmatize(w, wordnet.NOUN)
            except LookupError: lemma=lemmatizer.lemmatize(w)
            rows.append({"word":w,"stem":stemmer.stem(w),"lemma":lemma})
        return rows
    except Exception:
        return [{"word":w,"stem":"(install/download NLTK data)","lemma":"(install/download NLTK data)"} for w in words[:20]]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset-dir',default='dataset'); ap.add_argument('--output-dir',default='processed'); ap.add_argument('--unk-threshold',type=int,default=2); ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args(); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    docs=load_parquet_files(Path(a.dataset_dir)); train_docs,val_docs,test_docs=split_documents(docs,a.seed)
    def prep(ds): return [tokenize(clean_text(x)) for x in ds]
    train,val,test=map(prep,(train_docs,val_docs,test_docs))
    counts=Counter(w for s in train for w in s)
    vocab=SPECIAL+[w for w,c in counts.items() if c>=a.unk_threshold and w not in SPECIAL]
    vocab=list(dict.fromkeys(vocab)); stoi={w:i for i,w in enumerate(vocab)}
    def encode(sents):
        return [["<s>"]+[w if w in stoi else "<UNK>" for w in s]+["</s>"] for s in sents]
    encoded={"train":encode(train),"validation":encode(val),"test":encode(test)}
    for split,seqs in encoded.items():
        (out/f"{split}.jsonl").write_text("".join(json.dumps(x)+"\n" for x in seqs),encoding='utf-8')
    (out/'vocab.json').write_text(json.dumps({"itos":vocab,"stoi":stoi},ensure_ascii=False),encoding='utf-8')
    all_tokens=[w for s in train+val+test for w in s]
    stats={"documents_total":len(docs),"train_documents":len(train),"validation_documents":len(val),"test_documents":len(test),"train_sentences":sum(max(1,len(re.split(r'[.!?]+',d))-1) for d in train_docs),"train_tokens_before_markers":sum(map(len,train)),"vocabulary_size":len(vocab),"unk_threshold":a.unk_threshold,"top_20_train_words":counts.most_common(20),"hapax_words":sum(c==1 for c in counts.values()),"average_train_document_tokens":float(np.mean([len(x) for x in train])) if train else 0,"license":"CC-BY-4.0 (verify dataset card before redistribution)","split_seed":a.seed,"split_ratio":"80/10/10"}
    (out/'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    pd.DataFrame(stem_lemma_demo([w for w,_ in counts.most_common(20)])).to_csv(out/'stem_lemma_comparison.csv',index=False)
    print(json.dumps(stats,indent=2)); print(f"\nProcessed files saved in: {out.resolve()}")
if __name__=='__main__': main()
