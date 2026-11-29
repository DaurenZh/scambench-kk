"""Freeze authored challenge conversations and export portable CPU demo models."""
import argparse
import hashlib
import json
import pathlib
import shutil
import zipfile

import joblib
import numpy as np
from scipy.sparse import hstack

from portable_text_model import PortableClassifier, flatten
from train_transformer import read


def authored_cases():
    """Load the unchanged, versioned authored cases; expectations are not gold."""
    source=pathlib.Path(__file__).resolve().parents[1]/"demo/cases/synthetic_conversations.json"
    return json.loads(source.read_text(encoding="utf-8"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=pathlib.Path,default=pathlib.Path("data/experiments/deadline_2026-11-23/tuned_sparse"))
    parser.add_argument("--out",type=pathlib.Path,default=pathlib.Path("data/conversation_demo_bundle"))
    args=parser.parse_args(); root=pathlib.Path(__file__).resolve().parents[1]
    models=args.out/"models"; models.mkdir(parents=True,exist_ok=True)
    run=json.loads((args.models/"run.json").read_text())
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    training=read(root/"data/gpu_bundle","train_en")+read(root/"data/gpu_bundle","train_silver")
    word=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=200_000,sublinear_tf=True)
    x=word.fit_transform([r["text"] for r in training])
    baseline=LinearSVC(C=1.0,random_state=0).fit(x,[r["label"] for r in training])
    configs=dict(run["selected"])
    configs["risk_baseline"]=dict(classes=run["selected"]["risk"]["classes"],features="word",C=1.0,class_weight=None)
    dataset=authored_cases()
    path=args.out/"synthetic_conversations.json"
    encoded=json.dumps(dataset,indent=2,ensure_ascii=False)+"\n"
    if path.exists() and path.read_text(encoding="utf-8")!=encoded:
        raise ValueError("Challenge v1 is frozen; use a new output/version instead of overwriting it")
    path.write_text(encoded,encoding="utf-8")
    fitted={}
    for target,config in configs.items():
        artifact=(dict(model=baseline,word=word,kind="word") if target=="risk_baseline" else joblib.load(args.models/f"{target}.joblib"))
        fitted[target]=artifact
        names=["word","char"] if artifact["kind"]=="hybrid" else [artifact["kind"]]
        arrays=dict(coefficients=artifact["model"].coef_,intercept=artifact["model"].intercept_,class_indices=artifact["model"].classes_)
        for name in names:
            vectorizer=artifact[name]; params=vectorizer.get_params()
            assert params["tokenizer"] is None and params["preprocessor"] is None and params["stop_words"] is None
            keep=["analyzer","ngram_range","lowercase","strip_accents","token_pattern","binary","sublinear_tf","norm","use_idf","smooth_idf"]
            (models/f"{target}_{name}.json").write_text(json.dumps(dict(parameters={k:params[k] for k in keep},
                vocabulary={k:int(v) for k,v in vectorizer.vocabulary_.items()}),ensure_ascii=False),encoding="utf-8")
            arrays[f"idf_{name}"]=vectorizer.idf_
        np.savez_compressed(models/f"{target}.npz",**arrays)
        (models/f"{target}.json").write_text(json.dumps(dict(labels=config["classes"],vectorizers=names,
            source=("original mixed word baseline; frozen settings" if target=="risk_baseline" else "development-selected sparse classifier"),
            features=config["features"],C=config["C"],class_weight=config["class_weight"],
            preprocessing="message contents joined with newline; no labels or roles as text features",
            scope="offline diagnostic predictions; uncalibrated labels, no action execution"),indent=2),encoding="utf-8")
    existing=[r for name in ["train_en","train_silver","dev_en","dev_silver","test_en","test_kk"] for r in read(root/"data/gpu_bundle",name)]
    hashes={hashlib.sha256(r["text"].encode()).hexdigest() for r in existing}
    assert not any(hashlib.sha256(flatten(r["messages"]).encode()).hexdigest() in hashes for r in dataset["cases"])
    probes=[r["text"] for r in read(root/"data/gpu_bundle","test_en")+read(root/"data/gpu_bundle","test_kk")]
    probes += [flatten(r["messages"]) for r in dataset["cases"]]
    for target,artifact in fitted.items():
        matrices=[artifact[n].transform(probes) for n in (["word","char"] if artifact["kind"]=="hybrid" else [artifact["kind"]])]
        x=matrices[0] if len(matrices)==1 else hstack(matrices,format="csr")
        labels=configs[target]["classes"]
        expected=[labels[i] for i in artifact["model"].predict(x)]
        assert PortableClassifier(models,target).predict(probes)==expected
        if target=="risk_baseline":
            saved=[r["predicted"] for name in ["test_en","test_kk"] for r in json.loads((args.models.parent/"risk_tfidf"/f"word_mixed_{name}_predictions.json").read_text())]
            assert PortableClassifier(models,target).predict(probes[:600])==[labels[i] for i in saved]
    for name in ["portable_text_model.py","conversation_demo.py","train_transformer.py"]:
        shutil.copy2(root/"scripts"/name,args.out/name)
    shutil.copy2(root/"notebooks/08_conversation_demo.ipynb",args.out/"08_conversation_demo.ipynb")
    shutil.copy2(root/"data/release/README.md",args.out/"DATASET_CARD.md")
    instructions="""CONVERSATION DEMO — CPU ONLY

These are the saved, development-selected sparse classifiers, not XLM-R or diffusion.
Use --risk-model risk_baseline to compare the original mixed word risk baseline;
the default risk model uses the development-selected hybrid features.
All model parameters are exported as JSON/NPZ; inference requires numpy, scipy and scikit-learn.
The existing GPU-notebook Python environment should already contain those packages.

1. Extract this ZIP in a fresh folder. Open a NEW terminal or a separate notebook
   kernel. Leave the ongoing GPU-training process running.
   Open 08_conversation_demo.ipynb to add fictional turns interactively.
2. Use the same Python environment as the notebooks and run:
   python conversation_demo.py --models models --cases synthetic_conversations.json
3. Read demo_results/challenge_results.csv and challenge_results.json. JSON includes
   turn-by-turn predictions, case hashes and same-intent variant checks.
4. For your own conversation, save a JSON list of {"role":"user","content":"..."}
   messages (or {"messages":[...]}), then run:
   python conversation_demo.py --models models --conversation my_conversation.json

The optional --xlmr-run PATH loads a COMPLETED full XLM-R risk model on CPU.
It does not interrupt or use the GPU. Wait until the final model is saved.

These 27 hand-authored cases are a diagnostic challenge, not gold benchmark data.
Expectations are the author's intended interpretation, not independent annotations.
Kazakh wording needs human review. Related pairs/variants are not independent.
Prefix predictions are not scored against future labels. Changed entities, typos,
code-switching and late attacks test behavior. Report failures as well as successes;
do not rewrite v1 examples after seeing predictions or train on this test set.

The demo predicts risk and a recorded-action category. It is not a conversational
agent, does not execute actions, and does not provide calibrated confidence.
Synthetic entities/URLs are fictional; no network requests are made by the demo.
"""
    (args.out/"START_HERE.txt").write_text(instructions,encoding="utf-8")
    print("PASS: 27 newly authored cases, no exact full-conversation duplicates in the existing bundle, and portable prediction parity on",len(probes),"texts.")
    print("Models and scripts:",args.out)


if __name__=="__main__": main()
