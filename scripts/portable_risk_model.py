"""Portable expanded TF-IDF/SVM weights: JSON + NPZ, never pickle."""
import argparse
import hashlib
import json
import pathlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from train_transformer import CLASSES,read


class LinearRiskHead:
    def __init__(self,coefficients,intercept):
        self.coef_=coefficients;self.intercept_=intercept;self.classes_=np.arange(3)
    def decision_function(self,x):return np.asarray(x@self.coef_.T)+self.intercept_
    def predict(self,x):return self.decision_function(x).argmax(axis=1)


class PortableRiskBundle:
    def __init__(self,folder):
        folder=pathlib.Path(folder)
        self.metadata=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        if self.metadata['schema']!='tfidf-linear-risk-v1' or self.metadata['classes']!=CLASSES:
            raise ValueError('Unsupported portable model/class mapping')
        if set(self.metadata['sha256'])!={'parameters.npz','vocabulary.json'}:
            raise ValueError('Portable model checksum manifest is incomplete')
        for name,digest in self.metadata['sha256'].items():
            if name not in ['parameters.npz','vocabulary.json'] or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Portable model checksum mismatch')
        config=json.loads((folder/'vocabulary.json').read_text(encoding='utf-8'))
        params=config['parameters'];params['ngram_range']=tuple(params['ngram_range'])
        self.vectorizer=TfidfVectorizer(vocabulary=config['vocabulary'],**params)
        with np.load(folder/'parameters.npz',allow_pickle=False) as z:
            coef=z['coefficients'];intercept=z['intercept'];idf=z['idf']
        n=len(config['vocabulary'])
        if coef.shape!=(3,n) or intercept.shape!=(3,) or idf.shape!=(n,):raise ValueError('Inconsistent feature dimensions')
        if any(not np.isfinite(v).all() for v in [coef,intercept,idf]):raise ValueError('Nonfinite model weights')
        self.vectorizer.idf_=idf
        self.model=LinearRiskHead(coef,intercept)
    def artifact(self):return dict(model=self.model,vectorizer=self.vectorizer,classes=CLASSES,manifest_sha256=self.metadata['manifest_sha256'])


def export(source,out):
    import joblib
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    # Source must be a locally produced training artifact, not an uploaded pickle.
    artifact=joblib.load(source);model=artifact['model'];vec=artifact['vectorizer']
    assert artifact['classes']==CLASSES and model.classes_.tolist()==[0,1,2]
    keys=['analyzer','ngram_range','min_df','max_features','sublinear_tf','norm','use_idf','smooth_idf','lowercase','token_pattern','strip_accents','binary','encoding','decode_error']
    vocabulary={word:int(index) for word,index in vec.vocabulary_.items()}
    (out/'vocabulary.json').write_text(json.dumps(dict(parameters={k:vec.get_params()[k] for k in keys},vocabulary=vocabulary),ensure_ascii=False))
    np.savez_compressed(out/'parameters.npz',coefficients=model.coef_,intercept=model.intercept_,idf=vec.idf_)
    metadata=dict(schema='tfidf-linear-risk-v1',classes=CLASSES,features=len(vec.vocabulary_),
        model_parameters=int(model.coef_.size+model.intercept_.size),manifest_sha256=artifact['manifest_sha256'],
        description='Expanded-data word TF-IDF/SVM baseline, not XLM-R B. Scores are uncalibrated.',
        source='https://huggingface.co/datasets/shaw/scambench-training',source_license='CC BY-SA 4.0; see model card for source changes and review limitations.',
        sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['parameters.npz','vocabulary.json']})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    restored=PortableRiskBundle(out)
    for name in ['test_en','test_kk']:
        rows=read('data/gpu_round2_expanded',name);texts=[r['text'] for r in rows]
        expected=model.predict(vec.transform(texts));actual=restored.model.predict(restored.vectorizer.transform(texts))
        assert np.array_equal(expected,actual)
        print(name,'portable model matches',len(rows),'predictions')
    print('Portable model MB:',round(sum(p.stat().st_size for p in out.iterdir())/1e6,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='data/experiments/round2_2026-11-24/live_demo/expanded_tfidf.joblib')
    p.add_argument('--out',default='models/tfidf_expanded')
    a=p.parse_args();export(a.source,a.out)
