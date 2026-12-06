"""Verify/import the inference-only Windows model-B ZIP into local ignored storage.

No model download, package installation, retraining or remote code execution.
Optional --smoke loads the verified model on CPU and makes one illustrative call.
"""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import tempfile
import zipfile

from package_model_B import EXPECTED_IDENTITY,ALLOWED_FILES,validate_model_folder

ROOT=pathlib.Path(__file__).resolve().parents[1]
SCHEMA='scambench-model-b-transfer-v1'


def import_model(archive,destination,expected_identity=EXPECTED_IDENTITY):
    archive=pathlib.Path(archive);destination=pathlib.Path(destination)
    if destination.exists():raise ValueError('Destination already exists; the existing model will not be overwritten')
    if not archive.is_file():raise FileNotFoundError('Copy the Windows model_B_inference.zip here first: '+str(archive))
    # Read/validate the compact manifest before creating a staging directory.
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(set(names))!=len(names) or 'MODEL_B_TRANSFER.json' not in names:raise ValueError('Missing or duplicate transfer manifest')
        if z.getinfo('MODEL_B_TRANSFER.json').file_size>1024*1024:raise ValueError('Oversized transfer manifest')
        transfer=json.loads(z.read('MODEL_B_TRANSFER.json').decode('utf-8'))
        if transfer.get('schema')!=SCHEMA or transfer.get('identity')!=expected_identity:raise ValueError('Transfer is not the recorded Model B')
        files=transfer.get('files')
        if not isinstance(files,dict) or not files or set(files)-set(ALLOWED_FILES):raise ValueError('Unexpected model files in transfer')
        if set(names)!=set(files)|{'MODEL_B_TRANSFER.json'}:raise ValueError('Archive contents differ from transfer manifest')
        total=0
        for name,info in files.items():
            if pathlib.PurePosixPath(name).name!=name or '\\' in name or ':' in name:raise ValueError('Model archive paths must be root file names')
            if not isinstance(info,dict) or type(info.get('bytes')) is not int or not 0<info['bytes']<=2*1024**3:raise ValueError('Invalid model file size')
            if not isinstance(info.get('sha256'),str) or len(info['sha256'])!=64:raise ValueError('Invalid model file hash')
            if z.getinfo(name).file_size!=info['bytes']:raise ValueError('Model file size differs from manifest')
            total+=info['bytes']
        if total!=transfer.get('total_uncompressed_bytes') or total>2*1024**3:raise ValueError('Model transfer size is inconsistent')
        destination.parent.mkdir(parents=True,exist_ok=True)
        staging=pathlib.Path(tempfile.mkdtemp(prefix='.model-b-import-',dir=destination.parent))
        try:
            for name,info in files.items():
                digest=hashlib.sha256();count=0
                with z.open(name) as source,(staging/name).open('xb') as target:
                    for block in iter(lambda:source.read(1024*1024),b''):
                        count+=len(block)
                        if count>info['bytes']:raise ValueError('Model file exceeds recorded size')
                        digest.update(block);target.write(block)
                if count!=info['bytes'] or digest.hexdigest()!=info['sha256']:raise ValueError('Model file checksum mismatch: '+name)
            (staging/'MODEL_B_TRANSFER.json').write_text(json.dumps(transfer,indent=2),encoding='utf-8')
            validate_model_folder(staging,expected_identity=expected_identity)
            # Destination is a versioned model directory. On macOS an atomic
            # directory rename publishes the complete verified staging folder.
            if destination.exists():raise ValueError('Destination appeared while importing; no overwrite allowed')
            staging.rename(destination)
            return transfer
        finally:
            if staging.exists():shutil.rmtree(staging)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=pathlib.Path)
    p.add_argument('--out',type=pathlib.Path,default=ROOT/'data/local_models/xlmr_B')
    p.add_argument('--smoke',action='store_true',help='Load verified Model B on CPU and make one illustrative prediction')
    args=p.parse_args();transfer=import_model(args.archive,args.out)
    print('Imported recorded Model B:',args.out.resolve())
    print('Weights SHA-256:',transfer['identity']['model_weights_sha256'])
    if args.smoke:
        from live_risk_demo import LiveRiskModel
        model=LiveRiskModel('xlmr',args.out,device='cpu')
        if model.metadata.get('model_weights_sha256')!=EXPECTED_IDENTITY['model_weights_sha256']:raise ValueError('Loaded weights differ from Model B')
        result=model.predict([{'role':'user','content':'Explain how to check an invoice safely before paying.'}])
        print(json.dumps({'status':'CPU model load/inference smoke passed; not an accuracy benchmark',
                          'backend':model.metadata['backend'],'device':model.metadata['device'],'parameters':model.metadata['model_parameters'],
                          'risk':result['risk'],'scores':result['scores'],'pipeline_ms':result['timing_ms']['total']},indent=2))
    print('Start the local UI:')
    print('python demo/server.py --backend xlmr --model "'+str(args.out.resolve())+'" --device cpu --open')


if __name__=='__main__':main()
