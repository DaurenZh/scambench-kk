"""Guard model identity, atomic import and transfer archive boundaries."""
import copy
import hashlib
import json
import pathlib
import tempfile
import unittest
import zipfile
from import_model_B import import_model
from package_model_B import EXPECTED_IDENTITY,package_model


def fixture(folder):
    folder.mkdir();weights=b'UNIT TEST FIXTURE ONLY, NOT REAL MODEL WEIGHTS'
    identity=dict(EXPECTED_IDENTITY,model_weights_sha256=hashlib.sha256(weights).hexdigest())
    (folder/'model.safetensors').write_bytes(weights)
    values={'config.json':{'model_type':'xlm-roberta','id2label':dict(enumerate(identity['classes']))},
        'run.json':dict(target='risk',variant='mixed',model='FacebookAI/xlm-roberta-base',smoke=False,classes=identity['classes'],max_length=256,manifest_sha256=identity['manifest_sha256']),
        'training_summary.json':dict(completed=True,best_model_checkpoint='round2_results\\risk_mixed_expanded_budget8_seed42\\checkpoint-2508'),
        'tokenizer_config.json':{'tokenizer_class':'XLMRobertaTokenizer'},'tokenizer.json':{'fixture':True}}
    for name,value in values.items():(folder/name).write_text(json.dumps(value))
    return identity


def rewrite(source,out,mutate):
    with zipfile.ZipFile(source) as z:files={name:z.read(name) for name in z.namelist()}
    mutate(files)
    with zipfile.ZipFile(out,'w') as z:
        for name,data in files.items():z.writestr(name,data)


class ImportModelTests(unittest.TestCase):
    def test_verified_roundtrip_and_existing_destination_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);identity=fixture(root/'source');archive=root/'model.zip'
            package_model(root/'source',archive,expected_identity=identity)
            imported=import_model(archive,root/'local/model_B',expected_identity=identity)
            self.assertEqual(imported['identity'],identity)
            self.assertEqual((root/'source/model.safetensors').read_bytes(),(root/'local/model_B/model.safetensors').read_bytes())
            with self.assertRaisesRegex(ValueError,'already exists'):import_model(archive,root/'local/model_B',expected_identity=identity)
            self.assertTrue((root/'local/model_B/config.json').exists())
    def test_wrong_B_identity_is_rejected_before_destination_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);identity=fixture(root/'source');archive=root/'model.zip'
            package_model(root/'source',archive,expected_identity=identity)
            with self.assertRaisesRegex(ValueError,'not the recorded'):import_model(archive,root/'local/model_B')
            self.assertFalse((root/'local').exists())
    def test_changed_bytes_fail_without_leaving_a_partial_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);identity=fixture(root/'source');archive=root/'model.zip'
            package_model(root/'source',archive,expected_identity=identity)
            bad=root/'bad.zip'
            rewrite(archive,bad,lambda f:f.__setitem__('model.safetensors',b'X'*len(f['model.safetensors'])))
            with self.assertRaisesRegex(ValueError,'checksum'):import_model(bad,root/'local/model_B',expected_identity=identity)
            self.assertFalse((root/'local/model_B').exists())
            self.assertEqual(list((root/'local').iterdir()),[])
    def test_extra_or_traversal_members_cannot_escape_import_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);identity=fixture(root/'source');archive=root/'model.zip'
            package_model(root/'source',archive,expected_identity=identity)
            for i,name in enumerate(['../escape.py','optimizer.pt','checkpoint-50/model.safetensors']):
                bad=root/('bad'+str(i)+'.zip');rewrite(archive,bad,lambda f:f.__setitem__(name,b'bad'))
                with self.assertRaisesRegex(ValueError,'contents differ'):import_model(bad,root/'local/model_B',expected_identity=identity)
                self.assertFalse((root/'escape.py').exists());self.assertFalse((root/'local/model_B').exists())


if __name__=='__main__':unittest.main()
