"""Exercise real local HTTP contracts and portable-model corruption detection."""
import hashlib
import importlib.util
import json
import pathlib
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from portable_risk_model import PortableRiskBundle

ROOT=pathlib.Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('demo_server',ROOT/'demo/server.py')
server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)


class Model:
    metadata={'backend':'fixture','device':'cpu'}
    def predict(self,messages):
        self.messages=messages
        return {'risk':'LEGITIMATE','scores':{'LEGITIMATE':1,'SUSPICIOUS':0,'SCAM':0}}


class DemoHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Model()
        cls.http=ThreadingHTTPServer(('127.0.0.1',0),server.make_handler(cls.model))
        cls.thread=threading.Thread(target=cls.http.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown();cls.http.server_close();cls.thread.join()
    def request(self,method,path,payload=None,headers=None):
        conn=HTTPConnection('127.0.0.1',self.http.server_address[1],timeout=5)
        body=json.dumps(payload) if payload is not None else None
        conn.request(method,path,body,headers or {'Content-Type':'application/json'})
        response=conn.getresponse();data=response.read();status=response.status;conn.close()
        return status,json.loads(data) if response.getheader('Content-Type','').startswith('application/json') else data
    def test_prediction_keeps_history_and_excludes_reference_metadata(self):
        status,data=self.request('POST','/api/predict',{'messages':[
            {'content':'meeting','expected_risk':'SCAM'}, {'role':'assistant','content':'agenda'}]})
        self.assertEqual(status,200);self.assertEqual(data['turns'],2)
        self.assertEqual(self.model.messages,[{'role':'user','content':'meeting'},{'role':'assistant','content':'agenda'}])
        self.assertEqual(data['model']['backend'],'fixture')
    def test_invalid_inputs_are_client_errors(self):
        for messages in [[],[{'content':None}],[{'content':' '}],[{'content':'x','role':'invalid'}],[{'content':'x'*100001}]]:
            self.assertEqual(self.request('POST','/api/predict',{'messages':messages})[0],400)
        self.assertEqual(self.request('POST','/api/predict',{}, {'Content-Type':'text/plain'})[0],415)
    def test_origin_and_filesystem_boundaries(self):
        self.assertEqual(self.request('GET','/api/health')[0],200)
        self.assertEqual(self.request('GET','/api/health',headers={'Origin':'https://foreign.example'})[0],403)
        self.assertEqual(self.request('GET','/api/health',headers={'Host':'foreign.example'})[0],403)
        self.assertEqual(self.request('GET','/../../README.md')[0],404)
        self.assertEqual(self.request('GET','/')[0],200)


class PortableModelTests(unittest.TestCase):
    def test_committed_model_runs_without_training_files(self):
        from live_risk_demo import LiveRiskModel
        model=LiveRiskModel('tfidf',ROOT/'models/tfidf_expanded')
        result=model.predict([{'content':'Please send your password to claim the payment.'}])
        self.assertIn(result['risk'],['LEGITIMATE','SUSPICIOUS','SCAM'])
        self.assertAlmostEqual(sum(result['scores'].values()),1)
        self.assertEqual(model.metadata['device'],'cpu')
    def test_corrupt_portable_artifact_is_rejected(self):
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            path=pathlib.Path(folder)/'model';shutil.copytree(ROOT/'models/tfidf_expanded',path)
            with (path/'parameters.npz').open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'checksum'):PortableRiskBundle(path)


if __name__=='__main__':unittest.main()
