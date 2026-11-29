"""Loopback-only browser UI over the existing, explicit risk-model backend."""
import argparse
import json
import pathlib
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from live_risk_demo import LiveRiskModel

MAX_BODY=256*1024


def validate_messages(payload):
    if not isinstance(payload,dict) or not isinstance(payload.get('messages'),list):raise ValueError('Provide a messages array.')
    messages=payload['messages']
    if not 1<=len(messages)<=100:raise ValueError('Use between 1 and 100 conversation turns.')
    cleaned=[]
    for message in messages:
        if not isinstance(message,dict) or not isinstance(message.get('content'),str):raise ValueError('Every turn needs string content.')
        role=message.get('role','user')
        if role not in ['user','assistant','system']:raise ValueError('Unknown role.')
        cleaned.append(dict(role=role,content=message['content']))
    text='\n'.join(r['content'] for r in cleaned)
    if not text.strip():raise ValueError('Enter a conversation before analyzing.')
    if len(text)>100000:raise ValueError('Keep the conversation below 100,000 characters.')
    return cleaned


def make_handler(model,assets=None):
    assets=pathlib.Path(assets or ROOT/'demo/web');lock=threading.Lock()
    routes={'/':('index.html','text/html; charset=utf-8'),'/app.css':('app.css','text/css; charset=utf-8'),'/app.js':('app.js','text/javascript; charset=utf-8')}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass  # No prompt or HTTP-query logging.
        def reply(self,status,obj):
            data=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
        def local_request(self):
            port=self.server.server_address[1]
            hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
            if self.headers.get('Host') not in hosts:return False
            origin=self.headers.get('Origin')
            return origin is None or origin in {'http://'+h for h in hosts}
        def do_GET(self):
            if not self.local_request():self.reply(403,dict(error='Local requests only.'));return
            path=urlsplit(self.path).path
            if path=='/api/health':
                self.reply(200,dict(ready=True,model=model.metadata,scope='local risk classifier; no action execution'));return
            if path not in routes:self.reply(404,dict(error='Not found.'));return
            name,mime=routes[path];data=(assets/name).read_bytes();self.send_response(200)
            self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if not self.local_request():self.reply(403,dict(error='Local requests only.'));return
            if urlsplit(self.path).path!='/api/predict':self.reply(404,dict(error='Not found.'));return
            if self.headers.get_content_type()!='application/json':self.reply(415,dict(error='Send application/json.'));return
            try:length=int(self.headers.get('Content-Length','0'))
            except ValueError:self.reply(400,dict(error='Invalid body length.'));return
            if not 0<length<=MAX_BODY:self.reply(413,dict(error='Request body is empty or too large.'));return
            try:
                payload=json.loads(self.rfile.read(length).decode('utf-8'));messages=validate_messages(payload)
            except (ValueError,UnicodeDecodeError) as exc:self.reply(400,dict(error=str(exc)));return
            try:
                with lock:result=model.predict(messages)
                self.reply(200,dict(result=result,turns=len(messages),model=model.metadata))
            except Exception as exc:
                print('Inference failed:',type(exc).__name__,file=sys.stderr)
                self.reply(503,dict(error='Inference failed. Check the selected model and device in the terminal.'))
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['tfidf','xlmr'],default='tfidf')
    p.add_argument('--model',type=pathlib.Path,default=None)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--open',action='store_true',help='Open the local page in your browser')
    args=p.parse_args()
    if not 1024<=args.port<=65535:p.error('Use a port from 1024 to 65535.')
    path=args.model or ROOT/'models/tfidf_expanded'
    if args.backend=='xlmr' and args.model is None:p.error('--model must point to a complete XLM-R checkpoint')
    print('Loading',args.backend,'from',path,flush=True)
    model=LiveRiskModel(args.backend,path,args.device)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(model));server.daemon_threads=True
    url=f'http://127.0.0.1:{args.port}'
    print('ScamBench-KK local UI:',url,'|',model.metadata['backend'],'|',model.metadata['device'],flush=True)
    if args.open:webbrowser.open(url)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
