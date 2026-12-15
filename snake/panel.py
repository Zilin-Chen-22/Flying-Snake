"""Loopback-only button panel; no remote server or external assets."""
import json,secrets,threading
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
from queue import SimpleQueue

class Panel:
    def __init__(self):
        self.events=SimpleQueue();self.state={};self.token=secrets.token_urlsafe(24)
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def send(self,status,data,kind):
                self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
            def do_GET(self):
                if self.path=='/api/status': self.send(200,json.dumps(owner.state).encode(),'application/json');return
                if self.path!='/':self.send(404,b'Not found','text/plain');return
                html=(Path(__file__).with_name('panel.html')).read_text().replace('CONTROL_TOKEN',owner.token)
                self.send(200,html.encode(),'text/html; charset=utf-8')
            def do_POST(self):
                if self.path!='/api/command' or self.headers.get('X-Control-Token')!=owner.token:
                    self.send(403,b'Forbidden','text/plain');return
                try:
                    n=int(self.headers.get('Content-Length','0'))
                    if not 0<n<500:raise ValueError()
                    event=json.loads(self.rfile.read(n))
                    if event.get('command') not in ['straight','left','right','s_left','s_right','front','rear','up','down','s_vertical','spatial','spatial_reverse','ring_close','ring_open','push','reset','auto','hold']:raise ValueError()
                except (ValueError,TypeError,json.JSONDecodeError):self.send(400,b'Bad request','text/plain');return
                owner.events.put(event['command']);self.send(200,b'{"ok":true}','application/json')
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.url=f'http://127.0.0.1:{self.server.server_port}/'
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def close(self):self.server.shutdown();self.server.server_close()
