import argparse,time,webbrowser
from queue import SimpleQueue
import numpy as np
import mujoco
from simulation import Snake,PRESETS
from panel import Panel

KEYS={ord(str(i+1)):name for i,name in enumerate(list(PRESETS)[:9])}
class Commands:
    def __init__(self,s):self.s=s;self.auto=False;self.index=0;self.next=0.
    def handle(self,event):
        if event in PRESETS:self.s.shape(event);self.auto=False
        elif event=='push':self.s.push()
        elif event=='reset':self.s.reset();self.auto=False
        elif event=='hold':self.s.target=self.s.shape_command.copy();self.s.preset='hold';self.auto=False
        elif event=='auto':self.auto=not self.auto;self.next=self.s.d.time;self.index=0
    def advance(self):
        if self.auto and self.s.d.time>=self.next:
            self.s.shape(list(PRESETS)[self.index%len(PRESETS)]);self.index+=1;self.next=self.s.d.time+14

def main():
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');p.add_argument('--headless',action='store_true');p.add_argument('--mode',choices=['truth','fused'],default='fused');p.add_argument('--seconds',type=float,default=120);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    if a.test:
        from validate_snake import validate
        return validate()
    if a.headless:
        from validate_snake import trial
        import json
        print(json.dumps(trial(a.mode,0,a.seconds),indent=2));return
    import mujoco.viewer
    s=Snake(a.mode);commands=Commands(s);panel=Panel();keys=SimpleQueue()
    def key(k):
        if k in KEYS:keys.put(KEYS[k])
        elif k in (ord('P'),ord('p')):keys.put('push')
        elif k in (ord('R'),ord('r')):keys.put('reset')
        elif k in (ord('A'),ord('a')):keys.put('auto')
        elif k==32:keys.put('hold')
    print('Local controls:',panel.url,flush=True)
    print('1–9: shape | P: external push | R: reset | A: automatic morph | Space: hold shape',flush=True)
    try:
        with mujoco.viewer.launch_passive(s.m,s.d,key_callback=key) as viewer:
            viewer.cam.lookat[:]=[0,0,.95];viewer.cam.distance=2.7;viewer.cam.azimuth=120;viewer.cam.elevation=-25
            if not a.no_browser:webbrowser.open(panel.url)
            while viewer.is_running():
                start=time.monotonic()
                with viewer.lock():
                    for q in (panel.events,keys):
                        while not q.empty():commands.handle(q.get())
                    commands.advance();s.step(perturb=viewer.perturb)
                    viewer.user_scn.ngeom=0
                    for sid in s.sites:
                        pos=s.d.site_xpos[sid];axis=s.d.site_xmat[sid].reshape(3,3)[:,2]
                        g=viewer.user_scn.geoms[viewer.user_scn.ngeom]
                        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.4,.9,.65,1]))
                        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_ARROW,.005,pos,pos+.1*axis);viewer.user_scn.ngeom+=1
                panel.state=s.status()|{'auto':commands.auto}
                viewer.sync();time.sleep(max(0,s.dt-(time.monotonic()-start)))
    finally:panel.close()
if __name__=='__main__':main()
