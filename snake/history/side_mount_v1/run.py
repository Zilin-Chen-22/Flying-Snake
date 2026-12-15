import argparse,time,webbrowser
from queue import SimpleQueue
import numpy as np
import mujoco
from simulation import Snake,PRESETS
from panel import Panel

KEYS={ord(str(i+1)):name for i,name in enumerate(list(PRESETS)[:9])}
RING_KEYS={ord(str(i+1)):name for i,name in enumerate(['ring_close','ring_open','left','right','s_left','s_right','up','down','spatial'])}
RING_DEMO=[('ring_close',40),('ring_open',30)]+[(name,14) for name in PRESETS if name!='straight']
class Commands:
    def __init__(self,s):self.s=s;self.auto=False;self.index=0;self.next=0.
    def handle(self,event):
        if event in ['ring_close','ring_open'] and self.s.info.get('design') in ['ring','compact']:self.s.shape(event);self.auto=False
        elif event in PRESETS:self.s.shape(event);self.auto=False
        elif event=='push':self.s.push()
        elif event=='reset':self.s.reset();self.auto=False
        elif event=='hold':
            self.s.target=self.s.shape_command.copy();self.s.preset='hold';self.auto=False
            if hasattr(self.s,'start_closing_at'):self.s.start_closing_at=None
        elif event=='auto':self.auto=not self.auto;self.next=self.s.d.time;self.index=0
    def advance(self):
        if self.auto and self.s.d.time>=self.next:
            steps=RING_DEMO if self.s.info.get('design')=='ring' else [(name,14) for name in PRESETS]
            name,duration=steps[self.index%len(steps)]
            self.s.shape(name);self.index+=1;self.next=self.s.d.time+duration

def main():
    p=argparse.ArgumentParser();p.add_argument('--design',choices=['compact','open','ring'],default='compact');p.add_argument('--test',action='store_true');p.add_argument('--headless',action='store_true');p.add_argument('--mode',choices=['truth','fused'],default='fused');p.add_argument('--seconds',type=float,default=120);p.add_argument('--no-browser',action='store_true');a=p.parse_args()
    if a.test:
        if a.design=='compact':
            from validate_compact import validate
        elif a.design=='ring':
            from validate_ring import validate
        else:
            from validate_snake import validate
        return validate()
    if a.headless:
        if a.design=='compact':
            from validate_compact import trial
        elif a.design=='ring':
            from validate_ring import trial
        else:
            from validate_snake import trial
        import json
        print(json.dumps(trial(a.mode,0,a.seconds),indent=2));return
    import mujoco.viewer
    if a.design=='compact':
        from compact_simulation import CompactSnake
        s=CompactSnake(a.mode)
    elif a.design=='ring':
        from ring_simulation import RingSnake
        s=RingSnake(a.mode)
    else:s=Snake(a.mode)
    commands=Commands(s);panel=Panel();keys=SimpleQueue()
    def key(k):
        mapping=RING_KEYS if a.design=='ring' else KEYS
        if k in mapping:keys.put(mapping[k])
        elif a.design=='compact' and k in (ord('C'),ord('c')):keys.put('ring_close')
        elif a.design=='compact' and k in (ord('O'),ord('o')):keys.put('ring_open')
        elif k in (ord('P'),ord('p')):keys.put('push')
        elif k in (ord('R'),ord('r')):keys.put('reset')
        elif k in (ord('A'),ord('a')):keys.put('auto')
        elif k==32:keys.put('hold')
    print('Local controls:',panel.url,flush=True)
    print(('1: close ring | 2: open | 3/4: left/right | 5/6: S bends | 7/8: up/down | 9: spatial' if a.design=='ring' else '1–9: shape')+(' | C: close ring | O: open' if a.design=='compact' else '')+' | P: external push | R: reset | A: automatic morph | Space: hold shape',flush=True)
    try:
        with mujoco.viewer.launch_passive(s.m,s.d,key_callback=key) as viewer:
            viewer.cam.lookat[:]=[.10 if a.design=="compact" else 0,0,.95];viewer.cam.distance=1.5 if a.design=="compact" else 2.7;viewer.cam.azimuth=120;viewer.cam.elevation=-25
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
