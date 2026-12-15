"""Original transverse twin-rotor modules relocated along the snake bodies."""
import json
import xml.etree.ElementTree as E
from scipy.spatial.transform import Rotation as R
from build_snake import build,ROOT,atomic_write
from ring_design import design_ring

def build_ring():
    info=build();design=design_ring(info['lengths']);tree=E.parse(ROOT/'snake.xml');root=tree.getroot()
    root.set('model','Flying Snake | body-mounted pods, 120-degree closed ring')
    design.update(rotor_half_spacing_m=.10,rotor_outset_m=0.,rotor_tower_height_m=.16)
    def el(parent,tag,**attrs):return E.SubElement(parent,tag,{k:str(v) for k,v in attrs.items()})
    def quat(rot):return ' '.join(map(str,rot.as_quat(scalar_first=True)))
    for n in info['spools']:root.find(f".//body[@name='{n}_body']/geom").set('mass','.06')
    for n in info['shape_joints']:root.find(f".//joint[@name='{n}']").set('range','-.24 .24')
    for side,sign in [('front',1),('rear',-1)]:
        base=root.find(f".//body[@name='{side}_base']")
        base.set('quat',quat(R.from_euler('z',sign*design['base_yaw_rad'])*R.from_euler('y',-sign*90,degrees=True)))
        old=root.find(f".//body[@name='{side}_diskbody_16']")
        pod=old.find(f"body[@name='{side}_tip']");old.remove(pod)
        root.find(f".//body[@name='{side}_diskbody_{design['station_disk']}']").append(pod)
        pod.set('pos',f"0 0 {-design['station_offset_m']}")
        pod.set('quat',quat(R.from_euler('y',sign*90,degrees=True)*R.from_euler('z',sign*design['station_mount_yaw_rad'])))
        L=info['lengths'][-1]
        old.find(f"geom[@name='{side}_disk_16']").set('pos',f'0 0 {-L+.012}')
        el(old,'site',name=side+'_dock',pos=f'0 0 {-L}',size='.004',rgba='1 .85 .1 1')
        el(old,'geom',name=side+'_latch',type='capsule',fromto=f'0 0 {-L+.012} 0 0 {-L}',size='.006',mass='.012',rgba='.8 .8 .8 1')
    for station in ['center','front_tip','rear_tip']:
        pod=root.find(f".//body[@name='{station}']");half=design['rotor_half_spacing_m'];height=design['rotor_tower_height_m']
        # Keep the existing motor--crossbeam--motor orientation across the trunk.
        beam=pod.findall('geom')[0];beam.set('size',f'.016 {half} .012');beam.set('mass','.025')
        towers=pod.findall("geom[@type='capsule']")
        for j,y in enumerate([half,-half]):
            towers[j].set('fromto',f'0 {y} 0 0 {y} {height}');towers[j].set('mass','.018')
            pod.find(f"body[@name='{station}_{j}']").set('pos',f'0 {y} {height}')
    eq=el(root,'equality');el(eq,'connect',name='tip_latch',site1='front_dock',site2='rear_dock',active='false',solref='.02 1',solimp='.95 .99 .001')
    E.indent(root);atomic_write(ROOT/'ring.xml',E.tostring(root,encoding='unicode'))
    info.update(design='ring',ring=design,model_path=str(ROOT/'ring.xml'),motor_torque_limit=.6,tendon_preload_N=20.)
    atomic_write(ROOT/'ring_info.json',json.dumps(info,indent=2));return info
if __name__=='__main__':build_ring()
