"""Two horizontal 16-disk HKU trunks, three twin-rotor stations."""
from pathlib import Path
import xml.etree.ElementTree as E
import hashlib,json,tempfile
from tendon_drive import OFFSET,JOINT_STIFFNESS
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'reference/HKU_trunk_pos6.xml'

def atomic_write(path,content):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.model-',delete=False) as f:
        f.write(content);temporary=Path(f.name)
    try:temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)

def build():
    src=E.parse(SOURCE).getroot()
    lengths=[];radii=[]
    for i in range(1,17):
        g=src.find(f".//geom[@name='rod2_geom_{i}']")
        lengths.append(abs(float(g.get('fromto').split()[-1])))
        radii.append(float(src.find(f".//geom[@name='end_disk_{i}']").get('size').split()[0]))
    m=E.Element('mujoco',model='Flying Snake | twin trunks, 3 twin-rotor stations')
    def el(parent,tag,**a):return E.SubElement(parent,tag,{k:str(v) for k,v in a.items()})
    el(m,'compiler',angle='radian');el(m,'option',timestep='.002',integrator='implicitfast',gravity='0 0 -9.81')
    vis=el(m,'visual');el(vis,'global',offwidth=1400,offheight=900);el(vis,'headlight',ambient='.5 .5 .5')
    ass=el(m,'asset');el(ass,'texture',name='grid',type='2d',builtin='checker',rgb1='.12 .17 .22',rgb2='.2 .26 .32',width=512,height=512)
    el(ass,'material',name='floor',texture='grid',texrepeat='10 10')
    default=el(m,'default');el(default,'geom',density=1000,contype=2,conaffinity=1,friction='.7 .01 .001')
    w=el(m,'worldbody');el(w,'light',pos='0 -2 4',dir='0 1 -2')
    el(w,'geom',name='ground',type='plane',size='5 5 .1',material='floor',contype=1,conaffinity=2)
    frame=el(w,'body',name='frame',pos='0 0 1');el(frame,'freejoint',name='base_free')
    el(frame,'site',name='imu',pos='0 0 0',size='.003')
    el(frame,'site',name='flow_range',pos='0 0 -.085',size='.003')
    el(frame,'geom',name='battery',type='box',pos='0 0 -.04',size='.075 .04 .03',mass='.32',rgba='.12 .16 .21 1')
    el(frame,'geom',name='central_electronics',type='box',pos='0 0 .025',size='.06 .04 .012',mass='.10',rgba='.15 .6 .4 1')
    el(frame,'geom',name='flow_module',type='box',pos='0 0 -.08',size='.015 .015 .004',mass='.008',rgba='.1 .1 .1 1')
    # Twelve physical geared spool motors, 40 g each; no distributed joint servos.
    act=el(m,'actuator')
    rotor_names=[];shape_names=[];cable_names=[];spool_names=[]
    tendons=el(m,'tendon')
    for side in ['front','rear']:
        for j in range(3):
            for axis in ['x','y']:
                n=f'{side}_spool_{j}_{axis}';spool_names.append(n)
                y=(.025 if side=='front' else -.025)+( .05 if axis=='y' and side=='front' else -.05 if axis=='y' else 0)
                b=el(frame,'body',name=n+'_body',pos=f'{(j-1)*.035} {y} .075')
                el(b,'joint',name=n,axis='0 0 1',limited='false',damping='.003',armature='.0001')
                el(b,'geom',type='cylinder',size='.014 .018',mass='.04',rgba='.7 .5 .2 1')
                el(act,'motor',name=n+'_motor',joint=n)
    def holes(body,side,index,z):
        for axis in ['x','y']:
            for sign,label in [(1,'plus'),(-1,'minus')]:
                # x bending pulls +y; y bending pulls -x.
                x,y=(0,sign*OFFSET) if axis=='x' else (-sign*OFFSET,0)
                el(body,'site',name=f'{side}_{axis}_{label}_{index}',pos=f'{x} {y} {z}',size='.001')
    def pod(parent,name,pos='0 0 0',quat='1 0 0 0'):
        p=el(parent,'body',name=name,pos=pos,quat=quat)
        el(p,'site',name=name+'_imu',size='.003')
        el(p,'geom',type='box',size='.016 .18 .012',mass='.035',rgba='.4 .48 .55 1')
        el(p,'geom',type='box',size='.035 .04 .016',mass='.015',rgba='.18 .22 .28 1')
        for j,y in enumerate([.18,-.18]):
            n=f'{name}_{j}';rotor_names.append(n)
            el(p,'geom',type='capsule',fromto=f'0 {y} 0 0 {y} .075',size='.007',mass='.012',rgba='.6 .65 .7 1')
            b=el(p,'body',name=n,pos=f'0 {y} .075')
            el(b,'joint',name=n+'_tilt',axis='0 1 0',range='-.61 .61',damping='.002',armature='.00002')
            color='.15 .65 .85' if j==0 else '.95 .45 .15'
            el(b,'geom',type='cylinder',size='.01415 .016',mass='.0375',rgba=color+' 1')
            el(b,'geom',type='box',pos='0 0 -.021',size='.022 .026 .005',mass='.022',rgba='.2 .25 .3 1')
            el(b,'geom',type='cylinder',pos='0 0 .025',size='.06223 .0008',mass='.004',rgba=color+' .3',contype=0,conaffinity=0)
            el(b,'site',name=n+'_thrust',size='.004')
            el(act,'motor',name=n+'_force',site=n+'_thrust',gear='0 0 1 0 0 0')
            el(act,'motor',name=n+'_reaction',site=n+'_thrust',gear=f'0 0 0 0 0 {1 if j==0 else -1}')
            el(act,'position',name=n+'_servo',joint=n+'_tilt',kp='1.5',kv='.025',ctrlrange='-.61 .61',forcerange='-.35 .35')
    pod(frame,'center')
    for side,sign in [('front',1),('rear',-1)]:
        # R_y(-90) maps original local -z to +x; local bending x becomes world z.
        base=el(frame,'body',name=side+'_base',pos=f'{sign*.07} 0 0',quat=f'.7071067812 0 {-sign*.7071067812} 0')
        el(base,'geom',type='cylinder',size='.06 .005',mass='.025',rgba='.25 .3 .35 1')
        holes(base,side,0,0)
        parent=base
        for i,(L,r) in enumerate(zip(lengths,radii),1):
            b=el(parent,'body',name=f'{side}_diskbody_{i}',pos='0 0 0' if i==1 else f'0 0 {-lengths[i-2]}')
            for axis,vector in [('x','1 0 0'),('y','0 1 0')]:
                name=f'{side}_bend_{i}_{axis}';shape_names.append(name)
                el(b,'joint',name=name,axis=vector,range='-.20 .20',stiffness=JOINT_STIFFNESS,damping='5.',armature='.00002')
            el(b,'geom',name=f'{side}_rod_{i}',type='cylinder',fromto=f'0 0 0 0 0 {-L}',size='.001',rgba='.55 .3 .8 1')
            color=('.25 .72 .65 1' if i<=4 else '.25 .57 .73 1' if i<=10 else '.4 .45 .72 1')
            el(b,'geom',name=f'{side}_disk_{i}',type='cylinder',pos=f'0 0 {-L}',size=f'{r} .005',rgba=color)
            holes(b,side,i,-L)
            parent=b
        for j,end in enumerate([4,10,16]):
            for axis in ['x','y']:
                for label in ['plus','minus']:
                    n=f'{side}_cable_{j}_{axis}_{label}';cable_names.append(n)
                    t=el(tendons,'spatial',name=n,width='.0006',rgba=('.95 .65 .15 1' if axis=='x' else '.9 .25 .25 1'))
                    for i in range(end+1):el(t,'site',site=f'{side}_{axis}_{label}_{i}')
                    el(act,'motor',name=n+'_pull',tendon=n,ctrlrange='-80 0')
        pod(parent,side+'_tip',pos=f'0 0 {-lengths[-1]}',quat=f'.7071067812 0 {sign*.7071067812} 0')
    sensors=el(m,'sensor');el(sensors,'gyro',name='gyro',site='imu');el(sensors,'accelerometer',name='accelerometer',site='imu')
    for station in ['front_tip','rear_tip']:
        el(sensors,'gyro',name=station+'_gyro',site=station+'_imu')
        el(sensors,'accelerometer',name=station+'_accel',site=station+'_imu')
    E.indent(m);atomic_write(ROOT/'snake.xml',E.tostring(m,encoding='unicode'))
    info=dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),lengths=lengths,radii=radii,rotors=rotor_names,shape_joints=shape_names,source_sections=[4,6,6],bending_axes=2,cables=cable_names,spools=spool_names)
    atomic_write(ROOT/'model_info.json',json.dumps(info,indent=2));return info
if __name__=='__main__':build()
