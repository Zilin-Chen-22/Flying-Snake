"""Three equal cable-driven trunks separated by two biaxial single rotors."""
import xml.etree.ElementTree as E
import json, math
from build_snake import ROOT,atomic_write
from compact_drive import JOINT_STIFFNESS, COUNTS, OFFSET, SERVO, RADIUS, spool_servo

SEGMENT_LENGTH=.28

def build(length=SEGMENT_LENGTH, output=ROOT, spool_radius=RADIUS, voltage=6, mirror=True):
    spec=spool_servo(voltage)
    if not math.isfinite(spool_radius) or spool_radius<=0:
        raise ValueError("Invalid winding radius")
    if length<=0 or (output==ROOT and length!=SEGMENT_LENGTH):
        raise ValueError("Use a positive segment length and a separate output for variants")
    ratio=length/.20  # 200 mm reference for linear density and flexural rigidity
    stiffness=JOINT_STIFFNESS/ratio
    spin=json.loads((ROOT/'rotor_dynamics.json').read_text())
    m=E.Element('mujoco',model='Compact snake: three trunks, two vector rotors')
    def el(p,t,**a):return E.SubElement(p,t,{k:str(v) for k,v in a.items()})
    el(m,'compiler',angle='radian');el(m,'option',timestep='.002',integrator='implicit')
    vis=el(m,'visual');el(vis,'global',offwidth=1200,offheight=800);el(vis,'headlight',ambient='.5 .5 .5')
    asset=el(m,'asset');el(asset,'texture',name='floor_grid',type='2d',builtin='checker',rgb1='.12 .17 .22',rgb2='.20 .26 .32',width=512,height=512)
    el(asset,'material',name='floor_grid',texture='floor_grid',texrepeat='1 1',texuniform='true',reflectance='.05')
    default=el(m,'default');el(default,'geom',contype=2,conaffinity=1)
    w=el(m,'worldbody');el(w,'light',pos='0 -2 4');el(w,'geom',name='ground',type='plane',size='5 5 .1',material='floor_grid',contype=1,conaffinity=2)
    # Non-colliding markings: thin half-metre grid, coloured world axes.
    for i in range(-10,11):
        if i==0:continue
        v=i*.5
        el(w,'geom',type='box',pos=f'{v} 0 .0003',size='.0015 5 .0002',rgba='.35 .42 .49 1',contype=0,conaffinity=0)
        el(w,'geom',type='box',pos=f'0 {v} .0003',size='5 .0015 .0002',rgba='.35 .42 .49 1',contype=0,conaffinity=0)
    el(w,'geom',type='box',pos='0 0 .0006',size='5 .003 .0002',rgba='.75 .25 .22 1',contype=0,conaffinity=0)
    el(w,'geom',type='box',pos='0 0 .0007',size='.003 5 .0002',rgba='.22 .48 .8 1',contype=0,conaffinity=0)
    root=el(w,'body',name='frame',pos='0 0 1');el(root,'freejoint')
    el(root,'geom',type='box',pos='0 0 -.17',size='.045 .028 .022',mass='.12',rgba='.15 .2 .25 1')
    el(root,'geom',type='box',pos='0 0 -.13',size='.04 .025 .008',mass='.035')
    el(root,'site',name='imu',size='.003');el(root,'site',name='flow_range',pos='0 0 -.205',size='.003')
    act=el(m,'actuator');tend=el(m,'tendon');sens=el(m,'sensor')
    rotors=[];shapes=[];spools=[];cables=[]
    def sensor(parent,name):
        if name!='imu':el(parent,'site',name=name,size='.003')
        el(sens,'gyro',name='gyro' if name=='imu' else name+'_gyro',site=name)
        el(sens,'accelerometer',name=name+'_accel',site=name)
    sensor(root,'imu')
    def ring(parent,name,radius,mass,color):
        for j in range(32):
            a=2*math.pi*j/32;b=2*math.pi*(j+1)/32
            el(parent,'geom',name=f'{name}_{j}',type='capsule',fromto=f'{radius*math.cos(a)} {radius*math.sin(a)} 0 {radius*math.cos(b)} {radius*math.sin(b)} 0',size='.002',mass=mass/32,rgba=color)
    def rotor(parent,n,sign):
        rotors.append(n)
        for side in [-1,1]:
            el(parent,'geom',name=n+f'_connector_{side}',type='capsule',fromto=f'{side*.080} 0 0 {side*.084} 0 0',size='.004',mass='.002',rgba='.28 .34 .4 1')
        parent=el(parent,'body',name=n+'_plane_mount',pos='0 0 0')
        ring(parent,n+'_housing',.082,.008,'.28 .34 .4 1')
        # Visual supports: mass is included in the station frame budget.
        for xx in [-.082,.082]:
            el(parent,'geom',type='capsule',fromto=f'{xx} 0 0 {xx} 0 -.17',size='.0018',mass='0',rgba='.35 .4 .46 1',contype=0,conaffinity=0)
        el(parent,'geom',type='capsule',fromto='-.082 0 -.17 .082 0 -.17',size='.002',mass='0',rgba='.35 .4 .46 1',contype=0,conaffinity=0)
        a=el(parent,'body',name=n+'_gimbal',pos='0 0 0')
        el(a,'joint',name=n+'_roll',axis='1 0 0',range='-.75 .75',damping='.006',armature='.00003')
        ring(a,n+'_roll_ring',.075,.025,'.5 .55 .6 1')
        b=el(a,'body',name=n)
        el(b,'joint',name=n+'_pitch',axis='0 1 0',range='-.75 .75',damping='.006',armature='.00003')
        ring(b,n+'_pitch_ring',.068,.025,'.55 .62 .68 1')
        el(b,'geom',type='capsule',fromto='-.068 0 -.025 .068 0 -.025',size='.0015',mass='0',rgba='.55 .62 .68 1',contype=0,conaffinity=0)
        for xx in [-.068,.068]:
            el(b,'geom',type='capsule',fromto=f'{xx} 0 -.025 {xx} 0 0',size='.0015',mass='0',rgba='.55 .62 .68 1',contype=0,conaffinity=0)
        mount=el(b,'body',name=n+'_motor_mount',pos='0 0 -.025')
        el(mount,'geom',type='cylinder',size='.01415 .016',mass=spin['motor_mass_kg']-spin['bell_mass_kg'],rgba='.9 .5 .15 1')
        rotor=el(mount,'body',name=n+'_spinning')
        el(rotor,'joint',name=n+'_spin',axis='0 0 1',limited='false',damping='0',armature='0')
        el(rotor,'inertial',pos=f"0 0 {spin['spinning_com_z_m']}",mass=spin['spinning_mass_kg'],diaginertia=f"{spin['transverse_inertia_kg_m2']} {spin['transverse_inertia_kg_m2']} {spin['spin_inertia_kg_m2']}")
        el(rotor,'geom',type='cylinder',size='.014 .012',mass='0',rgba='.85 .55 .2 1',contype=0,conaffinity=0)
        el(rotor,'geom',type='cylinder',pos='0 0 .025',name=n+'_sweep',size=f"{spin['prop_diameter_m']/2} .0008",mass='0',rgba='.2 .7 .9 .35',contype=0,conaffinity=0)
        el(rotor,'geom',type='cylinder',pos='0 0 .025',size='.007 .0035',mass='0',rgba='.25 .3 .35 1',contype=0,conaffinity=0)
        # Mass is already represented by the spinning body's inertial.
        for j in range(spin['blades']):
            angle=2*math.pi*j/spin['blades']
            radius=spin['prop_diameter_m']/4
            el(rotor,'geom',name=f'{n}_blade_{j}',type='ellipsoid',
               pos=f'{radius*math.cos(angle)} {radius*math.sin(angle)} .025',
               axisangle=f'0 0 1 {angle}',size=f'{radius} .00704 .0008',
               mass='0',rgba='.15 .45 .55 .65',contype=0,conaffinity=0)
        el(rotor,'site',name=n+'_drag',size='.001')
        el(b,'site',name=n+'_thrust',size='.003')
        el(act,'motor',name=n+'_force',site=n+'_thrust',gear='0 0 1 0 0 0')
        # External air drag acts on the spinning assembly; joint motor torque
        # is internal and reacts on its parent. Do not add it to the body again.
        el(act,'motor',name=n+'_reaction',site=n+'_drag',gear=f'0 0 0 0 0 {sign}')
        el(act,'motor',name=n+'_spin_motor',joint=n+'_spin')
        # Servo cases are fixed to each joint's parent. Opposing stations mirror
        # their offsets to cancel lateral imbalance in the straight configuration.
        side=sign if mirror else 1
        for axis,base,pos in [('roll',parent,f'{side*.082} 0 0'),('pitch',a,f'0 {side*.075} 0')]:
            el(base,'geom',name=n+'_'+axis+'_case',type='box',size='.012 .006 .012',
               pos=pos,mass=SERVO['mass_kg'],contype=0,conaffinity=0)
            limit=SERVO['rated_Nm']
            el(act,'position',name=n+'_'+axis+'_servo',joint=n+'_'+axis,kp=2,kv=.06,
               ctrlrange='-.75 .75',forcerange=f'{-limit} {limit}')
    def drive(parent,side,axis,x):
        n=f'{side}_spool_1_{axis}';spools.append(n)
        pos=f'{x} 0 -.10'
        el(parent,'geom',name=n+'_case',type='box',size='.019 .010 .018',pos=pos,
           mass=spec['mass_kg'],contype=0,conaffinity=0)
        b=el(parent,'body',name=n+'_body',pos=pos)
        el(b,'joint',name=n,axis='0 0 1',limited='false',damping='.003',armature='.0001')
        el(b,'geom',name=n+'_drum',type='cylinder',pos='0 0 .019',
           size=f'{spool_radius} .005',mass='0',contype=0,conaffinity=0,rgba='.25 .3 .35 1')
        el(b,'geom',type='cylinder',size='.012 .014',mass=spec['hardware_allowance_kg'],rgba='.7 .5 .2 1')
        el(act,'motor',name=n+'_motor',joint=n)
    def holes(b,side,i,z):
        for axis in ['x','y']:
            for sign,label in [(1,'plus'),(-1,'minus')]:
                x,y=(0,sign*OFFSET) if axis=='x' else (-sign*OFFSET,0)
                el(b,'site',name=f'{side}_{axis}_{label}_{i}',pos=f'{x} {y} {z}',size='.0007')
    count=int(COUNTS.sum())
    L=length/count
    def trunk(parent,side,sign):
        base=el(parent,'body',name=side+'_base',pos=f'{sign*.084} 0 0',quat=f'.7071067812 0 {-sign*.7071067812} 0')
        holes(base,side,0,0);b=base
        for i in range(1,count+1):
            b=el(b,'body',name=f'{side}_diskbody_{i}',pos='0 0 0' if i==1 else f'0 0 {-L}')
            for axis,vec in [('x','1 0 0'),('y','0 1 0')]:
                n=f'{side}_bend_{i}_{axis}';shapes.append(n)
                el(b,'joint',name=n,axis=vec,range='-.72 .72',stiffness=stiffness,damping=2./ratio,armature='.00002')
            el(b,'geom',name=f'{side}_rod_{i}',type='capsule',fromto=f'0 0 0 0 0 {-L}',size='.002',mass=.002*ratio,rgba='.5 .35 .7 1')
            el(b,'geom',name=f'{side}_disk_{i}',type='cylinder',pos=f'0 0 {-L/2}',size='.040 .002',mass='.006',rgba='.2 .65 .7 1')
            holes(b,side,i,-L)
        # A single antagonistic pair per axis routes through all four disks.
        for axis in ['x','y']:
            for label in ['plus','minus']:
                n=f'{side}_cable_1_{axis}_{label}';cables.append(n)
                t=el(tend,'spatial',name=n,width='.0005',rgba='.95 .6 .15 1')
                for i in range(count+1):el(t,'site',site=f'{side}_{axis}_{label}_{i}')
                el(act,'motor',name=n+'_pull',tendon=n,ctrlrange='-80 0')
        tip=el(b,'body',name=side+'_tip',pos=f'0 0 {-L}',quat=f'.7071067812 0 {sign*.7071067812} 0')
        el(tip,'geom',type='box',pos=f'{.004 if side=="left" else -.004} 0 0',size='.004 .004 .004',mass='.005')
        sensor(tip,side+'_imu');return tip
    # Outward left branch, middle bridge, outward right branch.
    trunk(root,'left',-1)
    middle_end=trunk(root,'middle',1)
    station=el(middle_end,'body',name='station_b',pos='.084 0 0')
    el(station,'geom',type='box',pos='0 0 -.17',size='.045 .028 .022',mass='.12',rgba='.15 .2 .25 1')
    el(station,'geom',type='box',pos='0 0 -.13',size='.04 .025 .008',mass='.035')
    trunk(station,'right',1)
    rotor(root,'rotor_a',1);rotor(station,'rotor_b',-1)
    # Keep the same left/middle/right x,y ordering as the cable pairs.
    drive(root,'left','x',-.045);drive(root,'left','y',.045)
    drive(root,'middle','x',0);drive(station,'middle','y',0)
    drive(station,'right','x',-.045);drive(station,'right','y',.045)
    eq=el(m,'equality');el(eq,'connect',name='compact_latch',site1='left_imu',site2='right_imu',active='false',solref='.02 1',solimp='.95 .99 .001')
    E.indent(m);atomic_write(output/'compact.xml',E.tostring(m,encoding='unicode'))
    target=json.loads((ROOT/'inline_ring_target.json').read_text())
    if output==ROOT and target['segment_length_m']!=length:
        raise ValueError('Recompute the docking target for this length')
    info=dict(model_path=str(output/'compact.xml'),design='compact',rotors=rotors,shape_joints=shapes,spools=spools,cables=cables,spool_radius_m=spool_radius,spool_servo=spec,vector_servo=SERVO,motor_torque_limit=spec["rated_Nm"],tendon_preload_N=32.,segment_length_m=length,joint_stiffness=stiffness,disks_per_segment=count,disk_diameter_m=.08,rotor_dynamics=spin,prop_center_offset_m=0.,rotor_lateral_offset_m=0.,station_half_length_m=.084,layout="inline",ring_sections_rad=target['sections_rad'] if length==target['segment_length_m'] else None,flow_sensor_offset_m=[0,0,-.205])
    atomic_write(output/'compact_info.json',json.dumps(info,indent=2));return info
if __name__=='__main__':build()
