from pathlib import Path
ROOT=Path(__file__).resolve().parent

def build():
    parts=[]
    for name,y,color in [('left',.22,'0.1 0.65 0.85 1'),('right',-.22,'1 .45 .12 1')]:
        parts.append(f'''<body name="{name}" pos="0 {y} .075">
          <joint name="{name}_tilt" axis="0 1 0" range="-35 35" damping=".002" armature=".00002"/>
          <geom name="{name}_motor" type="cylinder" size=".01415 .016" mass=".0375" rgba="{color}"/>
          <geom type="box" size=".022 .026 .005" pos="0 0 -.021" mass=".022" rgba=".25 .3 .35 1"/>
          <geom type="cylinder" size=".06223 .0008" pos="0 0 .025" mass=".004" rgba="{color[:color.rfind(' ')]} .22" contype="0" conaffinity="0"/>
          <site name="{name}_thrust" pos="0 0 0" size=".005" rgba="{color}"/>
        </body>''')
    xml='''<mujoco model="Flying Snake | twin tilt-rotor hover">
    <compiler angle="degree"/>
    <option timestep=".002" gravity="0 0 -9.81" integrator="implicitfast"/>
    <visual><global offwidth="1280" offheight="800"/><headlight ambient=".5 .5 .5"/><map znear=".01"/></visual>
    <asset><texture name="grid" type="2d" builtin="checker" rgb1=".12 .17 .23" rgb2=".17 .23 .3" width="512" height="512"/><material name="floor" texture="grid" texrepeat="8 8" reflectance=".15"/></asset>
    <worldbody>
      <light pos="1 -1 4" dir="-1 1 -4"/>
      <geom name="ground" type="plane" size="5 5 .1" material="floor"/>
      <site name="hover_target" pos="0 0 1" type="sphere" size=".018" rgba=".3 1 .6 .4"/>
      <body name="frame" pos="0 0 1"><freejoint/><site name="imu" pos="0 0 0" size=".003"/>
        <geom name="beam" type="box" size=".012 .22 .012" mass=".045" rgba=".2 .25 .3 1"/>
        <geom name="battery" type="box" pos="0 0 -.055" size=".05 .025 .02" mass=".18" rgba=".15 .2 .25 1"/>
        <geom name="electronics" type="box" pos="0 0 .02" size=".035 .03 .008" mass=".042" rgba=".25 .65 .45 1"/>
        <geom name="navigation_module" type="box" pos="0 0 -.08" size=".015 .015 .004" mass=".008" rgba=".1 .15 .2 1"/><site name="flow_range" pos="0 0 -.085" size=".003"/>
        <geom name="wiring_mounts" type="box" size=".025 .045 .012" mass=".04" rgba=".25 .3 .35 1"/>
        <geom type="capsule" fromto="0 -.22 0 0 -.22 .075" size=".008" mass=".015" rgba=".55 .6 .65 1"/>
        <geom type="capsule" fromto="0 .22 0 0 .22 .075" size=".008" mass=".015" rgba=".55 .6 .65 1"/>
        '''+''.join(parts)+'''
      </body>
    </worldbody>
    <actuator>
      <general name="left_motor" site="left_thrust" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="0 30"/>
      <general name="right_motor" site="right_thrust" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="0 30"/>
      <position name="left_servo" joint="left_tilt" kp="1.5" kv=".025" ctrllimited="true" ctrlrange="-.610865 .610865" forcelimited="true" forcerange="-.35 .35"/>
      <position name="right_servo" joint="right_tilt" kp="1.5" kv=".025" ctrllimited="true" ctrlrange="-.610865 .610865" forcelimited="true" forcerange="-.35 .35"/>
      <motor name="left_reaction" site="left_thrust" gear="0 0 0 0 0 1"/>
      <motor name="right_reaction" site="right_thrust" gear="0 0 0 0 0 -1"/>
    </actuator>
    <sensor><gyro name="gyro" site="imu"/><accelerometer name="accelerometer" site="imu"/></sensor>
    </mujoco>'''
    (ROOT/'model.xml').write_text(xml)
if __name__=='__main__': build()
