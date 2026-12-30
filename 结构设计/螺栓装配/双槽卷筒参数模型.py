"""双槽卷筒的可编辑源模型。使用 CadQuery 2.x，输出到当前工作目录。单位 mm。
Z=0 为法兰贴合面，Z=10 为穿绳操作面。修改尺寸后需重新核对孔间壁厚、绳路和轴向间隙。
"""
import math
from pathlib import Path
import cadquery as cq

outer_diameter = 28.0
core_diameter = 24.0
bore_diameter = 6.7
height = 10.0
rim_thickness = 1.0
pitch_diameter = 14.0
clearance_diameter = 3.2
pocket_radius = 7.8           # 藏结孔中心距轴线
pocket_diameter = 4.4
pocket_floor = 0.6
feed_diameter = 1.6
mouth_fillet = 0.55
feed_positions = [(225, 2.8), (135, 7.2)]  # 从外端看，极角与距法兰高度

def cylinder(radius, z, length, x=0., y=0.):
    return cq.Solid.makeCylinder(radius, length, cq.Vector(x, y, z))

def annulus(diameter, z, length):
    return cylinder(diameter/2,z,length).cut(cylinder(bore_diameter/2,z-1,length+2))

def drum():
    thickness = rim_thickness
    body = annulus(core_diameter,0,height)
    body = body.fuse(*[annulus(outer_diameter,z,thickness) for z in (0,(height-thickness)/2,height-thickness)])
    body = body.clean()
    for i in range(4):
        angle = i*math.pi/2
        x,y = pitch_diameter/2*math.cos(angle),pitch_diameter/2*math.sin(angle)
        body = body.cut(cylinder(clearance_diameter/2,-1,height+2,x,y))
    for degrees,z in feed_positions:
        angle = math.radians(degrees)
        axis = cq.Vector(-1/math.sqrt(2),(-1 if degrees==225 else 1)/math.sqrt(2),0) if degrees in (135,225) else cq.Vector(math.cos(angle),math.sin(angle),0)
        center = axis.multiply(pocket_radius)
        body = body.cut(cylinder(pocket_diameter/2,pocket_floor,height,center.x,center.y))
        start = center + cq.Vector(0,0,z)
        direction = axis.multiply(outer_diameter/2)+cq.Vector(0,0,z)-start
        body = body.cut(cq.Solid.makeCylinder(feed_diameter/2,direction.Length,start,direction.normalized()))
        mouth = axis.multiply(core_diameter/2)+cq.Vector(0,0,z)
        edge = [e for e in body.Edges() if (e.Center()-mouth).Length < feed_diameter*0.55]
        assert edge, "未找到径向孔口，请复核开孔高度"
        body = body.fillet(mouth_fillet,edge)
    body = body.clean()
    assert body.isValid() and len(body.Solids())==1
    return body

if __name__ == '__main__':
    part = drum()
    print('Volume (mm^3)',part.Volume())
    for name in ('drum.step','drum.stl'):
        if Path(name).exists():
            raise FileExistsError(name)
    cq.exporters.export(part,'drum.step')
    part.exportStl('drum.stl',tolerance=.006,angularTolerance=.07,relative=False)
