"""Four reaction wheels in a square pyramid, based on paper Fig. 1.

Manim Community 0.20.1:
  manim -t --format mov -r 1080,1440 --fps 24 --media_dir media pyramidal_configuration_animation.py FourWheelPyramid

Wheel centers are the midpoints of the square base edges. Each wheel plane
is parallel to its corresponding triangular pyramid face. Beta=58 degrees
is the inclination of that FACE to the base; each shaft is its normal and
therefore has an elevation of 90-beta=32 degrees above the base plane.
Each flywheel has an independent motor and a short coaxial output shaft.
Motor stators attach through separate brackets to a fixed rectangular frame;
the frame is not a shared transmission or a set of joined rotating shafts.
A fixed camera shows a 15-second turntable rotation of the complete assembly,
with independent illustrative wheel spin, not a simulated attitude maneuver.
The background is fully transparent; render to an alpha-capable MOV or WebM.
"""
from manim import *
import numpy as np

config.background_color = "#000000"
config.background_opacity = 0.0
config.transparent = True
config.pixel_width = 1080
config.pixel_height = 1440
config.frame_rate = 24
config.frame_width = 9
config.frame_height = 12

INK = "#151515"
GOLD = "#D6A22C"
RIM = "#A87919"
BLUE = "#287FAE"
GUIDE = "#797979"


def pyramid_geometry(beta=58*DEGREES, apothem=1.95, base_z=-0.18):
    """Derive wheel centers/normals from the actual pyramid faces."""
    r=apothem
    corners=np.array([[-r,r,base_z],[-r,-r,base_z],
                      [r,-r,base_z],[r,r,base_z]],dtype=float)
    apex=np.array([0.,0.,base_z+r*np.tan(beta)])
    positions=[]
    normals=[]
    for i in range(4):
        p,q=corners[i],corners[(i+1)%4]
        positions.append((p+q)/2)
        n=np.cross(q-p,apex-p)
        normals.append(n/np.linalg.norm(n))
    return corners,apex,positions,normals


def motor_geometry(position,axis,frame_z):
    """Local independent drive and its separate, nonrotating mounting foot."""
    center=position-0.42*axis
    downward=-OUT+axis*np.dot(OUT,axis)
    downward/=np.linalg.norm(downward)
    clamp_bottom=center+0.215*downward
    foot=clamp_bottom.copy()
    foot[2]=frame_z
    return center,clamp_bottom,foot


def shaft_arrow(start, end, color, thickness=0.02, height=0.14, base_radius=0.055):
    """Low-mesh cylindrical arrow; a cone needs only two axial segments."""
    start,end=np.array(start),np.array(end)
    axis=(end-start)/np.linalg.norm(end-start)
    rod=Line3D(start=start,end=end-height*axis,thickness=thickness,
               color=color,resolution=(2,12))
    tip=Cone(direction=axis,base_radius=base_radius,height=height,
             resolution=(2,12),fill_color=color,fill_opacity=1,
             stroke_width=0,checkerboard_colors=False).shift(end)
    return VGroup(rod,tip).set_shade_in_3d(True)


def tilted_disk(center, axis):
    """Build a flywheel around local Z, then tilt it onto a fixed shaft."""
    radius, thickness = 0.53, 0.16
    disk = Cylinder(radius=radius, height=thickness, resolution=(2, 36),
                    fill_color=GOLD, fill_opacity=1, checkerboard_colors=False,
                    stroke_width=0.25, stroke_color="#B07A24")
    # Distinct markings make axial spin visible even though the disk is round.
    marks = VGroup()
    for side in (-1, 1):
        z = side*(thickness/2+0.004)
        face_marks=VGroup()
        face_marks.add(Circle(radius=0.45, color=RIM, stroke_width=3).shift(OUT*z))
        for phi in (0, TAU/3, 2*TAU/3):
            direction = np.array([np.cos(phi), np.sin(phi), 0])
            face_marks.add(Line(direction*0.11+OUT*z, direction*0.40+OUT*z,
                                color="#8A5B20", stroke_width=4))
        tick = Dot(radius=0.045, color=INK).move_to([0.43, 0, z])
        face_marks.add(tick)
        face_marks.add(Circle(radius=0.11, color="#684820", fill_color="#B9802B",
                              fill_opacity=1, stroke_width=1).shift(OUT*z))
        # Treat coplanar face markings as one depth layer; otherwise Cairo's
        # center-depth sorting can incorrectly hide half a spoke behind a cap.
        face_depth=VectorizedPoint(OUT*z)
        for mob in face_marks.get_family():
            mob.z_index_group=face_depth
        marks.add(face_depth,face_marks)
    wheel = VGroup(disk, marks)
    wheel.set_shade_in_3d(True)
    rotation_axis = np.cross(OUT,axis)
    rotation_angle = np.arccos(np.dot(OUT,axis))
    wheel.rotate(rotation_angle,axis=rotation_axis,about_point=ORIGIN)
    wheel.shift(center)
    return wheel


class FourWheelPyramid(ThreeDScene):
    def construct(self):
        beta=58*DEGREES
        corners,apex,positions,directions=pyramid_geometry(beta)
        self.set_camera_orientation(phi=64*DEGREES,theta=-52*DEGREES,
                                    zoom=1.10,frame_center=[0,0,1.0])

        # The base has been rotated 45 degrees around Z relative to the
        # previous diamond; existing wheel centers now lie on edge midpoints.
        guides=VGroup()
        for i in range(4):
            guides.add(DashedLine(corners[i],corners[(i+1)%4],
                                 dash_length=0.10,color=GUIDE,stroke_width=1.5))
            guides.add(DashedLine(corners[i],apex,dash_length=0.10,
                                 color=GUIDE,stroke_width=1.5))
        guides.set_shade_in_3d(True)
        self.add(guides)

        # Body axes rotate together with the spacecraft assembly.
        origin=np.array([0.,0.,corners[0,2]])
        axes=VGroup()
        axis_labels=[]
        for vector,text in [(RIGHT,r"X_B"),(UP,r"Y_B"),(OUT,r"Z_B")]:
            tip=origin+vector*(3.25 if text!=r"Z_B" else 4.05)
            axes.add(shaft_arrow(start=origin,end=tip,color=INK,thickness=0.017,
                                 height=0.15,base_radius=0.055))
            axis_labels.append(MathTex(text,font_size=30,color=INK).move_to(tip+vector*0.30))
        self.add(axes)
        self.add_fixed_orientation_mobjects(*axis_labels)

        # Four independent stators attach to the fixed frame via brackets.
        # Only each local short output shaft transmits torque to its flywheel.
        frame_z=corners[0,2]-0.90
        frame=VGroup()
        feet=[]
        drive_shafts=[]
        for position,axis in zip(positions,directions):
            center,clamp_bottom,foot=motor_geometry(position,axis,frame_z)
            feet.append(foot)
            frame.add(Line3D(start=foot,end=clamp_bottom,thickness=0.045,
                             color="#8795A2",resolution=(2,12)))
            motor=Cylinder(radius=0.19,height=0.44,direction=axis,
                           resolution=(2,16),fill_color="#526982",fill_opacity=1,
                           checkerboard_colors=False,stroke_width=0)
            motor.move_to(center)
            frame.add(motor)
            clamp=Cylinder(radius=0.215,height=0.07,direction=axis,
                           resolution=(2,20),fill_color="#35495D",fill_opacity=1,
                           checkerboard_colors=False,stroke_width=0).move_to(center)
            frame.add(clamp)
            pad=Prism(dimensions=[0.27,0.27,0.065],fill_color="#A9B5BE",
                      fill_opacity=1,stroke_color="#778996",stroke_width=0.5)
            frame.add(pad.move_to(foot))
            # Motor front is at -0.20 along the axis, wheel rear at -0.08.
            # This 0.12-long shaft is local to ONE motor and rotates with it.
            output=Cylinder(radius=0.055,height=0.12,direction=axis,
                            resolution=(2,14),fill_color="#A7B6C3",fill_opacity=1,
                            checkerboard_colors=False,stroke_width=0)
            drive_shafts.append(output.move_to(position-0.14*axis))
        frame_radius=max(np.linalg.norm(f[:2]) for f in feet)
        frame_corners=np.array([[-frame_radius,frame_radius,frame_z],
                                [-frame_radius,-frame_radius,frame_z],
                                [frame_radius,-frame_radius,frame_z],
                                [frame_radius,frame_radius,frame_z]])
        for i in range(4):
            frame.add(Line3D(start=frame_corners[i],end=frame_corners[(i+1)%4],
                             thickness=0.045,color="#8795A2",resolution=(2,12)))
        self.add(frame)

        shafts=VGroup()
        for position,axis in zip(positions,directions):
            # The blue arrow is an axis-direction indicator outside the
            # front flywheel face. It must not run through the motor body.
            shafts.add(shaft_arrow(start=position+axis*0.12,end=position+axis*0.95,
                                   color=BLUE,thickness=0.023,height=0.13,
                                   base_radius=0.055))
        self.add(shafts)

        wheels=[]
        for i,(position,axis,output) in enumerate(zip(positions,directions,drive_shafts)):
            wheel=VGroup(tilted_disk(position,axis),output)
            wheels.append(wheel)

        # Keep the original camera pose and turn the entire model once.
        # Wheel spin must use the CURRENT body-axis directions and centers.
        self.remove(guides,axes,frame,shafts)
        assembly=VGroup(guides,axes,frame,shafts,*wheels)
        label_offsets=[label.get_center()-origin for label in axis_labels]
        # Cairo must redraw these labels even though the assembly updater
        # controls their positions; otherwise it caches them as a background.
        for label in axis_labels:
            label.add_updater(lambda mob,dt: None)
        spin_rates=[0.80,-1.05,1.20,-0.90]
        turn_angle=0.0

        def animate_assembly(mob,dt):
            nonlocal turn_angle
            body_rotation=rotation_matrix(turn_angle,OUT)
            for wheel,position,axis,speed in zip(wheels,positions,directions,spin_rates):
                wheel.rotate(speed*dt,axis=body_rotation@axis,
                             about_point=origin+body_rotation@(position-origin))
            step=TAU*dt/15
            mob.rotate(step,axis=OUT,about_point=origin)
            turn_angle+=step
            body_rotation=rotation_matrix(turn_angle,OUT)
            # Move LaTeX labels with the body axes while keeping them readable.
            for label,offset in zip(axis_labels,label_offsets):
                label.move_to(origin+body_rotation@offset)

        assembly.add_updater(animate_assembly)
        self.add(assembly)
        self.wait(15)
