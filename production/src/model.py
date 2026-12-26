"""HAL commercial geometry. Evaluate the project dimensions and assembly
recipes from analytic surfaces. Nothing here reads a mesh, drawing or raster.
The physical axes are X across the chassis, Y up and Z forward, in metres.
"""
from design import *
from codec import save,decoded
from collections import defaultdict
from math import pi,cos,sin,sqrt,acos
import numpy as np
A=np.asarray
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-16)

def grid(tex,us,vs,point,normal,uv=None,smooth=True):
    # Pick the short diagonal on curved panels, with alternating ties.
    us,vs=tuple(us),tuple(vs)
    samples=[(u,v) for v in vs for u in us]
    xyz=np.array([point(*q) for q in samples],float)
    x,y,w,h=AT[tex]
    charts=np.array([uv(*q) if uv else q for q in samples],float)
    coords=(charts*(w,h)+(x,y))/1024
    idx=np.arange(len(samples)).reshape(len(vs),len(us))
    a,b,c,d=[z.ravel() for z in (idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])]
    ac=np.sum((xyz[a]-xyz[c])**2,axis=1)
    bd=np.sum((xyz[b]-xyz[d])**2,axis=1)
    invert=np.where(abs(ac-bd)<1e-12,(a+a//len(us))%2,bd<ac)
    quad=np.where(invert[:,None],np.column_stack((b,c,d,a)),np.column_stack((a,b,c,d)))
    faces=quad[:,[0,1,2,2,3,0]].reshape(-1,3)
    verts=xyz[faces]
    cross=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    use=np.linalg.norm(cross,axis=1)>1.e-10
    faces=faces[use]
    if not len(faces):return
    unit=norm(cross[use])
    outward=normal(verts[use].mean(1)) if callable(normal) else normal
    rev=np.einsum('ij,ij->i',unit,np.broadcast_to(outward,unit.shape))<0
    faces[rev]=faces[rev,::-1]
    unit[rev]*=-1
    if smooth and len(faces)>2:
        # Angle weighting keeps the highlights stable on long thin coachwork.
        acc=np.zeros_like(xyz)
        for j in range(3):
            origin=xyz[faces[:,j]]
            s=norm(xyz[faces[:,(j+1)%3]]-origin)
            t=norm(xyz[faces[:,(j+2)%3]]-origin)
            scale=np.array([acos(v) for v in np.clip(np.sum(s*t,axis=1),-1,1)])
            np.add.at(acc,faces[:,j],unit*scale[:,None])
        for left,right in [(idx[:,0],idx[:,-1]),(idx[0],idx[-1])]:
            if np.max(abs(xyz[left]-xyz[right]))<1e-8:
                acc[left]=acc[right]=acc[left]+acc[right]
        normals=norm(acc)[faces]
        bad=np.sum(normals*unit[:,None],axis=2)<.55
        normals=np.where(bad[:,:,None],unit[:,None],normals)
    else:normals=np.broadcast_to(unit[:,None],(len(faces),3,3))
    # Discard sub-nanounit numerical noise and negative zero before export.
    normals=np.round(normals,10)+0.0
    groups[group].append((xyz[faces],coords[faces],normals))

S=(0.,1.)
def steps(k,l):return np.linspace(0,1,1+(l if far else k))
def box(p,size,tex,decals=None):
    # Inset six planar faces and close the twelve bevels and eight corners.
    # Mounting faces remain on the specified planes. Keep trim and switchgear sharp.
    p=A(p,float);h=A(size,float)*.5
    chamfer=0.
    if not far and min(h)>.032 and (max(h)>.46 or decals or tex in ('amber','rubber','red','chrome')):
        used=sum(sum(len(t[0]) for t in sub) for sub in groups.values())
        if used<3600:chamfer=min(.023,min(h)*.18)
    span=h-chamfer
    for i in range(3):
        for sign in (-1,1):
            outward=np.eye(3)[i]*sign
            u=np.eye(3)[2 if i!=2 else 0]*(-sign if i==0 else sign if i==2 else 1)
            v=np.eye(3)[0 if i==1 else 1]
            centre=p+outward*h[i]
            grid((decals or {}).get((i,sign),tex),S,S,lambda a,b:centre+span*((2*a-1)*u+(1-2*b)*v),outward,smooth=False)
    if not chamfer:return
    for i in range(3):
        for s in (-1,1):
            for t in (-1,1):
                u=np.eye(3)[(i+1)%3]*s
                v=np.eye(3)[(i+2)%3]*t
                def edge(a,b):
                    return p+(u+v+np.eye(3)[i]*(2*a-1))*span+chamfer*((1-b)*u+b*v)
                grid(tex,S,S,edge,u+v,smooth=False)
    for i in range(8):
        signs=np.array([1 if i&(1<<j) else -1 for j in range(3)])
        pts=p+span*signs+np.diag(signs*chamfer)
        grid(tex,S,S,lambda a,b:pts[2 if b else int(a)],signs,smooth=False)
def rod(a,b,r,tex='rubber',k=6,ends=False):
    a=A(a,float);b=A(b,float)
    axis=norm(b-a)
    u=norm(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
    v=np.cross(axis,u)
    samples=np.linspace(0.,1.,k+1)
    def ray(t):return r*(u*cos(2*pi*t)+v*sin(2*pi*t))
    def normal(pts):
        d=pts-a
        return d-(d@axis)[:,None]*axis
    grid(tex,samples,S,lambda t,z:a+(b-a)*z+ray(t),normal)
    if ends:
        for centre,d in [(a,-axis),(b,axis)]:
            grid(tex,samples,S,lambda t,s:centre+s*ray(t),d,lambda t,s:(.5+.49*s*cos(t*2*pi),.5-.49*s*sin(t*2*pi)),False)
def roadwheel(side,z,r,x,segments,rear,inside=False,coach=False):
    # Radial section. Raised rim bead, recessed rear hub, curved sidewall,
    # front and rear tyre shoulders, and a separate inboard closing disc.
    half=.202 if coach else .211
    dish=.088 if rear else .19
    if inside:
        profile=[(0,.169),(.84,.209),(1,half)]
    elif far:
        profile=[(0,.293),(.572,.225),(.87,.27),(1,half)]
    else:
        profile=[(0,.316),(.168,.317),(.213,.288),(.265,dish+.049),
                 (.413,dish),(.486,.194),(.531,.272),(.566,.28),(.61,.245),
                 (.711,.282),(.840,.285),(.932,.269),(.98,.232),(1,half)]
    def vertex(a,d,q):
        return side*(x+r*q),r*(1+d*sin(a)),z+r*d*cos(a)
    def wheel_uv(a,d):return .5-.498*side*d*cos(a),.5-.498*d*sin(a)
    angles=np.linspace(0,2*pi,segments+1)
    grid('wheel',angles,range(len(profile)),lambda a,j:vertex(a,*profile[j]),(side,0,0),lambda a,j:wheel_uv(a,profile[j][0]))
    band=[(1,half),(1,-half)] if far or inside else [(1,half),(1,-.169),(.968,-.218)]
    grid('tread',angles,range(len(band)),lambda a,j:vertex(a,*band[j]),lambda q:(q-[0,r,z])*[0,1,1],lambda a,j:(j/(len(band)-1),a/(2*pi)))
    grid('tire',angles,S,lambda a,d:vertex(a,d*band[-1][0],band[-1][1]),(-side,0,0),wheel_uv)
    if not far and not inside and coach:
        for a in np.arange(10)*pi/5:
            y=r*(1+.31*sin(a));s=z+r*.31*cos(a)
            rod((side*(x+.102*r),y,s),(side*(x+.256*r),y,s),.014,'chrome',6,True)

def count():return sum(len(t[0]) for sub in groups.values() for t in sub)

def wheels(ax,r,w,dual=True):
    global group
    twins=dual and not far
    weight=(16 if far else 60)*len(ax)+(12*(len(ax)-1) if twins else 0)
    target=1560 if far else 8580
    n=max(8 if far else 16,4*round((target-count())/(weight*4)))
    if tiny:n=8
    for i,z in enumerate(ax):
        group=f'tire{i+1}Shape'
        for side in (-1,1):
            roadwheel(side,z,r,w-.365*r,n,i>0)
            if i and twins:roadwheel(side,z,r,w-.897*r,n,True,True)
    group='body'


def slab(a,b,h,H,w,tex,sides=None,x=0):
    assert b>a and H>h and w>0
    box((x,(H+h)/2,(a+b)/2),(2*w,H-h,b-a),tex,sides)

def sides(tex):return {(0,d):tex for d in (-1,1)}

def eaves(a,b,y,h,w,tex):
    # Rolled roof edge following an elliptical quadrant at both gutters
    r=min(.17,w*.15);n=2 if far else 7
    slab(a,b,y,y+h,w-r,tex)
    for d in [-1,1]:
        def point(u,v):return (d*(w-r+r*cos(u)),y+h*sin(u),a+v*(b-a))
        angles=np.linspace(0,pi/2,n+1)
        grid(tex,angles,S,point,lambda p:(p-[d*(w-r),y,0])*[1,1,0],lambda u,v:(u*2/pi,v))
        for v in S:
            c=A([d*(w-r),y,a+v*(b-a)])
            grid(tex,angles,S,lambda u,t:c+t*(A(point(u,v))-c),(0,0,2*v-1),lambda u,t:(.5+.47*t*cos(u),.5+.47*t*sin(u)))

def wings(ax,r,w,colour='ruby'):
    for z in ax:
        for d in [-1,1]:
            a=np.linspace(-.12,pi+.12,7 if far else 21)
            def pos(t,u,v):return (d*(w+.012-.7*r*v),r+r*(1.105+.115*u)*sin(t),z+r*(1.105+.115*u)*cos(t))
            grid(colour,a,S,lambda t,u:pos(t,u,0),(d,0,0),lambda t,u:(.5+.28*t,u))
            for u in [1] if far else S:
                grid(colour if u else 'rubber',a,S,lambda t,v:pos(t,u,v),lambda p:(p-[0,r,z])*[0,1,1]*(2*u-1),lambda t,v:(.5+.28*t,v))
            if not far:
                for t in (a[0],a[-1]):grid(colour,S,S,lambda u,v:pos(t,u,v),(0,-1,0))
                slab(z-r*1.23,z-r*1.17,.18,r,.29*r,'rubber',x=d*(w-.32*r))

def skirts(a,b,ax,r,w):
    z=a
    for x in sorted(ax):
        if x+r<a or x-r>b:continue
        if x-r*1.15>z:slab(z,x-r*1.15,r*.96,2.17*r,w,'ruby',sides('panel'))
        z=x+r*1.15
    if b>z:slab(z,b,r*.96,2.17*r,w,'ruby',sides('panel'))

def chassis(a,b,ax,r,w):
    for d in [-1,1]:
        slab(a,b,r*1.22,r*1.69,.077,'iron',x=d*.425)
    if far:return
    for zz in ax:
        rod((-.75*w,r,zz),(.75*w,r,zz),r*.19,'iron',12)
        rod((-.18,r,zz),(.18,r,zz),r*.37,'iron',12,True)
        for d in [-1,1]:
            for i in range(3):slab(zz-.58+i*.09,zz+.58-i*.09,r*1.23-i*.026,r*1.23-i*.026+.024,.058,'steel',x=d*.48)
    for z in np.linspace(a+.15,b-.15,6):box((0,1.4*r,z),(.9,.13,.09),'iron')
    rod((.38,r*.78,a-.04),(.38,r*.78,b-.54),.047,'steel',10,True)

def mirrors(z,h,w):
    for d in [-1,1]:
        x=d*(w+.177)
        box((x,h,z),(.16,.306,.07),'rubber',{(2,-1):'mirror'})
        if not far:
            for dy in [-.114,.114]:
                rod((d*(w-.07),h+1.5*dy,z-.12),(x,h+dy,z),.017,'iron')

def lights(a,b,r,w,h,front=True):
    for d in [-1,1]:
        x=d*w*.81
        if front:
            box((x,h,b+.026),(.232,.229,.106),'chrome',{(2,1):'head'})
            box((x,h+.157,b+.014),(.134,.065,.06),'amber')
        box((x,r*1.47,a-.02),(.191,.14,.068),'rubber',{(2,-1):'red'})
        if not far:
            box((x,r*1.47+.094,a-.022),(.163,.048,.065),'amber')
            box((x,r*1.47-.094,a-.022),(.163,.041,.065),'white')
    for d,z in [(-1,a)]+([(1,b)] if front else []):
        box((0,r*.88,z+d*.052),(2*w+.044,.171,.144),'chrome' if old else 'rubber')
        box((0,r*.88,z+d*.132),(.48,.115,.024),'black',{(2,d):'plate'})

def nosing(z,b,lo,y,w,r,light):
    # Crown slopes down to the radiator. The bonnet, hinges and side louvres are separate.
    half=w*(.625 if old else .945)
    f=y-(.125 if old else .235)
    slab(z,b,lo,f,half,'ruby',sides('vents') if old else None)
    grid('ruby',steps(12,3),S,lambda u,v:((2*u-1)*half,f+(y-f)*(1-v)+.043*sin(u*pi),z+(b-z)*v),(0,1,0))
    for d in [-1,1]:
        grid('ruby',S,S,lambda u,v:(d*half,f+(1-u)*(y-f)*v,z+(b-z)*u),(d,0,0))
    if old and not far:
        # Raised centre hinge, torpedo lamp bowls and a swept front apron
        for d in [-1,1]:
            x=d*w*.81
            rod((x,light,b-.154),(x,light,b+.011),.123,'iron',16,True)
            rod((x,light,b+.007),(x,light,b+.069),.142,'chrome',20,True)
            rod((x,light-.024,b-.081),(d*w*.73,r*1.09,b-.109),.032,'iron')
            rod((d*half*.89,f,b+.025),(d*half*.89,r*1.124,b+.025),.021,'chrome')
            box((d*w*.74,r*1.079,b-.102),(.49,.067,.309),'ruby')
        rod((0,f+.02,b-.04),(0,f+.161,b-.04),.014,'chrome')
        for j in range(12):
            def ring(i):return (.085*cos(i*pi/6),f+.207+.085*sin(i*pi/6),b-.04)
            rod(ring(j),ring(j+1),.009,'chrome',5)
        for i in [1,5,9]:rod((0,f+.207,b-.04),ring(i),.008,'chrome',5)
    h=r*1.14
    slab(b-.016,b+.029,h,f,half*(.89 if old else .69),'chrome',{(2,1):'grille'})
    size=min(.29,(f-h)*.75)
    box((0,(h+f)*.5,b+.045),(size,size,.037),'black',{(2,1):'badge'})
    if not far:
        if old:
            rod((0,y+.01,z),(0,f+.009,b),.011,'chrome')
            for d in [-1,1]:
                rod((d*half,light,b-.18),(d*w*.81,light,b+.012),.035,'chrome')
                for zz in [z+.12,b-.14]:box((d*half,f-.11,zz),(.021,.127,.023),'steel')
        else:box((0,y-.014,z+.09),(half*1.63,.03,.15),'iron',{(1,1):'vents'})

def cabin(a,b,w,y,h,first,passengers=True,openroof=False,trailer=False):
    # Front glazing leans in at the roof. Side bays follow the door pitch.
    rake=.083 if old else .223
    z=b-rake
    if trailer:z=b
    upper='ivory' if passengers and not van else 'ruby'
    if not openroof:slab(a,z,y,h,w-.025,upper)
    else:slab(z-first,z,y,h,w-.025,upper)
    for d in [-1,1]:
        x=d*(w-.022)
        for zz in ([z-first] if not trailer else []):
            slab(zz,z,y,h,.012,upper,sides('cab'),x)
            slab(zz,z,y-.483,y,.027,'ruby',sides('door'),x)
            if not far:
                box((x,y-.153,z-first+.177),(.078,.037,.185),'chrome')
                for off in [.12,.4]:box((x,y-off,z-.023),(.078,.068,.047),'chrome')
        end=z-(first if not trailer else 0)
        if end-a>.215:
            door=.76 if passengers and d<0 and end-a>2.2 else 0
            exit=.74 if door and ('city' in key and 'intercity' not in key or trailer) else 0
            for start,length in [(end-door,door),(a,exit)]:
                if length:
                    slab(start,start+length,y,h,.026,'ruby',sides('bay'),x)
                    slab(start,start+length,y-.6,y,.033,'ruby',sides('door'),x)
                    box((x,y-.745,start+.5*length),(.179,.084,length),'steel')
            n=max(1,round((end-door-a-exit)/(.99 if 'express' not in key else 1.36)))
            for u,v in zip(np.linspace(a+exit,end-door,n+1),np.linspace(a+exit,end-door,n+1)[1:]):
                if openroof:
                    if d==1:
                        slab(u+.1,u+.25,y-.14,y+.34,w*.83,'iron')
                        slab(u+.08,u+.59,y-.162,y-.068,w*.83,'rubber')
                    continue
                slab(u,v,y,h,.014,upper,sides('bay' if passengers else 'panel'),x)
    if passengers and old and not openroof:
        for d in [-1,1]:
            box((d*w,y-.233,(a+z)*.5),(.026,.057,z-a),'ivory')
            if not far:
                for zz in [a+.189,z-.274]:
                    box((d*w,h-.104,zz),(.058,.063,.127),'amber')
    if not trailer:
        grid('screen',steps(10,2),S,lambda u,v:((2*u-1)*(w-.024),h-v*(h-y),z+v*rake+.025*sin(pi*u)),(0,0,1))
        for d in [-1,1]:
            grid(upper,S,S,lambda t,v:(d*(w-.024),h-v*(h-y),z+t*v*rake),(d,0,0))
        mirrors(z-.08,(y+h)*.5,w)
    if not openroof:
        for d,zz in [(-1,a)]+([(1,b)] if trailer else []):
            box((0,(h+y)*.5,zz+.01*d),((w-.09)*2,h-y,.037),upper,{(2,d):'bay' if passengers else 'panel'})
        eaves(a-.026,z+.044,h,.154,w+.02,upper)
        if passengers:
            for zz in np.linspace(a+.86,z-.87,2 if van else 3):
                slab(zz-.289,zz+.289,h+.15,h+.224,.427,'steel',{(1,1):'shutter'})
    else:eaves(z-first,z+.04,h,.151,w,'ivory')
    for d in [-1,1]:
        if not far:
            box((d*w,y-.014,(z+a)*.5),(.048,.037,z-a),'chrome')
            rod((d*w*.36,y+.019,b+.031),(d*w*.82,y+.31,b-.015),.013,'rubber')

def survey(k,tr):
    r,w,length,wb,over,bonnet,y,h={
    'O309D':(.367,1.04,6.34,3.5,1.09,.55,1.44,2.377),
    'O3500':(.48,1.19,8.45,4.2,1.38,1.51,1.65,2.58),
    'O4500':(.506,1.235,9.41 if 'l302' in k else 9.77,5.2 if 'l302' in k else 5.45,1.44,1.70,1.76,2.71)
    }.get(K,(.429,1.105,7.32 if '2000' in k else 7.85,3.77 if '2000' in k else 4.21,1.06,1.37,1.56,2.44))
    if tr:length,wb,over,bonnet=5.55,3.43,1.06,0
    b=length*.5;z=b-over
    return -b,b,[z,z-wb],r,w,bonnet,y,h

def bus(tr):
    a,b,ax,r,w,bn,y,h=survey(key,tr)
    z=b-bn;low=r*2.17;light=r*2
    chassis(a,b,ax,r,w)
    slab(a,z,low,y,w,'ruby',sides('belt')|{(2,-1):'panel'})
    skirts(a,z,ax,r,w-.02)
    wings(ax,r,w)
    cabin(a,z,w,y,h,1.04,True,'open_coach' in key,tr)
    if tr:
        for d in [-1,1]:rod((.65*d,.672,b-.16),(0,.67,b+.768),.054,'iron')
    else:nosing(z,b,r*1.12,y,w,r,light)
    lights(a,b,r,w,light,not tr)
    for d in [-1,1]:
        box((d*(w-.057),r*.83,ax[0]-r*1.24-.49),(.232,.082,.976),'steel')
        if not far:
            for j in range(3):box((d*(w+.015-.05*j),r*.83+.044,ax[0]-r*1.24-.49),(.021,.015,.923),'rubber')
            for x in ax:
                for zz in [x-r*1.27,x+r*1.27]:
                    box((d*w,r*1.12,zz),(.04,.053,.124),'amber')
            box((d*(w-.06),h-.067,a-.04),(.072,.054,.04),'red')
    wheels(ax,r,w,not van)

def base_shape(k,v,level):
    global group,far,groups,tiny,key
    group='body';groups=defaultdict(list);key=k
    far=level.startswith('lod');tiny=level=='lod2'
    bus('joint' in level)
    return groups

def fittings_ini(k,v):
    a,b,ax,r,w,bn,y,h=survey(k,False)
    return [f'$LIGHT_FORWARD {d*w*.81:.4f} {r*2:.4f} {b+.079:.4f}' for d in (-1,1)]+[f'$LIGHT_BACKWARD {d*w*.81:.4f} {r*1.47:.4f} {a-.054:.4f}' for d in (-1,1)]+[f'$PARTICLE_MOVEMENT vehicle_medium 0.38 {r*.78:.4f} {a-.04:.4f}']

def construct(k, v, level):
    from refit import refit
    return refit(k, level, base_shape(k, v, level))
