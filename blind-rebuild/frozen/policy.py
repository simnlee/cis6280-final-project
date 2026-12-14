"""Code as Policies. Coordinates in metres, joint angles in radians."""
from pathlib import Path
import numpy as np


class Policy:
    def __init__(self):
        with np.load(Path(__file__).with_name("parameters.npz")) as archive:
            self.p = dict(archive)
        self.reset()

    def reset(self):
        self.commands = None
        self.clock = 0

    def step(self, rgb):
        if self.commands is None:
            self.commands = self.stack_on_goal(rgb)
        cmd = self.commands[self.clock:self.clock+5]
        self.clock += 5
        if len(cmd) < 5:
            cmd = np.pad(cmd, ((0, 5-len(cmd)), (0, 0)))
        return cmd.astype(np.float32)

    def stack_on_goal(self, rgb):
        # Pick up all four boxes, stack them on the goal, and keep the hand clear.
        boxes = self.detect_boxes(np.asarray(rgb))
        self.target = np.r_[boxes[0][0], .205, self.p['home']]
        self.queue = []
        support_height = 0.
        # Place the shorter boxes first. Prefer the purple and orange boxes as supports.
        for level, box in enumerate(sorted(boxes, key=lambda b: (b[1], -(b[2]%3), -(b[2]//3)))):
            self.pick_and_place(box, level, support_height)
            support_height += .085 if box[1] else .055
        self.wait(15)
        return np.vstack(self.queue)

    def pick_and_place(self, box, level, support):
        pos, tall, shape, far = box
        group = shape//3
        opened, closed = self.p['poses'][shape]
        x, y = pos
        x -= .010*(group==2)
        z = .06249 + .015*tall + .020*(group==2)
        release = self.p['release'][tall,shape,far].copy()
        correction = self.p['correction'][tall,shape,far]
        slip = self.p['slip'][tall,shape,far]
        release[:2] += correction[:2] + [.004,.002] - .80*slip[:2]
        release[2] += support+.001
        transit = max(.215, support+.18)
        self.move_z(transit,.008)
        self.move_fingers(opened,8)
        self.move_xy([x,y],.010)
        self.move_z(z,.004)
        self.move_fingers(closed,15)
        self.wait(10)
        self.lift_and_carry(self.p['lift'][tall,shape],release)
        self.move_z(release[2],.002)
        self.move_fingers(opened,25)
        self.wait(5)
        self.move_z(release[2]+.12,.008)

    def lift_and_carry(self, drift, release):
        xy=self.target[:2].copy()
        cruise=max(release[2]+.10, self.target[2]+.16)
        for correction in drift:
            self.move_to(np.r_[xy+correction,self.target[2]+.006],1)
        self.move_z(cruise,.006)
        self.move_xy(release[:2],.005)

    def wait(self,n):
        self.queue.append(np.zeros((n,25)))

    def move_to(self, xyz, steps):
        end=self.target.copy()
        end[:3]=xyz
        self.interpolate(end,steps)

    def move_z(self, z, speed):
        self.move_to(np.r_[self.target[:2],z],int(np.ceil(abs(self.target[2]-z)/speed)))

    def move_xy(self, xy, speed):
        start=self.target[:2].copy()
        delta=np.asarray(xy)-start
        for j in range(1,1+int(np.ceil(np.max(abs(delta))/speed))):
            self.move_to(np.r_[start+np.clip(delta,-j*speed,j*speed),self.target[2]],1)

    def move_fingers(self,pose,n):
        self.interpolate(np.r_[self.target[:3],pose],n)

    def interpolate(self,end,n):
        if n<1:return
        delta=(end-self.target)/self.p['scale']
        n=max(n,int(np.ceil(abs(delta).max()-1e-6)))
        self.queue.append(np.tile(np.clip(delta/n,-1,1),(n,1)))
        self.target=end

    def detect_boxes(self,img):
        results=[]
        for slot in range(4):
            f,color=describe(img[None],slot)
            x,y,height,grasp=pred(f,self.p['visual'][slot])[0]
            pos=np.array([x,y])*.001
            results.append((pos,int(height>.5),3*int(np.clip(round(grasp),0,2))+int(color[0]),slot%2))
        return results


SLOTS=[[(36,66),(188,86)],[(24,60),(163,100)],[(59,51),(162,64)],[(47,47),(140,74)]]
V,U=np.mgrid[-12:12,-11:11]+0.5
def features(X,slot):
    crops=np.stack([X[:,v-12:v+12,u-11:u+11] for u,v in SLOTS[slot]],1).astype(float)
    r,g,b=crops.transpose(4,0,1,2,3)
    chroma=np.stack([(b-r)/136,(r-b)/175,(b-g)/89-.65*(b-r)/89],axis=1)
    color=chroma[:,:,:,9:15,8:14].mean(axis=(2,3,4)).argmax(1)
    signal=chroma[np.arange(len(X)),color]
    bg=np.median(np.concatenate([signal[:,:,:,:2],signal[:,:,:,-2:]],-1),axis=(2,3),keepdims=True)
    mask=np.clip((signal-bg)/(1-bg),0,1)
    mask=np.clip((mask-.16)/.74,0,1)
    if slot==0: mask[:,0]*=(U>-6.5)&(V>-9)
    if slot==1: mask[:,0]*=(U<6.5)&(V>-9)
    if slot==2: mask[:,0]*=(U>-6.5)
    if slot==3: mask[:,0]*=(U<6.5)
    def mean(a):return (a*mask).sum((2,3))/area
    area=mask.sum((2,3)).clip(1)
    u,v=mean(U),mean(V)
    du,dv=U-u[:,:,None,None],V-v[:,:,None,None]
    vec=np.hstack([u,v,np.sqrt(area),np.sqrt(mean(du**2)),np.sqrt(mean(dv**2)),mean(du*dv)/np.sqrt(area),np.eye(3)[color]])
    return vec,color,mask
def hand(X):
    r=X[:,37:58,15:47].astype(float).min(-1)
    s=X[:,49:77,162:203].astype(float).min(-1)
    return np.hstack([np.clip((a-115)/115,0,1).reshape(len(r),-1) for a in [r,s]])

def describe(x,slot):
    vec,col,mask=features(x,slot)
    scalars=[10.,10.,.5,5.][slot]
    pieces=[vec*scalars,mask.reshape(len(x),-1)]
    if slot==0: pieces.append(hand(x)*1.25)
    if slot==2: pieces.append(np.eye(3)[col])
    f=np.column_stack(pieces)
    return np.pad(f,((0,0),(0,3500-f.shape[1]))),col

def pred(x,w):return x@w[:-1]+w[-1]
