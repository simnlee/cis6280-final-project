"""Estimate actuator and vision primitives from demonstration files 000 through 199."""
import sys
import zipfile
import numpy as np
from policy import Policy, describe, pred


def read(i):
    return np.load('../demonstrations/demo_%03d.npz' % i)


def initial(i):
    # Read just the first pair from the compressed RGB array.
    with zipfile.ZipFile('../demonstrations/demo_%03d.npz' % i) as archive:
        with archive.open('rgb.npy') as stream:
            version = np.lib.format.read_magic(stream)
            assert version == (1, 0)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            assert shape[1:] == (128, 256, 3) and not fortran and dtype == np.uint8
            return np.frombuffer(stream.read(3*128*256), dtype=dtype).reshape(shape[1:])


def phases(target):
    # Separate low wrist windows on the pick side, then find the approach
    # minima on the pick and placement sides of each transfer.
    starts = np.flatnonzero((target[:, 2] < .1) & (target[:, 0] < -.15))
    starts = starts[np.r_[True, np.diff(starts) > 1]]
    for start, end in zip(starts, np.r_[starts[1:], len(target)]):
        q = start + target[start:end, 2].argmin()
        w = np.flatnonzero((target[q:end, 0] > .015) & (target[q:end, 0] < .13))
        p = q + w[target[q+w, 2].argmin()] if len(w) else q
        yield q, p


def labels(i):
    with read(i) as d:
        r = d['robot'][:, 50:]
    y = np.full((4, 11), np.nan)
    for level, (q, p) in enumerate(phases(r)):
        if q+25 >= len(r):
            continue
        x, lateral, height = r[q, :3]
        thumb = r[q+24, 3]
        grasp = int(thumb > 1.) * 2 + int(thumb < .8)
        # The third posture approaches further left and higher.
        x += .01 * (grasp == 2)
        height -= .02 * (grasp == 2)
        slot = int(x < -.38) + 2 * int(lateral > 0)
        if not (-.292 < x < -.277 or -.462 < x < -.448) or abs(abs(lateral)-.15) > .008:
            continue
        y[slot] = [x, lateral, int(height > .07), grasp, r[q+24, 8], q, p, level, *r[p, :3]]
    # The initial wrist is directly over the first spatial slot.
    y[0, :2] = r[0, :2]
    return y


def lin(x,y,alpha):
    a=x-x.mean(0)
    k=a@a.T+alpha*np.eye(len(x))
    w=a.T@np.linalg.solve(k,y-y.mean(0))
    return np.vstack([w,y.mean(0)-x.mean(0)@w])


def adjust(X,Y,colors,release):
    # The teacher repositions the wrist over the last box after release, so
    # past grasp classes encode the expected slip of the supporting layers.
    design=[];residual=[]
    for i,y in enumerate(Y):
        previous=np.zeros(36)
        for k in np.argsort(y[:,7]):
            if not np.isfinite(y[k,7]): break
            tall,g,level=map(int,y[k,[2,3,7]])
            shape=g*3+colors[i,k]
            far=k%2
            prior=release[tall,shape,far]+[.004*level,.0015*level,[0,.055,.11,.195][level]]
            diff=(y[k,8:11]-prior)*1000
            if abs(diff[2])>5 or np.linalg.norm(diff[:2])>25: break
            this=np.eye(36)[18*tall+shape*2+far]
            design.append(np.r_[this,previous])
            residual.append(diff)
            previous+=this
    design=np.array(design);residual=np.array(residual)
    w=lin(design,residual,.25)
    for _ in range(4):
        errors=pred(design,w)-residual
        good=np.linalg.norm(errors[:,:2],axis=1)<5
        w=lin(design[good],residual[good],.25)
    correction=w[:36].reshape(2,9,2,3)+w[-1,:]
    slip=w[36:-1].reshape(2,9,2,3)+[4,1.5,0]
    return correction*.001,slip*.001


def fit(X,Y):
    visual=[];colors=[]
    for slot in range(4):
        features,color=describe(X,slot)
        colors.append(color)
        ok=np.isfinite(Y[:,slot,2])
        f=features[ok]
        y=Y[ok,slot,:4]*np.array([1000,1000,1,1])
        alpha=[3.,4.,1.,2.][slot]
        estimate=np.zeros_like(y)
        for fold in range(5):
            val=np.arange(len(f))%5==fold
            estimate[val]=pred(f[val],lin(f[~val],y[~val],alpha))
        print(slot,"RMS mm / classification errors",np.mean((estimate[:,:2]-y[:,:2])**2,0)**.5,(np.rint(estimate[:,2:])!=y[:,2:]).sum(0))
        visual.append(lin(f,y,alpha))

    colors=np.stack(colors,1)
    poses=[[] for _ in range(9)]
    lifts=[[[] for _ in range(9)] for _ in range(2)]
    releases=[[[[],[]] for _ in range(9)] for _ in range(2)]
    for i in range(len(Y)):
        with read(i) as demo:
            r=demo['robot'][:,50:].astype(float)
        for slot,y in enumerate(Y[i]):
            if not np.isfinite(y[2]): continue
            q,p,level=map(int,y[5:8])
            if p-q<120 or p-q>270: continue
            shape=int(y[3])*3+colors[i,slot]
            tall=int(y[2])
            poses[shape].append(np.stack([r[q-4,3:],r[q+21,3:]]))
            lift=q+np.flatnonzero(r[q:p,2]>r[q,2]+.001)[0]-1
            lifts[tall][shape].append(r[lift+1:lift+11,:2]-r[lift,:2])
            releases[tall][shape][slot%2].append(r[p,:3]-[.004*level,.0015*level,[0,.055,.11,.195][level]])
    poses=np.array([np.median(s,axis=0) for s in poses])
    lift=np.array([[np.median(s,axis=0) for s in h] for h in lifts])
    release=np.array([[[np.median(t,axis=0) for t in s] for s in h] for h in releases])
    correction,slip=adjust(X,Y,colors,release)
    with read(0) as d:
        return dict(slip=slip,correction=correction,poses=poses,lift=lift,release=release,visual=visual,scale=d['scale'],home=d['robot'][0,53:])


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv)>1 else 200
    if not 100 <= n <= 200:
        raise ValueError("Specify a development prefix of 100 through 200 layouts.")
    X = np.array([initial(i) for i in range(n)])
    Y = np.array([labels(i) for i in range(n)])
    print(f"Extracted {np.isfinite(Y[:,:,2]).sum()} usable labels.")
    fitted = fit(X,Y)
    assert all(np.isfinite(v).all() for v in fitted.values())
    np.savez_compressed('parameters.npz', **fitted)
    policy = Policy()
    lengths = []
    for x in X:
        policy.reset()
        cmd = policy.step(x)
        lengths.append(len(policy.commands))
        assert cmd.shape == (5,25) and cmd.dtype == np.float32
        assert np.isfinite(policy.commands).all() and np.max(abs(policy.commands)) <= 1.
    print("Controls including final pause",min(lengths),max(lengths))
