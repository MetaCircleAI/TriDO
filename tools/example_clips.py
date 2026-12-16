"""Generate independent examples and exercise rig-free loading and replay."""
from pathlib import Path
import sys
import tempfile
import numpy as np


def generate(folder):
    folder.mkdir(exist_ok=True)
    for i, fps in enumerate((24, 30, 60)):
        side = 18 + i*7
        y,x = np.mgrid[:side,:side]
        rest = np.stack([x*.015, 1-y*.015, np.zeros_like(x)], -1).reshape(-1,3).astype('f')
        a = (y[:-1,:-1]*side + x[:-1,:-1]).flatten()
        faces = np.concatenate([np.stack([a,a+side,a+1],1),np.stack([a+1,a+side,a+side+1],1)])
        fields = dict(rest=rest, faces=faces, fps=fps, frame_count=20)
        if i == 0:
            fields['initial_velocities'] = np.broadcast_to(np.array([.1,0,0],dtype='f'),rest.shape)
        if i:
            mask = y.flatten()==0
            pins = np.repeat(rest[mask][None],20,axis=0)
            pins[:,:,0] += np.arange(20)[:,None]*.001
            fields.update(pin_mask=mask,pin_frames=pins)
        if i==2:
            body = np.array([[.15,.7,-.1],[.25,.7,-.1],[.2,.85,-.1],[.2,.75,-.2]],dtype='f')
            frames = np.repeat(body[None],20,axis=0)
            frames[:,:,2] += np.arange(20)[:,None]*.006
            fields.update(body_frames=frames,body_faces=[[0,1,2],[0,3,1],[1,3,2],[2,3,0]])
        np.savez(folder/f'cloth{fps}.npz', **fields)


def test(root):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    from nedo.train.clips import ClipDataset, load_clip
    dataset=ClipDataset(root,'cuda')
    rng=torch.Generator().manual_seed(77)
    seen=set()
    for _ in range(3):
        clip=dataset.sample(rng,steps=128,factor=10)
        name=clip.garment
        seen.add(name)
        assert clip.num_steps==128 and abs(clip.dt-1/(int(name[5:])*10))<1e-12
        replay=dataset.sample(rng,steps=18,factor=1,replay=dataset.descriptor)
        assert replay.garment==name and torch.equal(replay.body_frames[:13],clip.body_frames[::10])
        if clip.pin_frames is not None:
            assert torch.equal(replay.pin_frames[:13],clip.pin_frames[::10])
    assert len(seen)==3
    bounded=ClipDataset(root,'cuda',max_frames=14)
    for idx,source in enumerate(dataset.clips):
        cached=bounded.clips[idx]
        assert len(cached.body_frames)==14
        for key in ('body_frames','pin_frames'):
            tensor=getattr(cached,key)
            if tensor is not None:
                assert tensor.untyped_storage().nbytes()==tensor.numel()*tensor.element_size()
        for steps in (1,10,11,128):
            full,small=[ds.sample(rng,steps=steps,factor=10,replay={'motion':idx}) for ds in (dataset,bounded)]
            assert torch.equal(full.body_frames,small.body_frames)
            if full.pin_frames is not None:
                assert torch.equal(full.pin_frames,small.pin_frames)
            if source.garment=='cloth24':
                assert torch.all(small.initial_velocities[:,0]==.1)
            else:
                assert small.initial_velocities is None
    with np.load(root/'cloth60.npz') as data:
        good=dict(data)
    shifted = good['pin_frames'].copy()
    shifted[1:,:,0] += .05
    np.savez(root/'second.npz',**{**good, 'pin_frames':shifted, 'fps':48})
    np.savez(root/'other.npz',**{**good, 'rest':good['rest']*2, 'initial_positions':good['rest']})
    np.savez(root/'free.npz',**{k:v for k,v in good.items() if not k.startswith('pin_')})
    multi=ClipDataset(root,'cuda')
    assert len(multi)==6 and len(multi.names)==5
    def sample(name):
        out=multi.sample(rng,steps=8,factor=1,replay={'motion':multi.clip_names.index(name)})
        assert multi.descriptor['name']==name
        return out
    first,second=sample('cloth60'),sample('second')
    assert first.rest is second.rest and first.garment == second.garment
    assert first.body_faces is second.body_faces
    assert first.dt != second.dt and not torch.equal(first.pin_frames,second.pin_frames)
    assert len({first.garment,sample('free').garment,sample('other').garment})==3
    for key,value in [('fps',0),('frame_count',21),('faces',[[-1,0,1]]),('pin_mask',[True]),
                      ('initial_velocities',np.zeros((3,3))),('initial_velocities',np.full_like(good['rest'],np.inf)),
                      ('body_frames',np.full((20,4,3),np.nan)),('body_faces',[[0,1,4]])]:
        path=root/'bad.npz'
        np.savez(path,**{**good,key:value})
        try:load_clip(path)
        except ValueError:continue
        raise AssertionError(key)
    print('Passed mixed frame rates, replay, bounded interpolation, velocities and eight malformed inputs')


if __name__=='__main__':
    if len(sys.argv)==2:
        generate(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as folder:
            generate(Path(folder))
            test(Path(folder))
