"""CPU recovery and collision-free joint-space search; no hardware transport."""
import math,time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from clearance import ClearanceGate, box_clearance


def return_geometry(model, aperture_m):
    gate = ClearanceGate(model)
    if aperture_m is None:
        return PairGeometry(gate)  # historical, preview-only captures have no width feedback
    from capstone_curobo.cad_clearance import CadClearanceRefiner, PARK_PAIR_EXCLUSIONS, configure_gripper_geometry
    from capstone_curobo.profiles import active_profile

    profile = active_profile()
    exclusions = frozenset()
    if (profile.get('use_park_collision_exclusions_on_return') is True
            and Path(model).resolve() == profile['navigation_robot'] == profile['park_robot']):
        exclusions = PARK_PAIR_EXCLUSIONS
    configure_gripper_geometry(gate, aperture_m)
    return PairGeometry(gate, refiner=CadClearanceRefiner(gate.kin), exclusions=exclusions)


class PairGeometry:
    def __init__(self,gate,*,refiner=None,exclusions=frozenset()):
        self.gate=gate;self.names=list(gate.kin['collision_link_names'])
        self.refiner = refiner
        self.excluded_pairs = exclusions
        self.checked_columns = None
        if refiner is not None:
            self.refinement_boxes = {box['name']: box for box in gate.boxes}
            self.tray_transform = np.eye(3)  # assembly boxes are already in the arm-base frame
        self.centers={k:np.asarray([s['center'] for s in gate.spheres[k]]) for k in self.names}
        self.radii={k:np.asarray([s['radius'] for s in gate.spheres[k]]) for k in self.names}
        ignored=gate.kin.get('self_collision_ignore',{});buffers=gate.kin.get('self_collision_buffer',{})
        self.pairs=[(a,b,float(buffers.get(a,0))+float(buffers.get(b,0)))
                    for i,a in enumerate(self.names) for b in self.names[i+1:]
                    if b not in ignored.get(a,[]) and a not in ignored.get(b,[])]
        self.pair_radii={(a,b):self.radii[a][:,None]+self.radii[b][None,:]+buffer for a,b,buffer in self.pairs}
        self.keys=[('environment',k,b['name'],b['margin_m']) for k in gate.environment_collision_links for b in gate.boxes]
        self.keys += [('self',a,b,0.) for a,b,_ in self.pairs]
        if exclusions:
            from capstone_curobo.cad_clearance import checked_collision_columns

            self.checked_columns = checked_collision_columns(self.keys, exclusions)
            self.keys = [self.keys[index] for index in self.checked_columns]
        self.calls=0
        self.env_links=list(gate.environment_collision_links)
        self.env_radii=np.concatenate([self.radii[k] for k in self.env_links])
        self.env_starts=np.cumsum([0]+[len(self.radii[k]) for k in self.env_links[:-1]])
        self.box_centers=np.asarray([b['center'] for b in gate.boxes])
        self.box_halfdims=np.asarray([b['dims'] for b in gate.boxes])/2
        self.box_margins=np.asarray([b['margin_m'] for b in gate.boxes])
        self.tree=[];known={gate.kin['base_link']};pending=[j for j in gate.joints if j.find('child').get('link')!=gate.kin['base_link']]
        while pending:
            progressed=False
            for j in pending[:]:
                parent,child=j.find('parent').get('link'),j.find('child').get('link')
                if parent not in known:continue
                origin=np.eye(4);o=j.find('origin')
                if o is not None:
                    origin[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
                    origin[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
                axis=j.find('axis');axis=np.fromstring(axis.get('xyz') if axis is not None else '1 0 0',sep=' ');axis/=np.linalg.norm(axis)
                name=j.get('name');index=int(name[-1])-1 if name in [f'joint{i}' for i in range(1,7)] else None
                value=(gate.kin.get('lock_joints') or {}).get(name)
                if j.get('type')!='fixed' and index is None and value is None:raise ValueError('Unresolved moving joint '+name)
                self.tree.append((parent,child,origin,j.get('type'),axis,index,value));known.add(child);pending.remove(j);progressed=True
            if not progressed:raise ValueError('Unresolved kinematic tree')

    def transformed(self,qs):
        qs=np.asarray(qs);n=len(qs)
        if qs.ndim!=2 or qs.shape[1]!=6 or not np.isfinite(qs).all():raise ValueError('Invalid joint batch')
        frames={self.gate.kin['base_link']:np.broadcast_to(np.eye(4),(n,4,4))}
        for parent,child,origin,typ,axis,index,value in self.tree:
            if typ=='fixed':frames[child]=frames[parent]@origin;continue
            motion=np.broadcast_to(np.eye(4),(n,4,4)).copy();angles=qs[:,index] if index is not None else np.full(n,value)
            if typ in ('revolute','continuous'):motion[:,:3,:3]=Rotation.from_rotvec(angles[:,None]*axis).as_matrix()
            elif typ=='prismatic':motion[:,:3,3]=angles[:,None]*axis
            else:raise ValueError('Unsupported joint type '+typ)
            frames[child]=frames[parent]@origin@motion
        points={k:np.einsum('pi,nji->npj',self.centers[k],frames[k][:,:3,:3])+frames[k][:,None,:3,3] for k in self.names}
        return points,frames

    def batch(self,qs):
        points,frames=self.transformed(qs);n=len(qs)
        bounds={k:((points[k]-self.radii[k][None,:,None]).min(axis=1),(points[k]+self.radii[k][None,:,None]).max(axis=1)) for k in self.names}
        env_points=np.concatenate([points[k] for k in self.env_links],axis=1)
        delta=np.abs(env_points[:,:,None,:]-self.box_centers)-self.box_halfdims
        signed=np.linalg.norm(np.maximum(delta,0),axis=3)+np.minimum(delta.max(axis=3),0)-self.env_radii[None,:,None]
        env=np.minimum.reduceat(signed,self.env_starts,axis=1)-self.box_margins
        gaps=[env.reshape(n,-1)]
        for a,b,buffer in self.pairs:
            lo_a,hi_a=bounds[a];lo_b,hi_b=bounds[b]
            lower=np.linalg.norm(np.maximum(np.maximum(lo_a-hi_b,lo_b-hi_a),0),axis=1)-buffer
            near=lower<=.01
            if near.any():
                for row in np.flatnonzero(near):
                    lower[row]=(cdist(points[a][row],points[b][row])-self.pair_radii[a,b]).min()
            gaps.append(lower[:,None])
        clearances = np.concatenate(gaps, axis=1)
        if self.checked_columns is not None:
            clearances = clearances[:, self.checked_columns]
        if self.refiner is not None:
            self.refiner.refine(clearances, self.keys, frames, self.refinement_boxes, self.tray_transform, 0.)
        return clearances, frames['grasp_tcp'][:, :3, 3]

    def path_distances(self,path):
        values=[];tcp=[]
        for offset in range(0,len(path),32):
            a,b=self.batch(path[offset:offset+32]);values.append(a);tcp.append(b)
        return np.concatenate(values),np.concatenate(tcp)

    def recovery_constraints(self,q,gaps,floors=None,eps=1e-5):
        # At a nearest-sphere switch the minimum is nonsmooth. Constrain all
        # nearby primitive contacts against the PAIR's previous minimum,
        # rather than trusting one branch of the finite-difference minimum.
        probes=np.vstack([q,q+np.eye(6)*eps]);points,_=self.transformed(probes)
        constraints=[];rhs=[];pair_J=np.zeros((len(gaps),6))
        boxes={b['name']:b for b in self.gate.boxes}
        for index,gap in enumerate(gaps):
            if gap>=.004:continue
            kind,a,b,margin=self.keys[index]
            bound=min(float(gap),0.) if floors is None else max(min(float(gap),0.),float(floors[index]))
            if kind=='environment':
                box=boxes[b];delta=np.abs(points[a]-box['center'])-np.asarray(box['dims'])/2
                values=np.linalg.norm(np.maximum(delta,0),axis=2)+np.minimum(delta.max(axis=2),0)-self.radii[a]-margin
                if gap >= 0 and values[0].min() < 0:
                    continue  # CAD-proven pair: sphere derivatives would enforce a false contact
                local=np.flatnonzero(values[0]<bound+.003);values=values[:,local]
            else:
                base=cdist(points[a][0],points[b][0])-self.pair_radii[a,b]
                if gap >= 0 and base.min() < 0:
                    continue  # candidate edges still undergo refined checks for this pair
                ia,ib=np.where(base<bound+.003)
                values=np.linalg.norm(points[a][:,ia,:]-points[b][:,ib,:],axis=2)-self.pair_radii[a,b][ia,ib]
                # A finite-difference probe cannot introduce a new minimum from
                # omitted contacts if their initial gap exceeds its motion bound.
                movement=np.linalg.norm(points[a]-points[a][0],axis=2).max()+np.linalg.norm(points[b]-points[b][0],axis=2).max()
                if movement>=.001:
                    raise ValueError('Derivative probe exceeds selected-contact guard')
            if not values.shape[1]:continue
            constraints.append(((values[1:]-values[0])/eps).T);rhs.append(bound-values[0])
            pair_J[index]=(values[1:].min(axis=1)-gap)/eps
        return np.concatenate(constraints),np.concatenate(rhs),pair_J
    def distances(self,q):
        self.calls += 1
        if self.refiner is not None or self.checked_columns is not None:
            return self.batch(np.asarray(q)[None, :])[0][0]
        frames=self.gate.transforms(q)
        points={k:self.centers[k]@frames[k][:3,:3].T+frames[k][:3,3] for k in self.names}
        bounds={k:((points[k]-self.radii[k][:,None]).min(axis=0),(points[k]+self.radii[k][:,None]).max(axis=0)) for k in self.names}
        gaps=[]
        for link in self.gate.environment_collision_links:
            for box in self.gate.boxes:
                gaps.append(float(np.min(box_clearance(points[link],self.radii[link],box['center'],box['dims'])))-box['margin_m'])
        for a,b,buffer in self.pairs:
            lo_a,hi_a=bounds[a];lo_b,hi_b=bounds[b]
            lower=float(np.linalg.norm(np.maximum(np.maximum(lo_a-hi_b,lo_b-hi_a),0)))-buffer
            if lower>.01:
                gaps.append(lower);continue
            distances=cdist(points[a],points[b])-self.pair_radii[a,b]
            gaps.append(float(distances.min()))
        return np.asarray(gaps)

def escape(geometry,start,goal,limits,max_steps=600):
    q=np.array(start);path=[q.copy()];g=geometry.distances(q);best=np.minimum(g,0);log=[]
    for iteration in range(max_steps):
        if np.all(g>=0):return path,{'found':True,'steps':iteration,'history':log}
        eps=1e-5
        active=g<.004;bad=g<0
        # Preserve each link/obstacle pair, not the identity of its nearest sphere.
        constraints,rhs,J=geometry.recovery_constraints(q,g,best)
        goal_direction=(goal-q)/max(np.linalg.norm(goal-q),1e-6)
        cost=-J[bad].mean(axis=0)-.002*goal_direction
        bound=math.radians(.5)
        bounds=[(max(-bound,limits[i,0]-q[i]),min(bound,limits[i,1]-q[i])) for i in range(6)]
        fit=linprog(cost,A_ub=-constraints,b_ub=-rhs,bounds=bounds,method='highs')
        if not fit.success:return path,{'found':False,'reason':'No feasible local recovery direction','steps':iteration,'history':log}
        step=fit.x;accepted=False
        for scale in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625]:
            candidate=q+scale*step
            n=max(3,int(np.ceil(np.max(np.abs(candidate-q))/np.radians(.025)))+1)
            along,_=geometry.path_distances(np.linspace(q,candidate,n))
            previous,following=along[:-1],along[1:]
            running_best=np.maximum.accumulate(np.vstack([best,along]),axis=0)[1:]
            monotonic=np.all(along>=np.minimum(running_best,0)-1e-6)
            no_new=np.all(following[previous>=0]>=-1e-8)
            next_g=along[-1]
            if monotonic and no_new and np.sum(np.minimum(next_g,0))>np.sum(np.minimum(g,0))+1e-8:
                accepted=True;break
        if not accepted:
            return path,{'found':False,'reason':'No strictly improving verified recovery step','steps':iteration,'step_deg':np.degrees(step).tolist(),'history':log}
        q=candidate;g=next_g;best=np.maximum(best,np.minimum(along.max(axis=0),0));path.append(q.copy())
        log.append({'worst_gap_m':float(g.min()),'violating_pairs':int((g<0).sum())})
    return path,{'found':False,'reason':'Recovery search step limit','steps':max_steps,'history':log}

def edge_clear(geometry,a,b,step_deg=.25):
    n=max(2,int(np.ceil(np.max(np.abs(b-a))/np.radians(step_deg)))+1)
    gaps,_=geometry.path_distances(np.linspace(a,b,n))
    return bool(np.all(gaps>=0))

def connect_clear(geometry,start,goal,limits,timeout=15.):
    """Checked direct connection, with bidirectional RRT fallback for obstacles."""
    if np.any(geometry.distances(start)<0) or np.any(geometry.distances(goal)<0):
        raise ValueError('Clear-space search needs collision-free endpoints')
    if edge_clear(geometry,start,goal):return [start,goal],{'method':'validated direct connection','nodes':2}
    rng=np.random.default_rng(46);trees=[([np.array(start)],[-1]),([np.array(goal)],[-1])];deadline=time.monotonic()+timeout
    def extend(tree,target):
        nodes,parents=tree;index=int(np.argmin(np.linalg.norm(np.asarray(nodes)-target,axis=1)));a=nodes[index]
        delta=target-a;distance=np.linalg.norm(delta);b=a+delta*min(1.,.12/max(distance,1e-12))
        if not edge_clear(geometry,a,b):return None,False
        nodes.append(b);parents.append(index);return len(nodes)-1,distance<=.12
    def trace(tree,index):
        path=[]
        while index>=0:path.append(tree[0][index]);index=tree[1][index]
        return path[::-1]
    iterations=0
    while time.monotonic()<deadline and iterations<3000:
        side=iterations%2;other=1-side;iterations+=1
        sample=trees[other][0][0] if rng.random()<.2 else rng.uniform(limits[:,0],limits[:,1])
        a,_=extend(trees[side],sample)
        if a is None:continue
        target=trees[side][0][a]
        for _ in range(80):
            b,met=extend(trees[other],target)
            if b is None:break
            if met:
                first=trace(trees[side],a);second=trace(trees[other],b)
                path=first+second[-2::-1]
                if side==1:path=path[::-1]
                return path,{'method':'bidirectional RRT-Connect','nodes':sum(len(t[0]) for t in trees),'iterations':iterations}
    raise ValueError('Collision-free search exhausted its time/node budget')

if __name__=='__main__':
    from pathlib import Path
    import json
    import default_pose as d
    from clearance import ClearanceGate
    latest=json.loads((d.ROOT/'runs/live-preview/latest.json').read_text())
    _,_,off,_,limits=d.configuration();start=np.radians(latest['result']['start_deg'])+off;goal=np.radians(latest['result']['goal_deg'])+off
    geometry=PairGeometry(ClearanceGate(d.MODEL));t=time.perf_counter();path,report=escape(geometry,start,goal,limits)
    report.update(elapsed_s=time.perf_counter()-t,calls=geometry.calls,last_deg=np.degrees(path[-1]-off).tolist())
    output={'path_model_rad':np.asarray(path).tolist(),'report':report}
    (d.ROOT/'runs/recovery-probe.json').write_text(json.dumps(output))
    print(json.dumps({k:v for k,v in report.items() if k!='history'}))
