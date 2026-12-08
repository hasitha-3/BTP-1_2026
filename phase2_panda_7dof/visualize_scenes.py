#!/usr/bin/env python3
"""Render real Panda dataset scenes and QST predictions without a display server."""
import argparse, importlib, inspect, json, os, random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
try:
    import pybullet as p
    import pybullet_data
except ImportError:
    raise SystemExit('Install PyBullet in venv310: python -m pip install pybullet')
from model import QuotientSpaceDataset

NAMES = ['Feasible','DOF1 fail','DOF2 fail','DOF3 fail','DOF4 fail','DOF5 fail','DOF6 fail','DOF7 fail']

def make_model():
    mod = importlib.import_module('model')
    candidates=[]
    for _, cls in inspect.getmembers(mod, inspect.isclass):
        if cls.__module__ != mod.__name__ or not issubclass(cls, torch.nn.Module): continue
        try: params=list(inspect.signature(cls.forward).parameters)
        except (TypeError, ValueError): continue
        if all(k in params for k in ('state','obstacles','padding_mask')): candidates.append(cls)
    if not candidates:
        raise RuntimeError('Could not find model class with forward(state, obstacles, padding_mask) in model.py')
    cls=candidates[0]; sig=inspect.signature(cls.__init__)
    defaults={'d_model':128,'n_heads':8,'num_layers':3,'dropout':0.35}
    kwargs={k:v for k,v in defaults.items() if k in sig.parameters}
    print('Model class:',cls.__name__,'args:',kwargs)
    return cls(**kwargs)

def load_panda(urdf=None):
    if p.connect(p.DIRECT)<0: raise RuntimeError('PyBullet DIRECT connection failed')
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    path=str(Path(urdf).expanduser().resolve()) if urdf else str(Path(pybullet_data.getDataPath())/'franka_panda'/'panda.urdf')
    if not os.path.isfile(path): raise FileNotFoundError(f'Panda URDF not found: {path}. Pass --urdf /path/to/panda.urdf')
    rid=p.loadURDF(path,useFixedBase=True)
    joints=[]; links={}
    for j in range(p.getNumJoints(rid)):
        info=p.getJointInfo(rid,j); jname=info[1].decode(); lname=info[12].decode(); links[lname]=j
        if info[2]==p.JOINT_REVOLUTE and jname.startswith('panda_joint'): joints.append(j)
    joints.sort(key=lambda j:p.getJointInfo(rid,j)[1])
    if len(joints)!=7: joints=[j for j in range(p.getNumJoints(rid)) if p.getJointInfo(rid,j)[2]==p.JOINT_REVOLUTE][:7]
    if len(joints)!=7: raise RuntimeError(f'Expected 7 revolute joints, found {len(joints)}')
    return rid,joints,links.get('panda_hand',joints[-1]),path

def fk_points(rid,joints,ee_link,q):
    for j,v in zip(joints,q): p.resetJointState(rid,j,float(v))
    p.performCollisionDetection()
    pts=[np.zeros(3)]
    for j in joints: pts.append(np.asarray(p.getLinkState(rid,j,computeForwardKinematics=True)[4]))
    ee=np.asarray(p.getLinkState(rid,ee_link,computeForwardKinematics=True)[4])
    if np.linalg.norm(pts[-1]-ee)>1e-5: pts.append(ee)
    return np.asarray(pts),ee

def cylinder(ax,x,y,z,r,h):
    t=np.linspace(0,2*np.pi,28); zz=np.linspace(z-h/2,z+h/2,2); T,Z=np.meshgrid(t,zz)
    ax.plot_surface(x+r*np.cos(T),y+r*np.sin(T),Z,color='grey',alpha=.4,linewidth=0,shade=True)
    for ze in (z-h/2,z+h/2): ax.plot(x+r*np.cos(t),y+r*np.sin(t),np.full_like(t,ze),color='.25',lw=.4)

def set_equal(ax, points):
    a=np.vstack(points); lo=a.min(axis=0)-.2; hi=a.max(axis=0)+.2; c=(lo+hi)/2; span=max((hi-lo).max(),.8)/2
    ax.set_xlim(c[0]-span,c[0]+span); ax.set_ylim(c[1]-span,c[1]+span); ax.set_zlim(max(-.05,c[2]-span),c[2]+span)
    try: ax.set_box_aspect((1,1,1))
    except Exception: pass

def render(sample,pred,conf,n,idx,rid,joints,ee_link,out):
    s,ee_s=fk_points(rid,joints,ee_link,sample['start_config']); g,ee_g=fk_points(rid,joints,ee_link,sample['goal_config'])
    obs=sample.get('obstacles',[]); radius=float(sample.get('obstacle_radius',.1)); height=float(sample.get('obstacle_height',.45))
    fig=plt.figure(figsize=(12,9),dpi=170); ax=fig.add_subplot(111,projection='3d'); ax.view_init(elev=25,azim=-55)
    for o in obs: cylinder(ax,float(o['x']),float(o['y']),float(o['z']),radius,height)
    ax.plot(s[:,0],s[:,1],s[:,2],'-o',color='#1769aa',lw=4,ms=4,label='Robot at start')
    ax.plot(g[:,0],g[:,1],g[:,2],'--o',color='#e07a1f',lw=2.5,ms=3,alpha=.9,label='Robot at goal')
    ax.scatter(*ee_s,s=100,marker='o',color='#1769aa',edgecolors='white',label='Start end-effector')
    ax.scatter(*ee_g,s=300,marker='*',color='#d62728',edgecolors='black',label='TARGET: goal end-effector')
    ax.plot([ee_s[0],ee_g[0]],[ee_s[1],ee_g[1]],[ee_s[2],ee_g[2]],':',color='black',lw=1.4)
    ax.scatter([0],[0],[0],marker='+',s=80,color='black',label='Robot base')
    points=[s,g,ee_s.reshape(1,3),ee_g.reshape(1,3)]
    if obs: points.append(np.array([[o['x'],o['y'],o['z']] for o in obs]))
    set_equal(ax,points)
    true=int(sample['label']); ok=true==pred
    ax.set_title(f'Scene {n:02d} | Panda 7-DOF | {len(obs)} obstacles\nTrue: {NAMES[true]} ({true}) | Predicted: {NAMES[pred]} ({pred}) | {"CORRECT" if ok else "MISCLASSIFIED"} | confidence={conf:.1%}',fontsize=11,pad=16,weight='bold')
    ax.set_xlabel('X (m)',labelpad=7); ax.set_ylabel('Y (m)',labelpad=7); ax.set_zlabel('Z (m)',labelpad=7)
    ax.legend(loc='upper left',bbox_to_anchor=(.01,.98),fontsize=8,framealpha=.9); ax.grid(True,alpha=.25)
    fig.text(.5,.025,'Blue = start | Orange dashed = goal | Red star = target (goal end-effector) | Grey cylinders = recorded obstacles',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.93]); fig.savefig(out,dpi=200,bbox_inches='tight'); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',default='dataset.json'); ap.add_argument('--weights',default='best_model_weights.pth'); ap.add_argument('--count',type=int,default=5); ap.add_argument('--seed',type=int,default=2026); ap.add_argument('--urdf',default=None); ap.add_argument('--indices',default=None,help='Comma-separated dataset indices'); ap.add_argument('--output-dir',default='visualized_scenes'); ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if not Path(args.dataset).is_file(): raise SystemExit('Dataset missing: '+args.dataset)
    if not Path(args.weights).is_file(): raise SystemExit('Weights missing: '+args.weights)
    ds=QuotientSpaceDataset(args.dataset,split=None); raw=getattr(ds,'data',None)
    if raw is None or not len(raw): raise RuntimeError('Expected QuotientSpaceDataset.data to contain raw samples; check model.py')
    if args.indices:
        indices=[int(x.strip()) for x in args.indices.split(',') if x.strip()][:args.count]
        if any(i<0 or i>=len(raw) for i in indices): raise SystemExit(f'Indices must be 0..{len(raw)-1}')
    else:
        by={}
        for i,x in enumerate(raw): by.setdefault(int(x.get('label',-1)),[]).append(i)
        labels=list(by); random.shuffle(labels); indices=[]
        while labels and len(indices)<min(args.count,len(raw)):
            for lab in list(labels):
                if by[lab]: indices.append(random.choice(by[lab])); by[lab].remove(indices[-1])
                if len(indices)>=min(args.count,len(raw)): break
                if not by[lab]: labels.remove(lab)
    if not indices: raise SystemExit('No sample indices selected')
    device=torch.device('cpu' if args.device=='cpu' else ('cuda' if args.device=='cuda' or (args.device=='auto' and torch.cuda.is_available()) else 'cpu'))
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA requested but unavailable')
    print('Device:',device,'| samples:',len(raw),'| indices:',indices)
    model=make_model().to(device); weights=torch.load(args.weights,map_location=device)
    if isinstance(weights,dict) and 'model_state_dict' in weights: weights=weights['model_state_dict']
    model.load_state_dict(weights); model.eval()
    outdir=Path(args.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    rid,joints,ee_link,urdf=load_panda(args.urdf); print('Panda URDF:',urdf)
    summary=[]
    try:
        with torch.no_grad():
            for n,idx in enumerate(indices,1):
                item=ds[idx]; state=item['state'].unsqueeze(0).to(device); obstacles=item['obstacles'].unsqueeze(0).to(device); mask=item['padding_mask'].unsqueeze(0).to(device)
                probs=torch.softmax(model(state,obstacles,mask),dim=-1)[0]; pred=int(probs.argmax()); conf=float(probs[pred]); sample=raw[idx]; true=int(sample['label'])
                filename=f'scene_{n:02d}_sample_{idx}_true{true}_pred{pred}.png'; render(sample,pred,conf,n,idx,rid,joints,ee_link,outdir/filename)
                summary.append({'scene':n,'dataset_index':idx,'true_label':true,'true_class':NAMES[true],'predicted_label':pred,'predicted_class':NAMES[pred],'confidence':conf,'num_obstacles':len(sample.get('obstacles',[])),'image':filename})
                print(f'[{n}/{len(indices)}] sample={idx} true={NAMES[true]} predicted={NAMES[pred]} confidence={conf:.1%} -> {filename}')
        (outdir/'scene_predictions.json').write_text(json.dumps(summary,indent=2))
        imgs=[(r,plt.imread(outdir/r['image'])) for r in summary]; cols=2 if len(imgs)>1 else 1; rows=(len(imgs)+cols-1)//cols
        fig,axs=plt.subplots(rows,cols,figsize=(16,7*rows),squeeze=False)
        for ax in axs.flat: ax.axis('off')
        for ax,(r,img) in zip(axs.flat,imgs): ax.imshow(img); ax.set_title(f"Sample {r['dataset_index']} | true: {r['true_class']} | predicted: {r['predicted_class']} ({r['confidence']:.1%})",fontsize=10)
        fig.tight_layout(); fig.savefig(outdir/'all_scenes_contact_sheet.png',dpi=150,bbox_inches='tight'); plt.close(fig)
        print('\nFinished. Files saved in:',outdir.resolve()); print('Combined image:',(outdir/'all_scenes_contact_sheet.png').resolve())
    finally: p.disconnect()
if __name__=='__main__': main()
