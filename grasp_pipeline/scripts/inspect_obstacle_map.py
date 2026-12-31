"""Show the saved obstacle-map surfaces; never opens a camera or robot."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from capstone_curobo.frames import DepthFrame, surface_in_mask
from capstone_curobo.review_geometry import ReviewGeometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--object', type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    pipeline = run/'pipeline'
    output = run/f'obstacle-inspection-{args.object:03}'
    output.mkdir(exist_ok=True)
    frame = DepthFrame.load(pipeline/'frame.npz')
    with np.load(pipeline/'map/map.npz', allow_pickle=False) as data:
        surface = data['surface_points'].copy()
    with np.load(pipeline/f'candidates/{args.object:03}/object.npz', allow_pickle=False) as data:
        mask = data['mask'].copy()
        saved_object = data['points'].copy()
    pick = json.loads((run/'pick.json').read_text())
    with np.load(pick['snapshot'], allow_pickle=False) as data:
        rgb = data['rgb'].copy()
        metadata = json.loads(str(data['meta']))
    intr = metadata['color_intrinsics']
    if any(abs(v) > 1e-12 for v in intr['coeffs']):
        raise ValueError('This diagnostic RGB projection requires zero distortion coefficients')
    map_info = json.loads((pipeline/'map/map.json').read_text())
    physical = json.loads((pipeline/'model/physical_model.json').read_text())
    selection = json.loads((pipeline/'selection.json').read_text())
    context = json.loads((pipeline/'review-context.json').read_text())

    # Reuse the same visibility/tolerance as the pipeline object extraction.
    local = (surface-frame.T_world_depth[:3,3]) @ frame.T_world_depth[:3,:3]
    good = local[:,2] > 0
    u = np.rint(local[:,0]/local[:,2]*frame.intrinsics[0,0]+frame.intrinsics[0,2]).astype(int)
    v = np.rint(local[:,1]/local[:,2]*frame.intrinsics[1,1]+frame.intrinsics[1,2]).astype(int)
    h,w = mask.shape
    good &= (u>=0)&(u<w)&(v>=0)&(v<h)
    visible = np.zeros(len(surface),bool)
    ids = np.flatnonzero(good)
    visible[ids] = np.abs(local[ids,2]-frame.depth_m[v[ids],u[ids]]) <= .015
    target_surface = np.zeros(len(surface),bool)
    ids = np.flatnonzero(visible)
    target_surface[ids] = mask[v[ids],u[ids]]
    expected = surface_in_mask(surface,frame,mask)
    np.testing.assert_array_equal(surface[target_surface],expected)
    assert len(expected)==len(saved_object), 'Map/object snapshot point counts disagree'

    T = np.asarray(metadata['T_color_depth'])
    color = local @ T[:3,:3].T + T[:3,3]
    rgb_uv = np.column_stack((intr['fx']*color[:,0]/color[:,2]+intr['ppx'],
                              intr['fy']*color[:,1]/color[:,2]+intr['ppy']))
    rgb_visible = visible & (color[:,2]>0) & (rgb_uv[:,0]>=0)&(rgb_uv[:,0]<rgb.shape[1]) & (rgb_uv[:,1]>=0)&(rgb_uv[:,1]<rgb.shape[0])
    blue, orange = '#25a8ec', '#ff951f'
    fig = plt.figure(figsize=(18.5,7.8),facecolor='#f5f8fc')
    fig.suptitle('What pick-rgbd treats as environment geometry',fontsize=23,fontweight='bold',y=.97)
    fig.text(.5,.905,f'{len(surface):,} saved occupied surface-voxel centers | Object {args.object}: {int(target_surface.sum())} surface points remain in the same map',
             ha='center',fontsize=12)
    grid=fig.add_gridspec(1,3,width_ratios=(1,1,1.15),left=.025,right=.98,top=.84,bottom=.20,wspace=.14)

    rgb_ax=fig.add_subplot(grid[0,0]);rgb_ax.imshow(rgb)
    for subset,color_value in ((rgb_visible&~target_surface,blue),(rgb_visible&target_surface,orange)):
        rgb_ax.scatter(*rgb_uv[subset].T,s=5,c=color_value,alpha=.65,linewidths=0)
    rgb_ax.set_title('Saved map projected onto original RGB',fontsize=12)
    rgb_ax.set_xlim(0,rgb.shape[1]);rgb_ax.set_ylim(rgb.shape[0],0);rgb_ax.axis('off')

    depth_ax=fig.add_subplot(grid[0,1])
    depth_ax.imshow(np.ma.masked_equal(frame.depth_m,0),cmap='gray',vmin=.15,vmax=1.5)
    for subset,color_value in ((visible&~target_surface,blue),(visible&target_surface,orange)):
        depth_ax.scatter(u[subset],v[subset],s=5,c=color_value,alpha=.7,linewidths=0)
    for index,obj in enumerate(selection['candidates']):
        x0,y0,x1,y1=obj['box']
        depth_ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,
                                    ec=orange if index==args.object else 'white',lw=1.5,ls='-'))
        depth_ax.text(x0,max(y0-6,12),str(index),color=orange if index==args.object else 'white',
                      fontsize=10,fontweight='bold',bbox=dict(facecolor='#142033',alpha=.75,edgecolor='none',pad=1.5))
    depth_ax.set_title('Native depth: map surfaces + detected regions',fontsize=12)
    depth_ax.set_xlim(0,w);depth_ax.set_ylim(h,0)
    depth_ax.set_xlabel('Native depth pixel X');depth_ax.set_ylabel('Native depth pixel Y')

    scene=fig.add_subplot(grid[0,2],projection='3d')
    environment=surface[~target_surface]
    environment=environment[::max(1,len(environment)//11000)]
    scene.scatter(*environment.T,s=1.8,c=blue,alpha=.45,depthshade=False)
    scene.scatter(*surface[target_surface].T,s=10,c=orange,alpha=1.,depthshade=False)
    floor_z=physical['floor_z_m']
    xs,ys=np.meshgrid(np.array([-.05,.9]),np.array([-.65,.65]))
    scene.plot_surface(xs,ys,np.full_like(xs,floor_z),color='#d73755',alpha=.12,shade=False)
    scene.text(.75,.45,floor_z+.015,f'Explicit floor: z = {floor_z:.2f} m',color='#ae2440',fontsize=9)
    geometry=ReviewGeometry(pipeline/'model/robot.yml')
    frames=geometry.transforms(context['q_start_rad'],context['joint_names'])
    chain=np.array([frames[name][:3,3] for name in ['base_link',*[f'link{i}' for i in range(1,7)],'grasp_tcp']])
    scene.plot(*chain.T,color='#43536b',lw=3,marker='o',markersize=3)
    center=surface[target_surface].mean(0)
    scene.text(*(center+[0,0,.06]),f'Object {args.object}\nALSO in obstacle map',color='#b95c00',fontsize=10)
    scene.set(xlim=(-.05,.95),ylim=(-.65,.65),zlim=(-.32,.65),xlabel='Base X [m]',ylabel='Base Y [m]',zlabel='Base Z [m]')
    scene.set_box_aspect((1.,1.3,.97));scene.view_init(elev=25,azim=-60);scene.tick_params(labelsize=7)
    scene.set_title('Actual mapped surfaces + explicit floor',fontsize=12)

    fig.legend(handles=[Line2D([],[],marker='o',color=blue,ls='',label='Mapped obstacle surfaces'),
                        Line2D([],[],marker='o',color=orange,ls='',label=f'Object {args.object} surfaces (also obstacles)'),
                        Line2D([],[],color='#d73755',lw=6,label='Explicit floor obstacle'),
                        Line2D([],[],color='#43536b',lw=3,label='Robot pose (reference)')],
               loc='lower center',bbox_to_anchor=(.5,.08),ncol=4,frameon=False,fontsize=10)
    fig.text(.5,.043,f'Saved run: {run.name} | Logged robot-mask exclusions: {map_info["masked_robot_pixels"]} depth pixels | Surface voxels are shown; the collision query uses their ESDF.',
             ha='center',fontsize=9,color='#536377')
    fig.text(.5,.015,'No Scout/basket CAD obstacles are inserted by pick-rgbd. Unshown areas are not certified free space. Camera and robot were not opened.',
             ha='center',fontsize=9,color='#536377')
    fig.savefig(output/'obstacle-map.png',dpi=150,facecolor=fig.get_facecolor());plt.close(fig)
    summary=dict(source_run=str(run),object_index=args.object,mapped_surface_voxels=len(surface),
                 target_surface_voxels=int(target_surface.sum()),target_mask_removed_from_motion_map=False,
                 masked_robot_pixels_logged=map_info['masked_robot_pixels'],floor_z_m=floor_z,
                 mapped_surface_bounds_base_m=[surface.min(0).tolist(),surface.max(0).tolist()],
                 motion_environment=['observed ESDF including target','explicit physical_floor cuboid'],
                 explicit_scout_or_basket_obstacles=False,
                 closing_check_obstacles='all valid native-depth points outside selected target mask; no robot observation mask',
                 motion_commands_sent=False)
    (output/'obstacle-map.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))
    print(output/'obstacle-map.png')


if __name__=='__main__':
    main()
