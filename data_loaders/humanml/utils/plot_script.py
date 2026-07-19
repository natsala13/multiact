import math
import numpy as np
from torch import Tensor
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, FFMpegFileWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d.axes3d as p3
# import cv2
from textwrap import wrap
from moviepy.editor import VideoClip
from moviepy.video.io.bindings import mplfig_to_npimage

def list_cut_average(ll, intervals):
    if intervals == 1:
        return ll

    bins = math.ceil(len(ll) * 1.0 / intervals)
    ll_new = []
    for i in range(bins):
        l_low = intervals * i
        l_high = l_low + intervals
        l_high = l_high if l_high < len(ll) else len(ll)
        ll_new.append(np.mean(ll[l_low:l_high]))
    return ll_new


def plot_height_graph(sample: Tensor, name: str = 'height'):
    data = sample.detach().cpu().numpy()
    # height = data[0, 3, 0, :]

    [plt.plot(height[3, 0, :]) for height in data]
    # plt.title('Height Graph - remove the token jump from layer i.')
    plt.title('Height Graph')
    plt.xlabel('Frame')
    plt.ylabel('Height')
    plt.ylim(-2, 3)

    plt.savefig(f'debug/signal/final_height.png')
    plt.close()


def plot_3d_motion(save_path, kinematic_tree, joints, title, dataset, figsize=(3, 3), fps=120, radius=3,
                   vis_mode='default', gt_frames=[]):
    matplotlib.use('Agg')

    title = '\n'.join(wrap(title, 20))

    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        # print(title)
        fig.suptitle(title, fontsize=10)
        ax.grid(b=None)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)

    # (seq_len, joints_num, 3)
    data = joints.copy().reshape(len(joints), -1, 3)

    # preparation related to specific datasets
    if dataset == 'kit':
        data *= 0.003  # scale for visualization
    elif dataset == 'humanml':
        data *= 1.3  # scale for visualization
    elif dataset in ['humanact12', 'uestc']:
        data *= -1.5 # reverse axes, scale for visualization

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = fig.add_subplot(111, projection='3d')
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    colors_blue = ["#4D84AA", "#5B9965", "#61CEB9", "#34C1E2", "#80B79A"]  # GT color
    colors_orange = ["#DD5A37", "#D69E00", "#B75A39", "#FF6D00", "#DDB50E"]  # Generation color
    colors = colors_orange
    if vis_mode == 'upper_body':  # lower body taken fixed to input motion
        colors[0] = colors_blue[0]
        colors[1] = colors_blue[1]
    elif vis_mode == 'gt':
        colors = colors_blue
    
    n_frames = data.shape[0]
    #     print(dataset.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]

    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]

    def update(index):
        # sometimes index is equal to n_frames/fps due to floating point issues. in such case, we duplicate the last frame
        index = min(n_frames-1, int(index*fps))
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        plot_xzPlane(MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, MINS[2] - trajec[index, 1],
                     MAXS[2] - trajec[index, 1])

        used_colors = colors_blue if index in gt_frames else colors
        for i, (chain, color) in enumerate(zip(kinematic_tree, used_colors)):
            if i < 5:
                linewidth = 4.0
            else:
                linewidth = 2.0
            ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], linewidth=linewidth,
                      color=color)

        plt.axis('off')
        ax.set_axis_off()
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        # Hide grid lines
        ax.grid(False)

        # Hide axes ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])


        return mplfig_to_npimage(fig)

    ani = VideoClip(update)
    plt.close()

    frame_number = joints.shape[0]
    ani.duration = frame_number / fps
    ani.write_videofile(str(save_path), fps=fps, threads=4, logger=None)
    print(f'Saved video to {save_path}')

    ani.close()


def plot_3d_motion_interaction(save_path, kinematic_tree, mp_joints, title, figsize=(10, 10), fps=120, radius=4):
    matplotlib.use('Agg')

    title_sp = title.split(' ')
    if len(title_sp) > 20:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:20]), ' '.join(title_sp[20:])])
    elif len(title_sp) > 10:
        title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])

    def init():
        ax.set_xlim3d([-radius / 4, radius / 4])
        ax.set_ylim3d([0, radius / 2])
        ax.set_zlim3d([0, radius / 2])
        # print(title)
        fig.suptitle(title, fontsize=20)
        ax.grid(b=False)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)

    #         return ax

    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    ax = fig.add_subplot(111, projection='3d')
    init()

    mp_data = []
    frame_number = min([data.shape[0] for data in mp_joints])
    print(frame_number)

    # colors = ['red', 'blue', 'black', 'red', 'blue',
    #           'darkblue', 'darkblue', 'darkblue', 'darkblue', 'darkblue',
    #           'darkred', 'darkred', 'darkred', 'darkred', 'darkred']
    #
    colors = ['red', 'green', 'black', 'red', 'blue',
              'darkblue', 'darkblue', 'darkblue', 'darkblue', 'darkblue',
              'darkred', 'darkred', 'darkred', 'darkred', 'darkred']

    mp_offset = list(range(-len(mp_joints)//2, len(mp_joints)//2, 1))
    mp_colors = [[colors[i]] * 15 for i in range(len(mp_offset))]

    for i,joints in enumerate(mp_joints):

        # (seq_len, joints_num, 3)
        data = joints.copy().reshape(len(joints), -1, 3)

        MINS = data.min(axis=0).min(axis=0)
        MAXS = data.max(axis=0).max(axis=0)


        #     print(data.shape)

        height_offset = MINS[1]
        data[:, :, 1] -= height_offset
        trajec = data[:, 0, [0, 2]]

        # data[:, :, 0] -= data[0:1, 0:1, 0]
        # data[:, :, 0] += mp_offset[i]
        #
        # data[:, :, 2] -= data[0:1, 0:1, 2]
        mp_data.append({"joints":data,
                        "MINS":MINS,
                        "MAXS":MAXS,
                        "trajec":trajec, })

    def update(index):
        index = min(frame_number-1, int(index*fps))
        
        ax.clear()
        ax.view_init(elev=120, azim=-90)
        ax.dist = 15#7.5
        #         ax =
        plot_xzPlane(-3, 3, 0, -3, 3)
        for pid,data in enumerate(mp_data):
            for i, (chain, color) in enumerate(zip(kinematic_tree, mp_colors[pid])):
                #             print(color)
                if i < 5:
                    linewidth = 2.0
                else:
                    linewidth = 1.0
                ax.plot3D(data["joints"][index, chain, 0], data["joints"][index, chain, 1], data["joints"][index, chain, 2], linewidth=linewidth,
                          color=color)
        #         print(trajec[:index, 0].shape)
        plt.axis('off')
        ax.set_axis_off()
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        # Hide grid lines
        ax.grid(False)

        # Hide axes ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])


        return mplfig_to_npimage(fig)

    # ani = FuncAnimation(fig, update, frames=frame_number, interval=1000 / fps, repeat=False)
    ani = VideoClip(update)

    # writer = FFMpegFileWriter(fps=fps)
    # ani.save(save_path, fps=fps)
    plt.close()
    
    ani.duration = frame_number / fps
    
    ani.write_videofile(save_path, fps=fps, threads=4, logger=None)
    ani.close()  # important


def plot_batch_motions(
    save_path,
    kinematic_tree,
    joints_batch, titles,
    dataset,
    figsize=(10, 5),
    fps=120,
    radius=3,
    vis_mode='default',
    gt_frames=[],
    hide_title=False
):
    """
    Plot multiple motions side by side in subplots.
    
    Args:
        save_path: Path to save the animation
        kinematic_tree: List of joint chains for skeleton
        joints_batch: List of motion data arrays, each of shape (seq_len, joints_num, 3)
        titles: List of titles for each motion
        dataset: Dataset name for scaling
        figsize: Figure size
        fps: Frames per second
        radius: Radius for the 3D plot
        vis_mode: Visualization mode
        gt_frames: List of frames that are ground truth
    """
    matplotlib.use('Agg')
    
    num_motions = len(joints_batch)
    fig = plt.figure(figsize=figsize)
    plt.tight_layout()
    
    # Create subplot axes
    axes = []
    for i in range(num_motions):
        ax = fig.add_subplot(1, num_motions, i+1, projection='3d')
        axes.append(ax)
    
    # Process data for each motion
    processed_data = []
    colors_blue = ["#4D84AA", "#5B9965", "#61CEB9", "#34C1E2", "#80B79A"]  # GT color
    colors_orange = ["#DD5A37", "#D69E00", "#B75A39", "#FF6D00", "#DDB50E"]  # Generation color
    
    for motion_idx, joints in enumerate(joints_batch):
        # (seq_len, joints_num, 3)
        data = joints.copy().reshape(len(joints), -1, 3)
        
        # Apply dataset-specific scaling
        if dataset == 'kit':
            data *= 0.003  # scale for visualization
        elif dataset == 'humanml':
            data *= 1.3  # scale for visualization
        elif dataset in ['humanact12', 'uestc']:
            data *= -1.5 # reverse axes, scale for visualization
            
        MINS = data.min(axis=0).min(axis=0)
        MAXS = data.max(axis=0).max(axis=0)
        
        # Adjust height
        height_offset = MINS[1]
        data[:, :, 1] -= height_offset
        trajec = data[:, 0, [0, 2]]
        
        # Center motion horizontally
        data[..., 0] -= data[:, 0:1, 0]
        data[..., 2] -= data[:, 0:1, 2]
        
        processed_data.append({
            "data": data,
            "MINS": MINS,
            "MAXS": MAXS,
            "trajec": trajec,
            "n_frames": data.shape[0]
        })
    
    # Find minimum number of frames across all motions
    n_frames = min([d["n_frames"] for d in processed_data])
    
    def plot_xzPlane(ax, minx, maxx, miny, minz, maxz):
        # Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        ax.add_collection3d(xz_plane)
    
    def init_axis(ax, motion_idx):
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([-radius / 3., radius * 2 / 3.])
        if motion_idx < len(titles):
            title = '\n'.join(wrap(titles[motion_idx], 20))
            ax.set_title(title, fontsize=10)
        ax.grid(b=None)
    
    # Initialize all axes
    for i, ax in enumerate(axes):
        init_axis(ax, i)
    
    wrap_titles = ['\n'.join(wrap(title, 20)) for title in titles]
    def update(index):
        # Compute the actual frame index
        index = min(n_frames-1, int(index*fps))
        
        for ax_idx, ax in enumerate(axes):
            ax.clear()
            ax.view_init(elev=120, azim=-90)
            ax.dist = 7.5
            
            data_dict = processed_data[ax_idx]
            data = data_dict["data"]
            MINS = data_dict["MINS"]
            MAXS = data_dict["MAXS"]
            trajec = data_dict["trajec"]
            
            plot_xzPlane(ax, MINS[0] - trajec[index, 0], MAXS[0] - trajec[index, 0], 0, 
                         MINS[2] - trajec[index, 1], MAXS[2] - trajec[index, 1])
            
            colors = colors_orange
            if vis_mode == 'upper_body':  # lower body taken fixed to input motion
                colors = colors_orange.copy()
                colors[0] = colors_blue[0]
                colors[1] = colors_blue[1]
            elif vis_mode == 'gt':
                colors = colors_blue
                
            used_colors = colors_blue if index in gt_frames else colors
            
            for i, (chain, color) in enumerate(zip(kinematic_tree, used_colors)):
                if i < 5:
                    linewidth = 4.0
                else:
                    linewidth = 2.0
                ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], 
                          linewidth=linewidth, color=color)
            
            ax.set_axis_off()
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])
            
            # Hide grid lines
            ax.grid(False)
            
            # Hide axes ticks
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            if not hide_title:
                ax.set_title(wrap_titles[ax_idx], fontsize=10)
        
        plt.tight_layout()
        return mplfig_to_npimage(fig)
    
    ani = VideoClip(update)
    plt.close()
    
    ani.duration = n_frames / fps
    ani.write_videofile(str(save_path), fps=fps, threads=4, logger=None)
    print(f'Saved batch motion video to {save_path}')
    
    ani.close()

