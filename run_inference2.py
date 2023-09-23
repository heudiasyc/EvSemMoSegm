# For EVIMO2, evaluation
import torch

#from scipy.misc import imread, imsave, imresize
from scipy.ndimage import median_filter
from imageio.v2 import imread, imsave
import cv2
import numpy as np
from path import Path
import argparse

import models
from utils import tensor2array

from inverse_warp import *
from flowlib import *

from timeit import default_timer as timer
from Kmeans import seg_kmeans
from semantic_iou import *
from get_Bbox import *
from metrics import *

parser = argparse.ArgumentParser(description='Inference script for DispNet learned with \
                                 Structure from Motion Learner inference on KITTI and CityScapes Dataset',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)

#parser.add_argument("--pretrained", required=True, type=str, help="pretrained DispNet path")
parser.add_argument("--pretrained-dispnet", required=True, type=str, help="pretrained DispNet path")
parser.add_argument("--pretrained-posenet", default=None, type=str, help="pretrained PoseNet path")
parser.add_argument("--img-height", default=480, type=int, help="Image height")  #260 480
parser.add_argument("--img-width", default=640, type=int, help="Image width")  #346 640
parser.add_argument("--no-resize", action='store_true', help="no resizing is done")
parser.add_argument('--sequence-length', type=int, metavar='N', help='sequence length for training', default=3)

parser.add_argument("--dataset-list", default=None, type=str, help="Dataset list file")
parser.add_argument("--dataset-dir", default='.', type=str, help="Dataset directory")
parser.add_argument("--output-dir", default='output', type=str, help="Output directory")

parser.add_argument("--img-exts", default=['png', 'jpg', 'bmp'], nargs='*', type=str, help="images extensions to glob")


parser.add_argument('--arch', default='ecn', help='architecture')
parser.add_argument('--norm-type', default='fd', help='normalization type')

parser.add_argument('--n-channel', '--init-channel', default=32, type=int,
                    help='initial feature channels(32|64|128).')
parser.add_argument('--growth-rate', default=32, type=int, help='feature channel growth rate.')
parser.add_argument('--scale-factor', default=1. / 2.,
                    type=float, help='scaling factor of each layer(0.5|0.75|0.875)')
parser.add_argument('--final-map-size', default=8, type=int, help='final map size')

parser.add_argument("--pixelpose", action='store_true', help="use binary mask and pixel wise pose")
parser.add_argument('-c','--n-motions', default=4, type=int, metavar='N',
                    help='number of independent motions')


def main():
    args = parser.parse_args()

    if args.arch=='ecn':

        disp_net = models.ECN_Disp(input_size=args.img_height,init_planes=args.n_channel,scale_factor=args.scale_factor,growth_rate=args.growth_rate,final_map_size=args.final_map_size,norm_type=args.norm_type).cuda()
    else:
        disp_net = models.DispNetS().cuda()

    weights = torch.load(args.pretrained_dispnet)
    disp_net.load_state_dict(weights['state_dict'],strict=False)
    disp_net.eval()

    if args.pretrained_posenet:
        if args.arch=='ecn':
            if args.pixelpose:
                
                pose_net = models.ECN_PixelPose(input_size=args.img_height, nb_ref_imgs=args.sequence_length - 1,
                                           init_planes=args.n_channel // 2, scale_factor=args.scale_factor,
                                           growth_rate=args.growth_rate // 2, final_map_size=args.final_map_size,
                                           norm_type=args.norm_type).cuda()

            else:
                pose_net = models.ECN_Pose(input_size=args.img_height, nb_ref_imgs=args.sequence_length - 1,
                                               init_planes=args.n_channel // 2, scale_factor=args.scale_factor,
                                               growth_rate=args.growth_rate // 2, final_map_size=args.final_map_size,
                                               norm_type=args.norm_type,n_motions=args.n_motions).cuda()
        else:
            pose_net = models.PoseExpNet(nb_ref_imgs=args.sequence_length - 1).cuda()

        weights = torch.load(args.pretrained_posenet)
        pose_net.load_state_dict(weights['state_dict'],strict=False)
        pose_net.eval()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.makedirs_p()

    import os
    import glob
    import time

    scene=os.path.join(args.dataset_dir)

    f = open(os.path.join(dataset_dir, 'calib.txt'), 'r')
    line = f.readline()
    l = [float(num) for num in line.split()]
    intrinsics = np.asarray([[l[1], 0, l[3]], [0, l[0], l[2]], [0, 0, 1]]).astype(np.float32)
    distortion = np.asarray(l[4:]).astype(np.float32)
    intrinsics_inv = np.linalg.inv(intrinsics)

    intrinsics = torch.from_numpy(intrinsics).unsqueeze(0).cuda()
    intrinsics_inv = torch.from_numpy(intrinsics_inv).unsqueeze(0).cuda()
    imgs = sorted(glob.glob(os.path.join(scene ,'slices' ,'frame*.png')))
    masks = sorted(glob.glob(os.path.join(scene, 'slices', 'mask*.png')))
    masks_all = sorted(glob.glob(os.path.join(scene, 'slices_o', 'mask*.png')))  # for EVIMO2, ground truth semantic labels
    vis = sorted(glob.glob(os.path.join(scene, 'vis' , 'frame*.png')))
    print('{} files to test'.format(len(imgs)))

    class File:
        basename=None
        ext=None

    demi_length = (args.sequence_length - 1) // 2
    shifts = list(range(-demi_length, demi_length + 1))
    shifts.pop(demi_length)

    counter=0
    depth_time = 0.
    pose_time = 0.
    warp_time = 0.

    import warnings
    warnings.filterwarnings("ignore")

    somme = 0
    iou = 0
    iou_bg = 0
    somme_bg = 0
    mIoU = []

    dr = 0
    s_dr = 0

    TP, FN, FP = 0,0,0
    TF_FN_FP_class = np.zeros((args.n_motions-1,3))

    for i in range(demi_length, len(imgs)-demi_length):

        file =File()
        file.namebase=os.path.basename(imgs[i]).replace('.png','')
        file.ext='.png'

        img = imread(imgs[i]).astype(np.float32)
        vi = imread(vis[i]).astype(np.float32)

        gt_mask = imread(masks[i])
        gt_mask.astype(np.float32)/1000*255
        gt_mask = gt_mask/1000
        gt_mask = gt_mask.astype(np.int64)
        #print(np.unique(gt_mask, return_counts=True))

        gt_mask_all = imread(masks_all[i])
        gt_mask_all.astype(np.float32)/1000*255
        gt_mask_all = gt_mask_all/1000
        gt_mask_all = gt_mask_all.astype(np.int64)
        gt_mask_all = label_7(gt_mask_all)
        one_hot_gt_all = np.eye(args.n_motions)[gt_mask_all]
        colormap, classes = colormap_vor()
        label_gt_all = onehot_to_label(one_hot_gt_all,colormap) 

        gt_mask = label_7(gt_mask)   # reorganization of the labels of EVIMO2
        one_hot_gt = np.eye(args.n_motions)[gt_mask]
        colormap, classes = colormap_vor()
        label_gt = onehot_to_label(one_hot_gt,colormap)   # 460 640 3

        ref_imgs=[]
        for j in shifts:
            ref_imgs.append(imread(imgs[i + j]).astype(np.float32))

        h, w, _ = img.shape
        img0=img


        
        with torch.no_grad():

            img = np.transpose(img, (2, 0, 1))
            ref_imgs = [np.transpose(im, (2, 0, 1)) for im in ref_imgs]
            img = torch.from_numpy(img).unsqueeze(0)
            ref_imgs = [torch.from_numpy(im).unsqueeze(0) for im in ref_imgs]
            img = (img / 255 ).cuda()
            ref_imgs = [(im / 255 ).cuda() for im in ref_imgs]



            counter+=1
            start = timer()

            output= disp_net(img)#,raw_disp

            end = timer()
            depth_time+=end-start

            output_depth = 1 / output

            if args.pretrained_posenet is not None:

                start = timer()
                explainability_mask, pose, final_pose, bg_mask = pose_net(img, ref_imgs)
            
                w,h = explainability_mask[0].shape[1], explainability_mask[0].shape[2]   
                mask = 255*explainability_mask.view(-1,w,h).permute(1,2,0) 
                maskn = mask.cpu().data.numpy().astype(np.uint8)
                mask_id = np.argmax(maskn,axis=2)  # 480,640
                mask_id = median_filter(mask_id, size=(15,15))
                one_hot_labels = np.eye(args.n_motions)[mask_id]
                colormap, classes = colormap_vor()
                label = onehot_to_label(one_hot_labels,colormap)
                #print(np.unique(mask_id,return_counts=True))



                mask_bg = (255*bg_mask.view(-1,w,h).permute(1,2,0)).cpu().data.numpy().astype(np.uint8)
              

                exp_all = (255*tensor2array(explainability_mask[0,0:3].data.cpu(), max_value=None, colormap='bone')).astype(np.uint8).transpose(1,2,0)
                exp = (255*tensor2array(explainability_mask[0,0:3].data.cpu(), max_value=None, colormap='bone')).astype(np.uint8).transpose(1,2,0)

                end = timer()
                pose_time += end - start


                

                start = timer()
                _, ego_flow = get_new_grid(output_depth[0], pose[:1,:], intrinsics, intrinsics_inv)
                _, final_flow = get_new_grid(output_depth[0], final_pose[:1, :], intrinsics, intrinsics_inv)
                
                #_, ego_flow = inverse_warp(img, output_depth[:, 0], pose[:,0], intrinsics,intrinsics_inv, 'euler', 'border')  

                #print(projected_img.shape)
                residual_pose=(final_pose[0].permute(1,2,0)-pose)
                #print(residual_pose[120,-1])
                assert residual_pose[:,:,3:].abs().max().item()<1e-4
                residual_pose=residual_pose[:,:,:3].cpu().data.numpy()
                f_pose = final_pose[0].permute(1,2,0)
                f_pose = f_pose[:,:,:3].cpu().data.numpy()
                # print(np.shape(residual_pose))
                # pose_test = final_pose[0].permute(1,2,0)
                # pose_test = pose_test[:,:,:3].cpu().data.numpy()
                # print(np.shape(pose_test))

                end = timer()
                warp_time += end - start

                final_flow=final_flow[0].data.cpu().numpy()
                ego_flow=ego_flow[0].data.cpu().numpy()

                #write_flow(final_flow, output_dir / 'final_flow_{}{}'.format(file.namebase, '.flo'))
                final_flow = flow_to_image(final_flow)
                #imsave(output_dir / 'final_flow_{}{}'.format(file.namebase, file.ext), final_flow)

                #write_flow(ego_flow,output_dir / 'ego_flow_{}{}'.format(file.namebase, '.flo'))
                ego_flow = flow_to_image(ego_flow)
                #imsave(output_dir / 'ego_flow_{}{}'.format(file.namebase, file.ext), ego_flow)
               
            output=output[0].cpu()
            output_depth=output_depth[0,0].cpu()

            disp = (255*tensor2array(output, max_value=None, colormap='bone')).astype(np.uint8).transpose(1,2,0)
            #print('disp shape ',disp[0,0])
            # imsave(output_dir/'disp_{}{}'.format(file.namebase,file.ext), disp)
            # np.save(output_dir/'depth_{}{}'.format(file.namebase,'.npy'),output_depth.data.numpy())
            # np.save(output_dir/'ego_pose_{}{}'.format(file.namebase,'.npy'),pose[0,0].cpu().data.numpy())
            # np.save(output_dir/'residual_3d_pose_{}{}'.format(file.namebase,'.npy'),residual_pose)

            if args.pretrained_posenet is not None:
                residual_pose=(residual_pose-residual_pose.min()) / (residual_pose.max()-residual_pose.min() + 1e-6)*255
                f_pose=(f_pose-f_pose.min())/(f_pose.max()-f_pose.min()+1e-6)*255
                #print(np.shape(residual_pose))
                #print(residual_pose[120,620])


            else:
                cat_im=np.concatenate((img0,disp),axis=1)


            seuil = (np.max(mask_bg)+np.min(mask_bg))*0.8
            
            mask_bg = mask_bg[:,:,0:1]   # mask_bg 4 channels, only use first channal
            mask_bg0 = np.repeat(mask_bg, 3 , axis=2)
            mask_bg = np.where(mask_bg> seuil, 0, 1)
            mask_bg1 = np.repeat(mask_bg, 3 , axis=2)


            m_label = label * mask_bg1
            m_id = mask_id * mask_bg1[:,:,0]

# ------------------ imgs ----------------
            # gt_mask : gt semantic, only have labels 0 1 2 3, shape w h 3
            # lable_gt: gt semantic, translate one hot to label, 0: 0,0,0; 1: 128,0,0; 2: 0,128,0; 3: 0,0,128, shape w h 3
            # mask_bg : pred motion, only 0 1,(with seuil) shape w h 1
            # mask_bg0: pred motion, orginal motion mask(not seuil), shape w h 3
            # mask_bg1: pred motion, only 0 1,(with seuil) shape w h 3
            # mask_id: pred semantic, only 0 1 2 3, shape w h 
            # label: pred semantic, shape w h 3 
            # m_label: pred motion+semantic, shape w h 3
            

            border_color = (255,0,0)
            vi_b = cv2.copyMakeBorder(vi[:,641:,:],4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            img_b = cv2.copyMakeBorder(img0,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            gt_mask_b = cv2.copyMakeBorder(gt_mask,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            disp_b = cv2.copyMakeBorder(disp,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            mask_bg_b = cv2.copyMakeBorder(mask_bg0,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            mask_bg1_b = cv2.copyMakeBorder(mask_bg1,4,4,2,2,cv2.BORDER_CONSTANT,value = (1,1,1))
            label_b = cv2.copyMakeBorder(label,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            m_label_b = cv2.copyMakeBorder(m_label,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            label_gt_b = cv2.copyMakeBorder(label_gt,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))
            label_gt_all_b = cv2.copyMakeBorder(label_gt_all,4,4,2,2,cv2.BORDER_CONSTANT,value = (255,255,255))

            bboxes_gt, bboxes_pred, Detected = detection_rate(gt_mask,m_id,args.n_motions-1)
            print('detection rate = ',Detected)
            if Detected>=0:
                dr+=Detected
                s_dr+=1
                
            tf_class = TF_class(gt_mask,m_id,args.n_motions-1)
            
            TF_FN_FP_class += np.array(tf_class)
            
            for bbox in bboxes_pred:
                x, y, w, h = bbox
                cv2.rectangle(m_label_b, (x+2, y+4), (x + w+2, y + h+4), (255, 0, 0), 2)

            for bbox in bboxes_gt:
                x,y,w,h = bbox
                cv2.rectangle(label_gt_b, (x+2, y+4), (x + w+2, y + h+4), (255, 0, 0), 2)

            # #cat_im=np.concatenate((vi,mask_bg, mask_bg1*255,label,m_label,label, label_gt),axis=1)
            # cat_im=np.concatenate((img_b, vi_b, mask_bg_b, mask_bg1_b*255,m_label_b, label_b,label_gt_b),axis=1)
            cat_im=np.concatenate((img_b, vi_b, mask_bg1_b*255, label_gt_all_b,label_b,label_gt_b, m_label_b),axis=1)
            imsave(output_dir / 'cat_{}{}'.format(file.namebase, file.ext), cat_im)
     
            # imsave(output_dir / 'apred_mask_id_{}{}'.format(file.namebase, file.ext), m_id)
            # imsave(output_dir / 'lable_{}{}'.format(file.namebase, file.ext), label)
            # imsave(output_dir / 'bg+lable_{}{}'.format(file.namebase, file.ext), m_label)
            # imsave(output_dir / 'mask_id_{}{}'.format(file.namebase, file.ext), mask_id)
            # imsave(output_dir / 'bg+mask_id{}{}'.format(file.namebase, file.ext), m_id)

            gt_bg = np.where(gt_mask>0, 1,0)
            mask_bg_label = m_label[:,:,0]+m_label[:,:,1]+m_label[:,:,2]
            mask_bg_label = np.where(mask_bg_label>0,1,0)
        
            if np.all(mask_bg_label==0) and np.all(gt_bg==0)==False: 
                iou1, iou2 = -1, -1
            else:
                iou1 = measure_pa_miou(args.n_motions, gt_mask, m_id)
                iou2 = measure_pa_miou(2,gt_bg,mask_bg_label)
            mIoU.append([i, iou1, iou2])
            if iou1 > 0:
                iou += iou1
                somme += 1 
            print('miou_semantic = ', iou1)
            if iou2 > 0:
                iou_bg += iou2
                somme_bg += 1
            print('miou_motion = ',iou2)

            print('-----{}/{}-----'.format(i,len(imgs)-demi_length))
    print('moy_mIoU_semantic = ', iou/somme)
    print('moy_mIoU_motion = ', iou_bg/somme_bg)
    if s_dr>0:
        print('dr = ', dr/s_dr)
   
    print('------------with class ----------')
    count = 0
    p,r = 0,0
    for i in range(len(TF_FN_FP_class)):
        [tp,fn,fp] = TF_FN_FP_class[i]
        if (tp+fn)>0 and (tp+fp)>0:
            count += 1
            p += tp/(tp+fp)
            r += tp/(tp+fn)
    if count>0:
        print('precision and recall =', p/count, r/count)

    print('dataset:',dataset_dir)
    print('output:',output_dir)
    print('inputs: ', counter,', network time: ', depth_time+pose_time, ', depth net time: ',depth_time,' pose net time: ',pose_time,', warping time: ', warp_time)

if __name__ == '__main__':
    main()
