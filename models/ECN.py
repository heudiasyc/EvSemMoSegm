import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .normalization import *

import matplotlib.pyplot as plt
from matplotlib import gridspec
import math

from matplotlib.colors import LogNorm


def visualize_all_maps(out,msg):
    im_idx=0
    channels=[out[i].shape[1] for i in range(len(out))]

    growth_rate=out[-1].shape[1]-out[-2].shape[1]

    max_c=min(8,growth_rate)
    n_layers=len(out)

    for layer in range(0,n_layers):
        cols=channels[layer]
        cnt=0
        for level in range(0,cols,growth_rate):
            for c in range(max_c):
                if level+c<cols:
                    cnt+=1

        fig = plt.figure(figsize=(min(cnt,max_c) * 5, math.ceil(cnt/max_c) *3))

        gs = gridspec.GridSpec(math.ceil(cnt/max_c), min(cnt,max_c), wspace=0.05, hspace=0.05)

        ims=out[layer]
        cnt = 0
        r=0
        for level in range(0, cols, growth_rate):

            for c in range(max_c):
                if level + c < cols:
                    #ax = plt.subplot(gs[0, cnt])
                    #print(r,c)
                    ax = plt.subplot(gs[r, c])
                    img=ims[im_idx, cnt].cpu().data.numpy()
                    img = (img - img.mean()) / (img.std()+1e-6)
                    img[img<-3]=-3
                    img[img > 3]=3

                    ax.imshow(img, cmap='gray')
                    ax.set_axis_off()
                    cnt = cnt + 1

            else:
                None#ax.set_visible(False)

            r+=1
            ax.set_xticklabels([])
            ax.set_yticklabels([])

        plt.savefig(msg + '_maps_layer%d'%(layer), bbox_inches='tight', pad_inches=0)
        plt.clf()
        plt.close('all')







class SingleConvBlock(nn.Module):
    # basic convolution block v1
    def __init__(self, in_planes, out_planes, kernel_size, padding, norm_type='gn', norm_group=16):
        super(SingleConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1s = None
        if norm_type == 'bn':
            self.bn1s = nn.BatchNorm2d(in_planes,momentum=0.1)
        if norm_type == 'in':
            self.bn1s = nn.InstanceNorm2d(in_planes, affine=True)
        if norm_type == 'gn':
            self.bn1s = GroupNorm(in_planes, num_groups=norm_group)
        if norm_type == 'fd':
            self.bn1s = FeatureDecorr(in_planes, num_groups=norm_group)

    def forward(self, x):
        if self.bn1s is not None:
            x = self.bn1s(x)
        out = self.conv1(F.relu(x))
        return out



class DoubleConvBlock(nn.Module):
    # basic convolution block v2
    def __init__(self, in_planes, out_planes, kernel_size, padding, norm_type='gn', norm_group=16):
        super(DoubleConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, padding=padding, bias=False)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=kernel_size, padding=padding, bias=False)

        self.bn1s = None
        self.bn2s = None
        if norm_type == 'bn':
            self.bn1s = nn.BatchNorm2d(in_planes,momentum=0.1)
            self.bn2s = nn.BatchNorm2d(out_planes, momentum=0.1)
        if norm_type == 'in':
            self.bn1s = nn.InstanceNorm2d(in_planes, affine=True)
            self.bn2s = nn.InstanceNorm2d(out_planes, affine=True)
        if norm_type == 'gn':
            self.bn1s = GroupNorm(in_planes, num_groups=norm_group)
            self.bn2s = GroupNorm(out_planes, num_groups=norm_group)
        if norm_type == 'fd':
            self.bn1s = FeatureDecorr(in_planes, num_groups=norm_group)
            self.bn2s = FeatureDecorr(out_planes, num_groups=norm_group)

    def forward(self, x):
        if self.bn1s is not None:
            x = self.bn1s(x)
        out = self.conv1(F.relu(x))
        
        if self.bn2s is not None:
            out = self.bn2s(out)
        out = self.conv2(F.relu(out))
        #print('out doubleconv',np.shape(out))
        return out






def scaling(maps, scaling_factor=None, output_size=None):
    N, C, H, W = maps.shape

    if scaling_factor is not None:
        # target map size
        H_t = math.floor(H * scaling_factor)
        W_t = math.floor(W * scaling_factor)
        pool_size = int(math.floor(1. / scaling_factor))
        min_pool_size = pool_size

    if output_size is not None:
        _, _, H_t, W_t = output_size
        scaling_factor = [H_t / H, W_t / W]
        pool_size = [int(math.floor(1. / scaling_factor[0])), int(math.floor(1. / scaling_factor[1]))]
        min_pool_size = min(pool_size)

    if min_pool_size >= 2:
        maps = F.avg_pool2d(maps, pool_size, ceil_mode=True)
        N, C, H, W = maps.shape

    if H != H_t or W != W_t:
        maps = F.adaptive_avg_pool2d(maps,(H_t,W_t))
    return maps


def cascade(out, x):  
    if out.shape[1] > x.shape[1]:
        channels_in = x.shape[1]
        out = torch.cat([out[:, :channels_in] + x, out[:, channels_in:]], dim=1)
    elif out.shape[1] == x.shape[1]:
        out = out + x
    elif out.shape[1] < x.shape[1]:
        channels_out = out.shape[1]
        out = x[:, :channels_out] + out

    return out


class CascadeLayer(nn.Module):
    """
    This function continuously samples the feature maps
    """

    def __init__(self, in_planes, out_planes, kernel_size=3, scale_factor=None, dropout_rate=0. ,norm_type='gn', norm_group=16,n_iter=2):
        super(CascadeLayer, self).__init__()
        self.scale_factor = scale_factor
        self.ConvBlock = DoubleConvBlock(in_planes, out_planes, kernel_size, int((kernel_size - 1) / 2),
                                         norm_type=norm_type)
       
    def forward(self, x, output_size=None):

        out = self.ConvBlock(x)
        out = cascade(out, x)
        if self.scale_factor is not None:  # 0.5
            out = scaling(out, self.scale_factor)
        if output_size is not None:
            out = scaling(out, output_size)

        return out


class InvertedCascadeLayer(nn.Module):
    def __init__(self, in_planes, in_planes2, out_planes, kernel_size=3, padding=1, dropout_rate=0.,norm_type='gn', norm_group=16,n_iter=1):
        super(InvertedCascadeLayer, self).__init__()

        self.ConvBlock1 = SingleConvBlock(in_planes, out_planes, kernel_size, padding, norm_type=norm_type)
        self.ConvBlock2 = SingleConvBlock(in_planes2 + out_planes, out_planes, kernel_size, padding,
                                          norm_type=norm_type)
       
    def forward(self, x, x2): 
        x = scaling(x, output_size=x2.shape)
        out = self.ConvBlock1(x)
        out = cascade(out, x)
        out = self.ConvBlock2(torch.cat([out, x2], dim=1))
        maps = cascade(out, x)
        return maps


class ECN_Disp(nn.Module):
    def __init__(self, input_size, in_planes=3, init_planes=32, scale_factor=0.5, growth_rate=32, final_map_size=1,
                 alpha=10, beta=0.01, norm_type='gn'):  # init planes = n_channel
        super(ECN_Disp, self).__init__()
        self.scale_factor = scale_factor
        self.final_map_size = final_map_size
        self.encoding_layers = nn.ModuleList() 
        self.decoding_layers = nn.ModuleList()
        self.pred_planes = 1   
        self.alpha = alpha
        self.beta = beta

        out_planes = init_planes  # 32
        output_size = input_size  # 260
        self.conv1 = nn.Conv2d(in_planes, init_planes, kernel_size=3, padding=1, stride=2, bias=False)  
        output_size = math.floor(output_size / 2)  # 130
        while math.floor(output_size * scale_factor) >= final_map_size:  # 1. 130*0.5=65 ; final=8
            
            new_out_planes = out_planes + growth_rate    # 1. 32+32=64 
            if len(self.encoding_layers) == 0:
                kernel_size = 3
            else:
                kernel_size = 3
            self.encoding_layers.append(   
                CascadeLayer(in_planes=out_planes, out_planes=new_out_planes, kernel_size=kernel_size,
                             scale_factor=scale_factor, norm_type=norm_type))
            output_size = math.floor(output_size * scale_factor)
            out_planes = out_planes + growth_rate
            print('encode layer: ', out_planes)

        print(len(self.encoding_layers), ' encoding layers.') 
        print(out_planes, ' encoded feature maps.')  

        self.predict_maps = nn.ModuleList()

        in_planes2 = out_planes  

        planes = []
        for i in range(len(self.encoding_layers)+1): 
        #for i in range(len(self.encoding_layers)):
            if i == len(self.encoding_layers):
                in_planes2 = in_planes  # 3,  last layer
                new_out_planes = max(in_planes, self.pred_planes)    
            else:
                in_planes2 = in_planes2 - growth_rate  # -32
                new_out_planes = max(out_planes - growth_rate, self.pred_planes)
            self.decoding_layers.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            out_planes = new_out_planes
            planes.append(out_planes)

        print(len(self.decoding_layers), ' decoding layers.')
        print(planes, ' decoded feature maps.')  #[128,96,64,32,3]
   
        planes.reverse()  # [3,32,64,96,128]

        self.predicts=len(planes)#4
        self.predict_maps = nn.ModuleList()  
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.predict_maps.append(
                nn.Sequential(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(1,affine=True,momentum=0.1))    
            )
    def init_weights(self):    

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)  # 使用 Xavier 均匀分布初始化该卷积层的权重。Xavier 均匀分布是一种常用的权重初始化方法，用于在较好地保持信息流动的同时避免梯度消失或梯度爆炸。
                
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1) 
                nn.init.constant_(m.bias, 0)   
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):  
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, input, msg=1):

        b, _, h, w = input.shape  
        encode = [input]
        encode.append(self.conv1(encode[-1]))   

        for i, layer in enumerate(self.encoding_layers): 
            encode.append(layer(encode[-1]))
        decode = [encode[-1]]   # b,160,15,20
        predicts = []

        for i, layer in enumerate(self.decoding_layers): # 5
            out = layer(decode[-1], encode[-2 - i]) 
            
            decode.append(out)

            j = len(self.decoding_layers) - i   # 5-i
            if j <= self.predicts:  # j<= 5
                pred = self.predict_maps[j - 1](decode[-1])  
              
                predicts.append(pred)

                if len(predicts) > 1:
                    predicts[-1] = predicts[-1] + scaling(predicts[-2],output_size=predicts[-1].shape)  # residual learning
          
                decode[-1] = torch.cat([decode[-1][:, :self.pred_planes] + predicts[-1], decode[-1][:, self.pred_planes:]],dim=1)  # residual learning

        predicts.reverse()
       
        disp_predicts = [self.alpha * torch.sigmoid(predicts[i]) + self.beta for i in range(self.predicts)]

        if self.training:
            return disp_predicts
        else:
            return disp_predicts[0]






class ECN_Pose1(nn.Module):  # share encode and decode; 2 predict
    def __init__(self, input_size, nb_ref_imgs=2, in_planes=3,init_planes=16, scale_factor=0.5, growth_rate=16,
                 final_map_size=1, n_motions=5,
                 norm_type='gn'):
        super(ECN_Pose, self).__init__()
        self.scale_factor = scale_factor
        self.final_map_size = final_map_size
        self.encoding_layers = nn.ModuleList()
        self.decoding_layers = nn.ModuleList()

        self.nb_ref_imgs = nb_ref_imgs
        self.pred_planes = n_motions   # 4
        self.n_motions = n_motions

        in_planes = (1 + nb_ref_imgs) *in_planes

        out_planes = init_planes
        output_size = input_size
        self.conv1 = nn.Conv2d(in_planes, init_planes, kernel_size=3, padding=1, stride=2, bias=False)
        output_size = math.floor(output_size / 2)
        while math.floor(output_size * scale_factor) >= final_map_size:
            new_out_planes = out_planes + growth_rate
            if len(self.encoding_layers) == 0:
                kernel_size = 3
            else:
                kernel_size = 3
            self.encoding_layers.append(
                CascadeLayer(in_planes=out_planes, out_planes=new_out_planes, kernel_size=kernel_size,
                             scale_factor=scale_factor,norm_type=norm_type))
            output_size = math.floor(output_size * scale_factor)
            out_planes = out_planes + growth_rate

        print(len(self.encoding_layers), ' encoding layers.')
        print(out_planes, ' encoded feature maps.')

        self.pose_pred = SingleConvBlock(out_planes, 6*n_motions, kernel_size=1, padding=0,
                                         norm_type=norm_type)

        in_planes2 = out_planes  # encoder planes
        self.predicts = 50
        planes = []
        for i in range(len(self.encoding_layers) + 1):
        #for i in range(len(self.encoding_layers)):
            if i == len(self.encoding_layers):
                in_planes2 = in_planes  # encoder planes
                new_out_planes = max(in_planes, self.pred_planes)
            else:
                in_planes2 = in_planes2 - growth_rate  # encoder planes
                new_out_planes = max(out_planes - growth_rate, self.pred_planes)
            self.decoding_layers.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            out_planes = new_out_planes
            planes.append(out_planes)

        print(len(self.decoding_layers), ' decoding layers.')
        print(out_planes, ' decoded feature maps.')
        planes.reverse()

        self.predicts=len(planes)
        self.predict_maps = nn.ModuleList()
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.predict_maps.append(
                nn.Sequential(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(self.pred_planes,affine=True,momentum=0.1))
            )
                
        self.pred_bg_map = nn.ModuleList()  # 创建一个空的nn.ModuleList()对象，用于存储预测图层的模块。
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.pred_bg_map.append(
                nn.Sequential(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(1,affine=True,momentum=0.1)) )
                
                
    def init_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                # nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, target_image, ref_imgs):
        assert (len(ref_imgs) == self.nb_ref_imgs)
        input = [target_image]
        input.extend(ref_imgs)
        input = torch.cat(input, 1)

        b, _, h, w = input.shape
        encode = [input]
        encode.append(self.conv1(encode[-1]))

        for i, layer in enumerate(self.encoding_layers):
            encode.append(layer(encode[-1]))

        out = encode[-1]

        pose = self.pose_pred(out)   # b, 6*n_motions, 15, 20
        pose = pose.mean(3).mean(2)  # b, 6*4
        
        pose = 0.01 * pose.view(pose.size(0), self.n_motions,1,1,6)  # b,4,1,1,6

        if self.n_motions>1:
            pose[:, 1:,:,:,3:]=0.
            pose=torch.cat((pose[:,:1],pose[:,:1]+pose[:,1:]),dim=1)
           
            

        decode = [out]
        predicts = []
        predicts_bg = []
        for i, layer in enumerate(self.decoding_layers):
            out = layer(decode[-1], encode[-2 - i])
            decode.append(out)

            j = len(self.decoding_layers) - i
            if j <= self.predicts:
                pred = self.predict_maps[j - 1](decode[-1])
                pred_bg = self.pred_bg_map[j - 1](decode[-1])
                predicts.append(pred)
                predicts_bg.append(pred_bg)
                if len(predicts) > 1:
                    predicts[-1] = predicts[-1] + scaling(predicts[-2],output_size=predicts[-1].shape)  # residual learning
                    predicts_bg[-1] = predicts_bg[-1]+ scaling(predicts_bg[-2],output_size=predicts_bg[-1].shape)
                #decode[-1] = torch.cat([decode[-1][:, :self.pred_planes], decode[-1][:, self.pred_planes:]],dim=1)  # residual learning
                     #print(np.shape(decode[-1]),np.shape(predicts[-1]), np.shape(predicts_bg[-1]))
                decode[-1] = torch.cat([decode[-1][:,:1]+predicts_bg[-1]+predicts[-1][:,:1]  ,decode[-1][:, 1:self.pred_planes] + predicts[-1][:,1:], decode[-1][:, self.pred_planes:]],dim=1)  # residual learning

        predicts.reverse()
        predicts_bg.reverse()
        
        mask = predicts_bg
        mask = [torch.sigmoid(predicts_bg[i]) for i in range(self.predicts)]
        exps = predicts
        #print(exps[0].cpu().data.numpy()[0,:,10,100])
        exps = [F.softmax(predicts[i],dim=1) for i in range(self.predicts)]   # b,4,480,640
        #print('exp = ',np.shape(exps[0]))   # 5* (b,4,480,640)
        #print(exps[0].cpu().data.numpy()[0,:,10,100])  # The mixture weights sum to 1 for each pixel
        
       
        # unsqueeze(4) 会将指定维度dim=4的大小增加为1，从而扩展张量的维度 
        final_pose=[torch.sum(pose*exps[i].unsqueeze(4),dim=1).permute(0,3,1,2) for i in range(self.predicts)]  # b,6,480,640
        test = [final_pose[i] - pose[:,0].view(-1,6,1,1) for i in range(self.predicts)]
        ego_pose=pose[:,0].view(-1,1,6)   # b,1,6, first pose
        if self.training:
            return exps, ego_pose,final_pose, mask
        else:
            return exps[0],ego_pose,final_pose[0], mask[0]#, test[0]

class ECN_Pose1(nn.Module):    # share encode, 2 decodeur 2 predict
    def __init__(self, input_size, nb_ref_imgs=2, in_planes=3,init_planes=16, scale_factor=0.5, growth_rate=16,
                 final_map_size=1, n_motions=5,
                 norm_type='gn'):
        super(ECN_Pose, self).__init__()
        self.scale_factor = scale_factor
        self.final_map_size = final_map_size
        self.encoding_layers = nn.ModuleList()
        self.decoding_layers1 = nn.ModuleList()
        self.decoding_layers2 = nn.ModuleList()

        self.nb_ref_imgs = nb_ref_imgs
        self.pred_planes = n_motions   # 4
        self.n_motions = n_motions

        in_planes = (1 + nb_ref_imgs) *in_planes

        out_planes = init_planes
        output_size = input_size
        self.conv1 = nn.Conv2d(in_planes, init_planes, kernel_size=3, padding=1, stride=2, bias=False)
        output_size = math.floor(output_size / 2)
        while math.floor(output_size * scale_factor) >= final_map_size:
            new_out_planes = out_planes + growth_rate
            if len(self.encoding_layers) == 0:
                kernel_size = 3
            else:
                kernel_size = 3
            self.encoding_layers.append(
                CascadeLayer(in_planes=out_planes, out_planes=new_out_planes, kernel_size=kernel_size,
                             scale_factor=scale_factor,norm_type=norm_type))
            output_size = math.floor(output_size * scale_factor)
            out_planes = out_planes + growth_rate

        print(len(self.encoding_layers), ' encoding layers.')
        print(out_planes, ' encoded feature maps.')

        self.pose_pred = SingleConvBlock(out_planes, 6*n_motions, kernel_size=1, padding=0,
                                         norm_type=norm_type)

        in_planes2 = out_planes  # encoder planes
        self.predicts = 50
        planes = []
        for i in range(len(self.encoding_layers) + 1):
        #for i in range(len(self.encoding_layers)):
            if i == len(self.encoding_layers):
                in_planes2 = in_planes  # encoder planes
                new_out_planes = max(in_planes, self.pred_planes)
            else:
                in_planes2 = in_planes2 - growth_rate  # encoder planes
                new_out_planes = max(out_planes - growth_rate, self.pred_planes)
            self.decoding_layers1.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            self.decoding_layers2.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            out_planes = new_out_planes
            planes.append(out_planes)

        print(len(self.decoding_layers1), ' decoding layers for task1.')
        print(len(self.decoding_layers2), ' decoding layers for task2')
        print(out_planes, ' decoded feature maps.')
        planes.reverse()

        self.predicts=len(planes)
        self.predict_maps = nn.ModuleList()
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.predict_maps.append(
                nn.Sequential(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(self.pred_planes,affine=True,momentum=0.1))
            )
                
        self.pred_bg_map = nn.ModuleList()  # 创建一个空的nn.ModuleList()对象，用于存储预测图层的模块。
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.pred_bg_map.append(
                nn.Sequential(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(1,affine=True,momentum=0.1)) )
                
                
    def init_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                # nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, target_image, ref_imgs):
        assert (len(ref_imgs) == self.nb_ref_imgs)
        input = [target_image]
        input.extend(ref_imgs)
        input = torch.cat(input, 1)

        b, _, h, w = input.shape
        encode = [input]
        encode.append(self.conv1(encode[-1]))

        for i, layer in enumerate(self.encoding_layers):
            encode.append(layer(encode[-1]))

        out = encode[-1]

        pose = self.pose_pred(out)   # b, 6*n_motions, 15, 20
        pose = pose.mean(3).mean(2)  # b, 6*4
        
        pose = 0.01 * pose.view(pose.size(0), self.n_motions,1,1,6)  # b,4,1,1,6

        if self.n_motions>1:
            pose[:, 1:,:,:,3:]=0.
            pose=torch.cat((pose[:,:1],pose[:,:1]+pose[:,1:]),dim=1)
           
            

        decode1 = [out]
        decode2 = [out]
        predicts = []
        predicts_bg = []
        for i, layer in enumerate(self.decoding_layers1):
            out = layer(decode1[-1], encode[-2 - i])
            decode1.append(out)

            j = len(self.decoding_layers1) - i
            if j <= self.predicts:
                pred_bg = self.pred_bg_map[j - 1](decode1[-1])
                predicts_bg.append(pred_bg)
              
                if len(predicts_bg) > 1:
                    predicts_bg[-1] = predicts_bg[-1]+ scaling(predicts_bg[-2],output_size=predicts_bg[-1].shape)  # residual learning
                #decode[-1] = torch.cat([decode[-1][:, :self.pred_planes], decode[-1][:, self.pred_planes:]],dim=1)  # residual learning
                     #print(np.shape(decode[-1]),np.shape(predicts[-1]), np.shape(predicts_bg[-1]))
                decode1[-1] = torch.cat([decode1[-1][:,:1]+predicts_bg[-1], decode1[-1][:, 1:]],dim=1)  # residual learning


        for i, layer in enumerate(self.decoding_layers2):
                    out = layer(decode2[-1], encode[-2 - i])
                    decode2.append(out)

                    j = len(self.decoding_layers1) - i
                    if j <= self.predicts:
                        pred = self.predict_maps[j - 1](decode2[-1])
                        predicts.append(pred)
                        
                        if len(predicts) > 1:
                            predicts[-1] = predicts[-1] + scaling(predicts[-2],output_size=predicts[-1].shape)  # residual learning
                            
                        #decode[-1] = torch.cat([decode[-1][:, :self.pred_planes], decode[-1][:, self.pred_planes:]],dim=1)  # residual learning
                            #print(np.shape(decode[-1]),np.shape(predicts[-1]), np.shape(predicts_bg[-1]))
                        decode2[-1] = torch.cat([decode2[-1][:, :self.pred_planes] + predicts[-1], decode2[-1][:, self.pred_planes:]],dim=1)  # residual learning


        predicts.reverse()
        predicts_bg.reverse()
        
        mask = predicts_bg
        mask = [torch.sigmoid(predicts_bg[i]) for i in range(self.predicts)]
        exps = predicts
        #print(exps[0].cpu().data.numpy()[0,:,10,100])
        exps = [F.softmax(predicts[i],dim=1) for i in range(self.predicts)]   # b,4,480,640
        #print('exp = ',np.shape(exps[0]))   # 5* (b,4,480,640)
        #print(exps[0].cpu().data.numpy()[0,:,10,100])  # The mixture weights sum to 1 for each pixel
        
       
        # unsqueeze(4) 会将指定维度dim=4的大小增加为1，从而扩展张量的维度 
        final_pose=[torch.sum(pose*exps[i].unsqueeze(4),dim=1).permute(0,3,1,2) for i in range(self.predicts)]  # b,6,480,640
        test = [final_pose[i] - pose[:,0].view(-1,6,1,1) for i in range(self.predicts)]
        ego_pose=pose[:,0].view(-1,1,6)   # b,1,6, first pose
        if self.training:
            return exps, ego_pose,final_pose, mask
        else:
            return exps[0],ego_pose,final_pose[0], mask[0]#, test[0]
        



class ECN_Pose(nn.Module):    # share encode, 2 decodeur 2 predict 
    def __init__(self, input_size, nb_ref_imgs=2, in_planes=3,init_planes=16, scale_factor=0.5, growth_rate=16,
                 final_map_size=1, n_motions=5,
                 norm_type='gn'):
        super(ECN_Pose, self).__init__()
        self.scale_factor = scale_factor
        self.final_map_size = final_map_size
        self.encoding_layers = nn.ModuleList()
        self.decoding_layers1 = nn.ModuleList()
        self.decoding_layers2 = nn.ModuleList()

        self.nb_ref_imgs = nb_ref_imgs
        self.pred_planes = n_motions   # 4
        self.n_motions = n_motions

        in_planes = (1 + nb_ref_imgs) *in_planes

        out_planes = init_planes
        output_size = input_size
        self.conv1 = nn.Conv2d(in_planes, init_planes, kernel_size=3, padding=1, stride=2, bias=False)
        output_size = math.floor(output_size / 2)
        while math.floor(output_size * scale_factor) >= final_map_size:
            new_out_planes = out_planes + growth_rate
            if len(self.encoding_layers) == 0:
                kernel_size = 3
            else:
                kernel_size = 3
            self.encoding_layers.append(
                CascadeLayer(in_planes=out_planes, out_planes=new_out_planes, kernel_size=kernel_size,
                             scale_factor=scale_factor,norm_type=norm_type))
            output_size = math.floor(output_size * scale_factor)
            out_planes = out_planes + growth_rate

        print(len(self.encoding_layers), ' encoding layers.')
        print(out_planes, ' encoded feature maps.')

        self.pose_pred = SingleConvBlock(out_planes, 6*4, kernel_size=1, padding=0,
                                         norm_type=norm_type)

        in_planes2 = out_planes  # encoder planes
        self.predicts = 50
        planes = []
        for i in range(len(self.encoding_layers) + 1):
        #for i in range(len(self.encoding_layers)):
            if i == len(self.encoding_layers):
                in_planes2 = in_planes  # encoder planes
                new_out_planes = max(in_planes, self.pred_planes)
            else:
                in_planes2 = in_planes2 - growth_rate  # encoder planes
                new_out_planes = max(out_planes - growth_rate, self.pred_planes)
            self.decoding_layers1.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            self.decoding_layers2.append(
                InvertedCascadeLayer(in_planes=out_planes, in_planes2=in_planes2, out_planes=new_out_planes,norm_type=norm_type))
            out_planes = new_out_planes
            planes.append(out_planes)

        print(len(self.decoding_layers1), ' decoding layers for task1.')
        print(len(self.decoding_layers2), ' decoding layers for task2')
        print(out_planes, ' decoded feature maps.')
        planes.reverse()

        self.predicts=len(planes)
        self.predict_maps = nn.ModuleList()
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.predict_maps.append(
                nn.Sequential(SingleConvBlock(planes[i], self.pred_planes, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(self.pred_planes,affine=True,momentum=0.1))
            )
                
        self.pred_bg_map = nn.ModuleList()  # 创建一个空的nn.ModuleList()对象，用于存储预测图层的模块。
        for i in range(self.predicts):
            if False:
                self.predict_maps.append(SingleConvBlock(planes[i], 1, kernel_size=3, padding=1, norm_type=norm_type))
            else:
                self.pred_bg_map.append(
                nn.Sequential(SingleConvBlock(planes[i],4, kernel_size=3, padding=1, norm_type=norm_type),
                              nn.BatchNorm2d(4,affine=True,momentum=0.1)) )
                
                
    def init_weights(self):

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                # nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.InstanceNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, target_image, ref_imgs):
        assert (len(ref_imgs) == self.nb_ref_imgs)
        input = [target_image]
        input.extend(ref_imgs)
        input = torch.cat(input, 1)

        b, _, h, w = input.shape
        encode = [input]
        encode.append(self.conv1(encode[-1]))

        for i, layer in enumerate(self.encoding_layers):
            encode.append(layer(encode[-1]))

        out = encode[-1]

        pose = self.pose_pred(out)   # b, 6*n_motions, 15, 20
        pose = pose.mean(3).mean(2)  # b, 6*4
        
        pose = 0.01 * pose.view(pose.size(0), 4,1,1,6)  # b,4,1,1,6

        if self.n_motions>1:
            pose[:, 1:,:,:,3:]=0.
            pose=torch.cat((pose[:,:1],pose[:,:1]+pose[:,1:]),dim=1)
           
            

        decode1 = [out]
        decode2 = [out]
        predicts = []
        predicts_bg = []
        for i, layer in enumerate(self.decoding_layers1):
            out = layer(decode1[-1], encode[-2 - i])
            decode1.append(out)

            j = len(self.decoding_layers1) - i
            if j <= self.predicts:
                pred_bg = self.pred_bg_map[j - 1](decode1[-1])
                predicts_bg.append(pred_bg)
              
                if len(predicts_bg) > 1:
                    predicts_bg[-1] = predicts_bg[-1]+ scaling(predicts_bg[-2],output_size=predicts_bg[-1].shape)  # residual learning
               
                decode1[-1] = torch.cat([decode1[-1][:,:4]+predicts_bg[-1], decode1[-1][:, 4:]],dim=1)  # residual learning


        for i, layer in enumerate(self.decoding_layers2):
            out = layer(decode2[-1], encode[-2 - i])
            decode2.append(out)

            j = len(self.decoding_layers1) - i
            if j <= self.predicts:
                pred = self.predict_maps[j - 1](decode2[-1])
                predicts.append(pred)
                
                if len(predicts) > 1:
                    predicts[-1] = predicts[-1] + scaling(predicts[-2],output_size=predicts[-1].shape)  # residual learning
                    
               
                decode2[-1] = torch.cat([decode2[-1][:, :self.pred_planes] + predicts[-1], decode2[-1][:, self.pred_planes:]],dim=1)  # residual learning


        predicts.reverse()
        predicts_bg.reverse()
        
        mask = predicts_bg
        mask = [F.softmax(predicts_bg[i],dim=1) for i in range(self.predicts)]
        exps = predicts

        exps = [F.softmax(predicts[i],dim=1) for i in range(self.predicts)]  
       
        final_pose=[torch.sum(pose*mask[i].unsqueeze(4),dim=1).permute(0,3,1,2) for i in range(self.predicts)]  
        test = [final_pose[i] - pose[:,0].view(-1,6,1,1) for i in range(self.predicts)]
        ego_pose=pose[:,0].view(-1,1,6)  
        if self.training:
            return exps, ego_pose,final_pose, mask
        else:
            return exps[0],ego_pose,final_pose[0], mask[0]
