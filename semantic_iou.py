import numpy as np
import cv2

# label <==> one-hot <==> color
def colormap_vor():     
    # create a colormap  29 objets,
    
    #  -----12------
    # colormap = [[0, 0, 0], [128, 0, 0], [0, 128, 0],  [0, 0, 128], [128, 0, 128], [0, 128, 128], [192, 128, 0], 
    #             [255,0,64], [0, 192, 0], [64, 128, 255], [192, 128, 128], [128,192,128]]

    # classes = ['0background', '1toygun', '2turntable', '3drone', '4drone', '5box', '6car', '7car+wheels', '8cylinder', '9checkerboard', 
    #            '10box', '11cylinder'] 

#----------29 ----------
    # colormap = [[0, 0, 0], [128, 0, 0], [0, 128, 0],  [0, 0, 128], [128, 128, 0],[128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [0,64,0], 
    #             [0,0,64], [64, 128, 0], [64, 0, 128], [0, 64, 128], [192, 0, 0], [0, 192, 0], [0, 0, 192], [192, 128, 0], [192, 0, 128],[0, 192, 128],
    #             [64, 128, 128], [128, 64, 128], [128, 128, 64], [192, 128, 128],[128, 192,128], [128, 128, 192], [64, 128, 255], [255,0,64], [128,64,255]]

    # classes = ['0background', 'no1', 'no2', 'no3', 'no4', '5box', '6car', '7no', '8cylinder', '9checkerboard', 
    #            '10box', '11cylinder', '12plane', '13car', '14drone', '15drone', '16knife', '17marker', '18marker', '19marker', '20marker', 
    #             '21no', '22tabletop', '23toygun', '24turntable', '25wheel', '26wheel', '27wheel', '28wheel']  

#----------25 ----------
    # colormap = [[0, 0, 0], [128, 0, 0], [0, 128, 0],  [0, 0, 128], [128, 128, 0],[128, 0, 128], [0, 128, 128],
    #             [64, 128, 0], [64, 0, 128], [0, 64, 128], [192, 0, 0], [0, 192, 0], [0, 0, 192], [192, 128, 0], [192, 0, 128],[0, 192, 128],
    #             [64, 128, 128], [128, 64, 128], [128, 128, 64], [192, 128, 128],[128, 192,128], [128, 128, 192], [64, 128, 255], [255,0,64], [128,64,255]]

    # classes = ['0background', 'no1', 'no2', 'no3', 'no4', '5box', '6car', '7no', '8cylinder', '9checkerboard', 
    #            '10box', '11cylinder', '12plane', '13car+wheels', '14drone', '15drone', '16knife', '17marker', '18marker', '19marker', '20marker', 
    #             '21no', '22tabletop', '23toygun', '24turntable']  

#----------7-----------
    colormap = [[0, 0, 0], [0, 192, 0], [64, 128, 192], [192, 0, 0], [192, 128, 0],[0, 0, 192],  [192, 128, 192]]
    classes = ['0background', '1boxes', '2markers', '3drones', '4cars', '5others', '6checkerboard'] 


#----------8-----------
    # colormap = [[0, 0, 0], [0, 100, 0], [64, 128, 192], [192, 0, 0], [192, 128, 0],[0, 0, 192],  [192, 128, 192], [0, 255, 0]]
    # classes = ['0background', '1boxes', '2tabletop', '3drones', '4cars', '5turntable', '6checkerboard', '7toygun'] 


# ----------6-----------
    # colormap = [[0, 0, 0], [0, 192, 0], [64, 128, 192], [192, 0, 0], [192, 128, 0],[192, 128, 192]]
    # classes = ['0background', '1boxes+drones', '2tabletop', '3turn+gun', '4cars', '5checkerboard'] 

    return colormap, classes 

def label_to_onehot(label, colormap):  
    """  
    Converts a segmentation label (H, W, C) to (H, W, K) where the last dim is a one  
    hot encoding vector, C is usually 1 or 3, and K is the number of class.  
    """  
    semantic_map = []  
    for colour in colormap:  
        equality = np.equal(label, colour)  
        class_map = np.all(equality, axis=-1)  
        semantic_map.append(class_map)  
    semantic_map = np.stack(semantic_map, axis=-1).astype(np.float32)  
    return semantic_map  

def onehot_to_label(semantic_map, colormap):  
    """  
    Converts a mask (H, W, K) to (H, W, C)  
    """  
    x = np.argmax(semantic_map, axis=-1)  
    colour_codes = np.array(colormap)  
    label = np.uint8(colour_codes[x.astype(np.uint8)])  
    return label  


# calculer mIoU
class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,)*2)

    def Pixel_Accuracy(self):
        # acc = (TP + TN) / (TP + TN + FP + TN)
        Acc = np.diag(self.confusion_matrix).sum() / \
            self.confusion_matrix.sum()
        return Acc

    def Pixel_Accuracy_Class(self):
        # acc = (TP) / TP + FP
        
        Acc = np.diag(self.confusion_matrix) / \
            self.confusion_matrix.sum(axis=1)
        Acc_class = np.nanmean(Acc)
        return Acc_class

    def Mean_Intersection_over_Union(self):
        MIoU = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
            np.diag(self.confusion_matrix))
        MIoU = np.nanmean(MIoU)
        return MIoU

    def Frequency_Weighted_Intersection_over_Union(self):
        # FWIOU =     [(TP+FN)/(TP+FP+TN+FN)] *[TP / (TP + FP + FN)]
        freq = np.sum(self.confusion_matrix, axis=1) / \
            np.sum(self.confusion_matrix)
        iu = np.diag(self.confusion_matrix) / (
            np.sum(self.confusion_matrix, axis=1) + np.sum(self.confusion_matrix, axis=0) -
            np.diag(self.confusion_matrix))

        FWIoU = (freq[freq > 0] * iu[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class**2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)

def measure_pa_miou(num_class, gt_image, pre_image):
    metric = Evaluator(num_class)
    metric.add_batch(gt_image, pre_image)
    acc = metric.Pixel_Accuracy()
    mIoU = metric.Mean_Intersection_over_Union()
    return mIoU




def label_6(gt_mask):  # label_6
    #supprime 1,2,3,4,21,
    gt_mask[gt_mask==21] = 0
    gt_mask[gt_mask==1] = 0
    gt_mask[gt_mask==2] = 0
    gt_mask[gt_mask==3] = 0
    gt_mask[gt_mask==4] = 0


    # box00-03 7 5 10 8 + can 13-> 1   # drones 14 15-> 1
    gt_mask[gt_mask==7] = 1
    gt_mask[gt_mask==5] = 1
    gt_mask[gt_mask==10] = 1
    gt_mask[gt_mask==8] = 1
    gt_mask[gt_mask==11] = 1
    gt_mask[gt_mask==14] = 1
    gt_mask[gt_mask==15] = 1

    # carre ban 17,18,19,20 + tabletop 22 + knife 16+ plane 12-> 2
    mask_carre = np.logical_or.reduce((gt_mask == 17, gt_mask == 18, gt_mask == 19, gt_mask == 20, gt_mask == 22, gt_mask==16, gt_mask==12))
    gt_mask = np.where(mask_carre, 2 ,gt_mask)

    # turntable 24 toygun 23-> 3
    gt_mask[gt_mask==24] = 3
    gt_mask[gt_mask==23] = 3

    # car00 car01 wheel00-03: 13 6 25 26 27 28 -> 4
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28, gt_mask == 13, gt_mask == 6))
    gt_mask = np.where(mask_car,4,gt_mask)

    # checkerboard 9 -> 5
    gt_mask[gt_mask==9] = 5

    return gt_mask


def label_8(gt_mask):  # label_8
    #supprime 1,2,3,4,21,
    gt_mask[gt_mask==21] = 0
    gt_mask[gt_mask==1] = 0
    gt_mask[gt_mask==2] = 0
    gt_mask[gt_mask==3] = 0
    gt_mask[gt_mask==4] = 0


    # box00-03 7 5 10 8 + can 13-> 1
    gt_mask[gt_mask==7] = 1
    gt_mask[gt_mask==5] = 1
    gt_mask[gt_mask==10] = 1
    gt_mask[gt_mask==8] = 1
    gt_mask[gt_mask==11] = 1


    # carre ban 17,18,19,20 + tabletop 22-> 2
    mask_carre = np.logical_or.reduce((gt_mask == 17, gt_mask == 18, gt_mask == 19, gt_mask == 20, gt_mask == 22, gt_mask==16, gt_mask==12))
    gt_mask = np.where(mask_carre, 2 ,gt_mask)

    # drones 14 15-> 3
    gt_mask[gt_mask==14] = 3
    gt_mask[gt_mask==15] = 3

    # car00 car01 wheel00-03: 13 6 25 26 27 28 -> 4
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28, gt_mask == 13, gt_mask == 6))
    gt_mask = np.where(mask_car,4,gt_mask)

    # others: knife00 16 plane 12 toy 23 turntable 24 -> 5
    gt_mask[gt_mask==24] = 5

    # checkerboard 9 -> 6
    gt_mask[gt_mask==9] = 6

    # toygun 23 -> 7
    gt_mask[gt_mask==23] = 7

    return gt_mask


def label_7(gt_mask):  # label_7
    #supprime 1,2,3,4,21,
    gt_mask[gt_mask==21] = 0
    gt_mask[gt_mask==1] = 0
    gt_mask[gt_mask==2] = 0
    gt_mask[gt_mask==3] = 0
    gt_mask[gt_mask==4] = 0


    # box00-03 7 5 10 8 + can 13-> 1
    gt_mask[gt_mask==7] = 1
    gt_mask[gt_mask==5] = 1
    gt_mask[gt_mask==10] = 1
    gt_mask[gt_mask==8] = 1
    gt_mask[gt_mask==11] = 1


    # carre ban 17,18,19,20 + tabletop 22-> 2
    mask_carre = np.logical_or.reduce((gt_mask == 17, gt_mask == 18, gt_mask == 19, gt_mask == 20, gt_mask == 22))
    gt_mask = np.where(mask_carre, 2 ,gt_mask)

    # drones 14 15-> 3
    gt_mask[gt_mask==14] = 3
    gt_mask[gt_mask==15] = 3

    # car00 car01 wheel00-03: 13 6 25 26 27 28 -> 4
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28, gt_mask == 13, gt_mask == 6))
    gt_mask = np.where(mask_car,4,gt_mask)

    # others: knife00 16 plane 12 toy 23 turntable 24 -> 5
    mask_others = np.logical_or.reduce((gt_mask == 16, gt_mask == 12, gt_mask == 23, gt_mask == 24))
    gt_mask = np.where(mask_others,5,gt_mask)


    # checkerboard 9 -> 6
    gt_mask[gt_mask==9] = 6

    return gt_mask

def label_16(gt_mask):
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28))
    gt_mask = np.where(mask_car,13,gt_mask)
    #supprime 1,2,3,4,21, 7, 22
    gt_mask[gt_mask==21] = 0
    gt_mask[gt_mask==1] = 0
    gt_mask[gt_mask==2] = 0
    gt_mask[gt_mask==3] = 0
    gt_mask[gt_mask==4] = 0
    gt_mask[gt_mask==7] = 0
    gt_mask[gt_mask==22] = 0
    # yuanpan 24-> 2
    gt_mask[gt_mask==24] = 2

    # toy gun  23-> 1
    gt_mask[gt_mask==23] = 1
    
    # dao 16->4
    gt_mask[gt_mask==16] = 4
    
    gt_mask[gt_mask==10] = 5
    gt_mask[gt_mask==13]=6
    gt_mask[gt_mask==11] = 8
    gt_mask[gt_mask==14]=10
    gt_mask[gt_mask==15]=10

    # carre ban 17,18,19,20 -> 7
    mask_carre = np.logical_or.reduce((gt_mask == 17, gt_mask == 18, gt_mask == 19, gt_mask == 20))
    gt_mask = np.where(mask_carre, 7 ,gt_mask)

    # airplan 12-> 3
    gt_mask[gt_mask==12] = 3

    return gt_mask

def label_161(gt_mask):    # +21  supprime 22
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28))
    gt_mask = np.where(mask_car,13,gt_mask)

    #supprime 1,2,3,4,21
    gt_mask[gt_mask==21] = 0
    gt_mask[gt_mask==1] = 0
    gt_mask[gt_mask==2] = 0
    gt_mask[gt_mask==3] = 0
    gt_mask[gt_mask==4] = 0


    # yuanpan 24-> 2
    gt_mask[gt_mask==24] = 2

    # toy gun  23-> 1
    gt_mask[gt_mask==23] = 1
    
    # dao 16->4
    gt_mask[gt_mask==16] = 4
    
    # carre ban 17,18,19,20 -> 7
    mask_carre = np.logical_or.reduce((gt_mask == 17, gt_mask == 18, gt_mask == 19, gt_mask == 20))
    gt_mask = np.where(mask_carre, 7 ,gt_mask)

    # unkown 21-> 16
    gt_mask[gt_mask==22] = 3

    return gt_mask

def label_25(gt_mask):
    mask_car = np.logical_or.reduce((gt_mask == 25, gt_mask == 26, gt_mask == 27, gt_mask == 28))
    gt_mask = np.where(mask_car,13,gt_mask)

    return gt_mask

