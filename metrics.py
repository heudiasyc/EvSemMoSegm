import cv2
import numpy as np
from skimage import morphology
    
def box_overlap(gt_box, pred_box, sueil=0.5): # match box
    px,py,pw,ph = pred_box
    gx,gy,gw,gh = gt_box
    area_p = pw*ph
    area_g = gw*gh

    w = min(px+pw, gx+gw) - max(px,gx)
    h = min(py+ph, gy+gh) - max(py,gy)

    if w<=0 or h<=0:
        return 0
    # overlap with gt
    overlap_gt = w * h
    overlap_rate = overlap_gt/(area_g+area_p-overlap_gt)
    # overlap with other
    overlap_out = area_p - overlap_gt
    if overlap_rate>=sueil and overlap_gt>overlap_out :
        return 1
    else:
        return 0
    
# if a box is in another big box
def is_inside(big_box, small_box):
    bx, by, bw, bh = big_box
    sx, sy, sw, sh = small_box
    if bx <= sx and by <= sy and bx + bw >= sx + sw and by + bh >= sy + sh:
        return True
    return False


def find_box_gt(img,nb_class):
    bboxs = []
    for i in range(nb_class):  # sépqrer les labels
        m1_gt = np.where(img==(i+1),1,0)   # mask pour 1 class gt
        m1_gt = np.uint8(m1_gt)
        contours_gt, _ = cv2.findContours(m1_gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours_gt)>1:   # filter all small boxes who are in another big box
            bounding_boxes = [cv2.boundingRect(contour) for contour in contours_gt]
            x_min,y_min = min(box[0] for box in bounding_boxes), min(box[1] for box in bounding_boxes)
            x_max, y_max = max(box[0] + box[2] for box in bounding_boxes), max(box[1] + box[3] for box in bounding_boxes)
            big_box = (x_min, y_min, x_max - x_min, y_max - y_min)
            filtered_boxes = [box for box in bounding_boxes if not is_inside(big_box, box)]
            for box in filtered_boxes:
                print('box size = ',box[3]*box[2])
                bboxs.append((box[0]-4, box[1]-3, box[2]+8, box[3]+6))
        else:
            for contour in contours_gt:
                x,y,w,h = cv2.boundingRect(contour)
                print('box size = ',w*h)
                bboxs.append((x-4, y-3, w+8, h+6))
    return bboxs



def find_box_pred(img, nb_class):
    bboxs = []
    for i in range(nb_class):
        mask = np.where(img==(i+1),1,0)
        mask = np.uint8(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            if w*h >3000:  # supprime small box for EVIMO2
                bboxs.append((x-7, y-5, w+14, h+10))
    return bboxs

# calculer detection rate
def detection_rate(img_gt, img_pred, nb_class = 3):
    img_gt.reshape(img_gt.shape[0], img_gt.shape[1],1)
    img_pred.reshape(img_pred.shape[0],img_pred.shape[1],1)
    #w,h,_ = img_gt.shape
    bboxs_all_gt = find_box_gt(img_gt, nb_class)
    bboxs_all_pred = find_box_pred(img_pred, nb_class)
   
    nb_detect=0
    for bbox_g in bboxs_all_gt:
        for bbox_p in bboxs_all_pred:
            if box_overlap(bbox_g,bbox_p)==1:
                nb_detect+=1    
                break
   
    if len(bboxs_all_gt)==0: 
        dr = -1
    else:
        dr = nb_detect/len(bboxs_all_gt)
    return bboxs_all_gt,bboxs_all_pred,dr


def box_IoU(pred_box,gt_box):
    px,py,pw,ph = pred_box
    gx,gy,gw,gh = gt_box
    area_p = pw*ph
    area_g = gw*gh

    w = min(px+pw, gx+gw) - max(px,gx)
    h = min(py+ph, gy+gh) - max(py,gy)
    if w<0 or h<0: overlap = 0
    else:  overlap = w * h
    if overlap <=0 : iou = -1
    else: iou = overlap/(area_g+area_p-overlap)
    #print('pr_iou = ',iou)
    return iou


def Precision_Recall(img_gt,img_pred, nb_class=3):
    img_gt.reshape(img_gt.shape[0], img_gt.shape[1],1)
    img_pred.reshape(img_pred.shape[0],img_pred.shape[1],1)
    bboxs_all_gt = find_box_gt(img_gt, nb_class)
    bboxs_all_pred = find_box_pred(img_pred,nb_class)
    #if len(bboxs_all_gt)==0 or len(bboxs_all_pred)==0: return 0,0,0
    TP, FN, FP = 0,0,0
    nb_pred = len(bboxs_all_pred)
    # nb_gt = len(bboxs_all_gt)
    for box_g in bboxs_all_gt:
        nb_match = 0
        for box_p in bboxs_all_pred:
            iou = box_IoU(box_p, box_g)
            if iou >= 0.5:
                nb_match += 1
        if nb_match > 0: 
            TP+=1
            nb_pred -= (nb_match-1)
    if TP>len(bboxs_all_gt): raise ValueError("Wrong TP",TP,nb_pred)
    FN = len(bboxs_all_gt)-TP
    FP = nb_pred -TP if TP<=nb_pred else 0

    print('TP,FN,FP = ', TP,FN,FP)
    return TP,FN,FP

def PR_box(box_gt, box_pred):
    #if len(box_gt)==0 : return 0,0,len(box_pred)  #or len(box_pred)==0
    TP, FN, FP = 0,0,0
    nb_pred = len(box_pred)
    nb_gt = len(box_gt)
    for box_g in box_gt:
        nb_match = 0
        for box_p in box_pred:
            iou = box_IoU(box_p, box_g)
            if iou >= 0.5:
                nb_match += 1
        if nb_match > 0: 
            TP+=1
            nb_pred -= (nb_match-1)
    if TP>len(box_gt) or TP>nb_pred: raise ValueError("Wrong TP")
    #if nb_pred <=0: raise ValueError('Wrong nb_pred')
    FN = len(box_gt)-TP
    FP = nb_pred -TP

    # print('TP,FN,FP = ', TP,FN,FP)
    return TP,FN,FP



# Pour tous les classes, calculer TP FP FN, precision et recall , F1 score
def TF_class(img_gt, img_pred, nb_class=3):
    img_gt.reshape(img_gt.shape[0], img_gt.shape[1],1)
    img_pred.reshape(img_pred.shape[0],img_pred.shape[1],1)
    res = []
    for i in range(nb_class):
        bboxs_gt = []
        m1_gt = np.where(img_gt==(i+1),1,0)   # mask pour 1 class gt
        m1_gt = np.uint8(m1_gt)
        contours_gt, _ = cv2.findContours(m1_gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_size = 460*640
        if len(contours_gt)>1:   # filter all small boxes who are in another big box
            bounding_boxes = [cv2.boundingRect(contour) for contour in contours_gt]
            x_min,y_min = min(box[0] for box in bounding_boxes), min(box[1] for box in bounding_boxes)
            x_max, y_max = max(box[0] + box[2] for box in bounding_boxes), max(box[1] + box[3] for box in bounding_boxes)
            big_box = (x_min, y_min, x_max - x_min, y_max - y_min)
            filtered_boxes = [box for box in bounding_boxes if not is_inside(big_box, box)]
            for box in filtered_boxes:
                min_size = min(box[2]*box[3], min_size)
                bboxs_gt.append((box[0]-4, box[1]-3, box[2]+8, box[3]+6))
        else:
            for contour in contours_gt:
                x,y,w,h = cv2.boundingRect(contour)
                min_size = min(w*h, min_size)
                bboxs_gt.append((x-4, y-3, w+8, h+6))
        bboxs_pred = []
        mask = np.where(img_pred==(i+1),1,0)
        mask = np.uint8(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x,y,w,h = cv2.boundingRect(contour)
            if w*h >=min_size*0.8:
                bboxs_pred.append((x-7, y-5, w+14, h+10))

        tf,fn,fp= PR_box(bboxs_gt,bboxs_pred)
       
        res.append([tf,fn,fp])
    return res  # res: nb_class*3



            
