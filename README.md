# Stage_chenao

Event-based Semantic-aided Motion Segmentation

# Usage
- For the dataset EVIMO, use the code [here](https://github.com/better-flow/evimo/tree/evimo1) to regenerate the depth image with background.

- For the dataset EVIMO2, use the code [here]() to generate the ground truth IMO mask for the motion segmentation task.

- For training

    `data_dir=/path/to/dataset/`

    `CUDA_VISIBLE_DEVICES=0 python3 main.py $data_dir -j 8 --batch-size 32 -f 50 --lr 1e-2 --sequence-length 5 --log-output --with-gt --epochs 50 -c 4 >evimo1.log&`

- For testing
    
    `dispnet_dir=/path/to/dispnet_model_best.pth.tar`

    `posenet_dir=/path/to/exp_pose_model_best.pth.tar`

    `data_dir=/path/to/test/sequence/`

    `output_dir=/path/to/save`

    `python3 run_inference.py --dataset-dir $data_dir --pretrained-dispnet $dispnet_dir --pretrained-posenet $posenet_dir --sequence-length 5 --norm-type fd --output-dir $output_dir -c 4`

There are some subtle differences between the training and testing codes of EVIMO and EVIMO2. Please see the code comments for details.


All dataset data is in cassio02 my **dataset** folder

# Citation

When using this code, please cite our work:

```
@inproceedings{jiang:visapp2024,
  author = {Jiang, Chenao and Moreau, Julien and Davoine, Franck},
  title = {Event-Based Semantic-Aided Motion Segmentation},
  booktitle = {19th International Conference on Computer Vision Theory and Applications ({VISAPP})},
  volume = {4},
  pages = {159--171},
  publisher = {{SCITEPRESS}},
  year = {2024},
  month = Feb,
  address = {Rome, Italy}
}
```
