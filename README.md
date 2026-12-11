# Vision-based robotic waste picking

This repository accompanies Ayodele Babatunde's thesis on bounding-box-centre and distance-transform picking points for plastic, cardboard and metal waste objects. The thesis compared both points from the same YOLOv8s instance segmentation prediction using a Niryo Ned2.

## Colab fine-tuning

1. Open `Lab_Finetune_v4_GPU.ipynb` in Google Colab and select a GPU runtime. The recorded experiments used Ultralytics 8.4.208 and a Tesla T4.
2. Provide the prepared combined dataset, `Lab_Supplement_v4.zip`, `data.yaml` and the initial checkpoint `best_2.pt` when prompted. The YAML file defines the training and validation image directories and the three material classes. The notebook keeps shared training settings in `COMMON`.
3. The final checkpoint used for the robotic trials was `best_3.pt`.

The source datasets are [ZeroWaste](https://doi.org/10.1109/CVPR52688.2022.02047) and [Qiongxia Qu's COLARP dataset](https://www.kaggle.com/datasets/qiongxiaqu/colarp-dataset-ai-based-waste-soring-with-robot). The laboratory supplement contains images captured with the robot camera. The notebooks require separate copies of the prepared datasets and model checkpoints.

## Picking-point preview and robot trials

`AYODELE_PICKING_LOOP_DRAFT.py` runs the model and calculates both candidate points. Use a Python environment with Ultralytics, OpenCV, Pillow and NumPy. Keep `best_3.pt` alongside the script or specify its path with `--model`.

```text
python AYODELE_PICKING_LOOP_DRAFT.py --image example.jpg
```

For physical trials, use the laboratory's PyNiryo environment and the saved observation poses, bin drop-off pose and calibrated workspace configuration in Niryo Studio. Pass the address of the robot with `--ip`. The conveyor workspace JSON is specific to the physical setup.

## Data preparation

- `build_zerowaste_baseline.py` converts ZeroWaste polygon annotations from COCO to YOLO.
- `prepare_colarp_label_studio.py` pairs each COLARP `.txt` annotation file with its corresponding image by matching filenames and packages the original annotations for import into Label Studio. The author then reviewed the polygons and changed the material labels manually in Label Studio.

## Citation

To cite this project, use the versioned release referenced in the thesis. See `CITATION.cff` for the author and version.
