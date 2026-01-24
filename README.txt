1. Libraries required to run the project:

numpy==1.24.3
opencv_python==4.8.0.74
torch==2.0.1
torchvision==0.15.2
ultralytics==8.0.196
scikit_learn==1.3.0
matplotlib==3.7.2

Note: The code is compatible with most recent versions of these libraries. The versions above are indicative.
GPU support (CUDA) is highly recommended for faster inference and training, but CPU execution is supported.

2. How to run your code and where to look for the output files.

The project is structured into three main tasks: 
- Task 1: Face Detection (CNN + Sliding Window)
- Task 2: Character Recognition (Pipeline: Detection -> Classification)
- Bonus: Face Detection & Recognition using YOLOv8

--- RUNNING INFERENCE (Generating Solutions) ---

To generate the submission files (npy files) for the test set (folder 'testare/testare'):

a) Task 1 (Face Detection)
   Script: testare_task1.py
   Command: python testare_task1.py
   Output: evaluare/fisiere_solutie/342_Circiumaru_Adelin_v2/task1/
           (Generates detections_all_faces.npy, scores_all_faces.npy, file_names_all_faces.npy)

b) Task 2 (Character Recognition)
   Script: testare_task2.py
   Command: python testare_task2.py
   Output: evaluare/fisiere_solutie/342_Circiumaru_Adelin_v2/task2/
           (Generates .npy files for each character: fred, velma, daphne, shaggy)

c) Bonus (YOLOv8)
   Script: testare_bonus_yolo.py
   Command: python testare_bonus_yolo.py
   Output: evaluare/fisiere_solutie/342_Circiumaru_Adelin_v2/bonus/
           (Generates subfolders 'task1' and 'task2' with respective .npy files)

