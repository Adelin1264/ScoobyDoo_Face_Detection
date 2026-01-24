import numpy as np
import matplotlib.pyplot as plt
import os

# --- HELPER FUNCTIONS (Same as original) ---
def intersection_over_union(bbox_a, bbox_b):
    x_a = max(bbox_a[0], bbox_b[0])
    y_a = max(bbox_a[1], bbox_b[1])
    x_b = min(bbox_a[2], bbox_b[2])
    y_b = min(bbox_a[3], bbox_b[3])

    inter_area = max(0, x_b - x_a + 1) * max(0, y_b - y_a + 1)

    box_a_area = (bbox_a[2] - bbox_a[0] + 1) * (bbox_a[3] - bbox_a[1] + 1)
    box_b_area = (bbox_b[2] - bbox_b[0] + 1) * (bbox_b[3] - bbox_b[1] + 1)
    
    if box_a_area + box_b_area - inter_area == 0: return 0.0
    
    iou = inter_area / float(box_a_area + box_b_area - inter_area)
    return iou

def compute_average_precision(rec, prec):
    m_rec = np.concatenate(([0], rec, [1]))
    m_pre = np.concatenate(([0], prec, [0]))
    for i in range(len(m_pre) -  1, -1, 1):
        m_pre[i] = max(m_pre[i], m_pre[i + 1])
    m_rec = np.array(m_rec)
    i = np.where(m_rec[1:] != m_rec[:-1])[0] + 1
    average_precision = np.sum((m_rec[i] - m_rec[i - 1]) * m_pre[i])
    return average_precision

def eval_detections(detections, scores, file_names, ground_truth_path, title="All Faces"):
    ground_truth_file = np.loadtxt(ground_truth_path, dtype='str')
    ground_truth_file_names = np.array(ground_truth_file[:, 0])
    ground_truth_detections = np.array(ground_truth_file[:, 1:], int)

    num_gt_detections = len(ground_truth_detections)
    gt_exists_detection = np.zeros(num_gt_detections)
    
    # Sort detections by score
    sorted_indices = np.argsort(scores)[::-1]
    file_names = file_names[sorted_indices]
    scores = scores[sorted_indices]
    detections = detections[sorted_indices]

    num_detections = len(detections)
    true_positive = np.zeros(num_detections)
    false_positive = np.zeros(num_detections)

    for detection_idx in range(num_detections):
        indices_detections_on_image = np.where(ground_truth_file_names == file_names[detection_idx])[0]
        gt_detections_on_image = ground_truth_detections[indices_detections_on_image]
        bbox = detections[detection_idx]
        max_overlap = -1
        index_max_overlap_bbox = -1

        for gt_idx, gt_bbox in enumerate(gt_detections_on_image):
            overlap = intersection_over_union(bbox, gt_bbox)
            if overlap > max_overlap:
                max_overlap = overlap
                index_max_overlap_bbox = indices_detections_on_image[gt_idx]

        if max_overlap >= 0.3:
            if gt_exists_detection[index_max_overlap_bbox] == 0:
                true_positive[detection_idx] = 1
                gt_exists_detection[index_max_overlap_bbox] = 1
            else:
                false_positive[detection_idx] = 1
        else:
            false_positive[detection_idx] = 1

    cum_false_positive = np.cumsum(false_positive)
    cum_true_positive = np.cumsum(true_positive)

    rec = cum_true_positive / num_gt_detections
    prec = cum_true_positive / (cum_true_positive + cum_false_positive)
    
    # Avoid division by zero
    prec = np.nan_to_num(prec)
    rec = np.nan_to_num(rec)

    average_precision = compute_average_precision(rec, prec)
    
    # Plotting
    plt.figure()
    plt.plot(rec, prec, '-')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{title}: AP {average_precision:.3f}')
    plt.grid(True)
    plt.savefig(f'bonus_eval_{title.replace(" ", "_")}.png')
    print(f"[RESULT] {title} Average Precision: {average_precision:.4f}")
    # plt.show() # Uncomment if you want pop-ups

def evaluate_results_task1(solution_path, ground_truth_path):
    print(f"\n--- Evaluating Bonus Task 1 (Detection) ---")
    print(f"Loading from: {solution_path}")
    
    try:
        detections = np.load(os.path.join(solution_path, "detections_all_faces.npy"), allow_pickle=True, encoding='latin1')
        scores = np.load(os.path.join(solution_path, "scores_all_faces.npy"), allow_pickle=True, encoding='latin1')
        file_names = np.load(os.path.join(solution_path, "file_names_all_faces.npy"), allow_pickle=True, encoding='latin1')
    except FileNotFoundError as e:
        print(f"Error: Could not find Task 1 files. {e}")
        return

    eval_detections(detections, scores, file_names, ground_truth_path, title="Bonus Task 1 (All Faces)")

def evaluate_results_task2(solution_path, ground_truth_path, character):
    print(f"\n--- Evaluating Bonus Task 2 ({character}) ---")
    print(f"Loading from: {solution_path}")

    try:
        detections = np.load(os.path.join(solution_path, f"detections_{character}.npy"), allow_pickle=True, encoding='latin1')
        scores = np.load(os.path.join(solution_path, f"scores_{character}.npy"), allow_pickle=True, encoding='latin1')
        file_names = np.load(os.path.join(solution_path, f"file_names_{character}.npy"), allow_pickle=True, encoding='latin1')
    except FileNotFoundError:
        print(f"Warning: No detections found for {character} (File missing). Score: 0.0")
        return

    if len(detections) == 0:
        print(f"Warning: Detections array is empty for {character}.")
        return

    eval_detections(detections, scores, file_names, ground_truth_path, title=f"Bonus Task 2 ({character})")

# --- MAIN EXECUTION ---
# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. SETUP PATHS
    # We use os.path.abspath to make sure Python finds the folders regardless of where you run it from
    
    # Assuming you are running from: C:\Users\adeha\Desktop\CAVA\Teme\Tema2\evaluare\cod_evaluare
    
    # Go UP two levels to reach "Tema2", then into "validare"
    ground_truth_path_root = "../../validare/" 
    
    # Go UP one level to reach "evaluare", then into "fisiere_solutie"
    solution_path_root = "../fisiere_solutie/342_Circiumaru_Adelin/"

    print(f"[INFO] Looking for Ground Truth at: {os.path.abspath(ground_truth_path_root)}")
    print(f"[INFO] Looking for Solution at: {os.path.abspath(solution_path_root)}")

    # Check if paths exist before crashing
    if not os.path.exists(ground_truth_path_root):
        print(f"[ERROR] Still cannot find GT path: {os.path.abspath(ground_truth_path_root)}")
        print("Check if your 'validare' folder is actually in 'Tema2/validare'")
        exit()

    # --- BONUS TASK 1 ---
    # Looks inside 'bonus/task1'
    bonus_t1_path = os.path.join(solution_path_root, "bonus", "task1")
    gt_t1_path = os.path.join(ground_truth_path_root, "task1_gt_validare.txt")
    evaluate_results_task1(bonus_t1_path, gt_t1_path)

    # --- BONUS TASK 2 ---
    # Looks inside 'bonus/task2'
    bonus_t2_path = os.path.join(solution_path_root, "bonus", "task2")
    
    characters = ["fred", "velma", "daphne", "shaggy"]
    
    for char in characters:
        # Note: Some GT files might be named "task2_fred_gt_validare.txt" 
        # Check your folder to ensure this naming is correct!
        gt_path = os.path.join(ground_truth_path_root, f"task2_{char}_gt_validare.txt")
        
        if os.path.exists(gt_path):
            evaluate_results_task2(bonus_t2_path, gt_path, char)
        else:
            print(f"[WARNING] GT file not found: {gt_path}")