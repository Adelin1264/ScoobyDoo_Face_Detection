import numpy as np

def non_maximum_suppression(boxes, scores, iou_threshold=0.3):
    """
    Standard NMS algorithm.
    boxes: np.array [[x1, y1, x2, y2], ...]
    scores: np.array [score1, score2, ...]
    """
    if len(boxes) == 0:
        return []

    # Initialize the list of picked indexes
    pick = []

    # Coordinates
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # Compute area of overlap
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    
    # Sort by score (high to low)
    idxs = np.argsort(scores)[::-1]

    while len(idxs) > 0:
        # Pick the highest scoring box
        last = len(idxs) - 1
        i = idxs[0]
        pick.append(i)

        # Find the intersection with the rest
        xx1 = np.maximum(x1[i], x1[idxs[1:]])
        yy1 = np.maximum(y1[i], y1[idxs[1:]])
        xx2 = np.minimum(x2[i], x2[idxs[1:]])
        yy2 = np.minimum(y2[i], y2[idxs[1:]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        # Compute IoU
        overlap = (w * h) / area[idxs[1:]]

        # Delete indexes that have high overlap (IoU > threshold)
        idxs = np.delete(idxs, np.concatenate(([0], np.where(overlap > iou_threshold)[0] + 1)))

    return pick