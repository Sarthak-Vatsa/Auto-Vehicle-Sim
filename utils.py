# utils.py
import cv2
import numpy as np

def create_lane_mask(lane_points_data, image_shape=(720, 1280)):
    """Creates a binary mask image from a list of lane points."""
    mask = np.zeros(image_shape, dtype=np.uint8)
    for lane_points in lane_points_data['lanes']:
        points = []
        for x, y in zip(lane_points, lane_points_data['h_samples']):
            if x >= 0: # A value of -2 indicates the point is not visible
                points.append([x, y])
        if len(points) > 1:
            points = np.array([points], dtype=np.int32)
            # Draw the lane line on the mask
            cv2.polylines(mask, points, isClosed=False, color=255, thickness=10)
    return mask

def data_generator(image_paths, annotations, batch_size, target_size=(512, 256)):
    """Yields batches of images and masks for training."""
    while True:
        # Shuffle data at the beginning of each epoch
        indices = np.arange(len(image_paths))
        np.random.shuffle(indices)

        for i in range(0, len(image_paths), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            batch_images = []
            batch_masks = []
            
            for idx in batch_indices:
                path = image_paths[idx]
                ann = annotations[idx]

                # Load and resize image
                img = cv2.imread(path)
                img = cv2.resize(img, target_size)
                
                # Create and resize mask
                mask = create_lane_mask(ann)
                mask = cv2.resize(mask, target_size)
                
                batch_images.append(img / 255.0) # Normalize image
                # Normalize mask and add channel dimension
                batch_masks.append(np.expand_dims(mask, axis=-1) / 255.0) 
                
            yield np.array(batch_images), np.array(batch_masks)