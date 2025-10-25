# main_demo.py
import carla
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from path_planner import AStarPathPlanner # Assumes path_planner.py is in the same folder

# --- HELPER FUNCTION: TRAFFIC LIGHT COLOR DETECTION ---
def get_traffic_light_color(image, box):
    """Analyzes pixels within a bounding box to determine traffic light color."""
    x1, y1, x2, y2 = map(int, box)
    traffic_light_img = image[y1:y2, x1:x2]
    
    if traffic_light_img.size == 0:
        return 'unknown'
        
    hsv = cv2.cvtColor(traffic_light_img, cv2.COLOR_BGR2HSV)
    
    # Define HSV ranges for red and green
    lower_red1, upper_red1 = np.array([0, 120, 70]), np.array([10, 255, 255])
    lower_red2, upper_red2 = np.array([170, 120, 70]), np.array([180, 255, 255])
    lower_green = np.array([40, 100, 100])
    upper_green = np.array([80, 255, 255])
    
    red_mask = cv2.bitwise_or(cv2.inRange(hsv, lower_red1, upper_red1), cv2.inRange(hsv, lower_red2, upper_red2))
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    red_pixels = cv2.countNonZero(red_mask)
    green_pixels = cv2.countNonZero(green_mask)
    
    # Add a threshold to avoid noise
    if red_pixels > green_pixels and red_pixels > 20:
        return 'red'
    elif green_pixels > red_pixels and green_pixels > 20:
        return 'green'
        
    return 'unknown'

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()

blueprint_library = world.get_blueprint_library()
vehicle_bp = blueprint_library.filter('model3')[0]
spawn_point = world.get_map().get_spawn_points()[0]
vehicle = world.spawn_actor(vehicle_bp, spawn_point)

camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '640')
camera_bp.set_attribute('image_size_y', '480')
camera_bp.set_attribute('fov', '110')

camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

# --- CONFIGURATION ---
LANE_MODEL_PATH = './trained_models/lane_detector.h5'
VIDEO_SOURCE = 'test_video.mp4'
LANE_IMG_HEIGHT, LANE_IMG_WIDTH = 256, 512
GRID_WIDTH, GRID_HEIGHT = 64, 36 # Path planning grid size

# --- INITIALIZATION ---
print("Loading models...")
object_detector = YOLO('yolov8n.pt') 
lane_detector = tf.keras.models.load_model(LANE_MODEL_PATH)
path_planner = AStarPathPlanner(GRID_WIDTH, GRID_HEIGHT)
print("Models loaded successfully.")

#cap = cv2.VideoCapture(VIDEO_SOURCE)
# Initialize models
object_detector = YOLO('yolov8n.pt')
lane_detector = tf.keras.models.load_model('./trained_models/lane_detector.h5')
path_planner = AStarPathPlanner(64, 36)

def process_image(image):
    # Convert raw CARLA image → numpy array
    frame = np.frombuffer(image.raw_data, dtype=np.uint8)
    frame = frame.reshape((image.height, image.width, 4))[:, :, :3]  # BGR

    # --- Object Detection ---
    yolo_results = object_detector(frame, verbose=False)

    # --- Lane Detection ---
    lane_img = cv2.resize(frame, (512, 256))
    lane_img_norm = np.expand_dims(lane_img / 255.0, axis=0)
    predicted_mask = lane_detector.predict(lane_img_norm)[0]

    # --- Path Planning ---
    path = path_planner.plan(predicted_mask)

    # --- Decision Making (placeholder) ---
    control = carla.VehicleControl(throttle=0.4, steer=0.0)
    vehicle.apply_control(control)

camera.listen(lambda image: process_image(image))
if not cap.isOpened():
    print(f"Error: Could not open video source {VIDEO_SOURCE}")
    exit()

car_state = "DRIVING"

# --- MAIN LOOP ---
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("End of video.")
        break

    original_height, original_width = frame.shape[:2]
    
    # --- 1. PERCEPTION MODULE ---
    # Object Detection
    yolo_results = object_detector(frame, verbose=False)
    
    # Lane Detection
    lane_img = cv2.resize(frame, (LANE_IMG_WIDTH, LANE_IMG_HEIGHT))
    lane_img_norm = np.expand_dims(lane_img / 255.0, axis=0)
    predicted_mask = lane_detector.predict(lane_img_norm, verbose=0)[0]
    predicted_mask = (predicted_mask * 255).astype(np.uint8)
    predicted_mask_resized = cv2.resize(predicted_mask, (original_width, original_height))

    # --- 2. PATH PLANNING MODULE ---
    cost_grid = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=np.uint8)
    lane_mask_for_grid = cv2.resize(predicted_mask_resized, (GRID_WIDTH, GRID_HEIGHT))
    cost_grid[lane_mask_for_grid < 128] = 1 # Non-drivable areas are obstacles

    for r in yolo_results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            grid_x1 = int(x1 / original_width * GRID_WIDTH)
            grid_y1 = int(y1 / original_height * GRID_HEIGHT)
            grid_x2 = int(x2 / original_width * GRID_WIDTH)
            grid_y2 = int(y2 / original_height * GRID_HEIGHT)
            cost_grid[grid_y1:grid_y2, grid_x1:grid_x2] = 1 # Detected objects are obstacles

    start_node = (GRID_WIDTH // 2, GRID_HEIGHT - 1)
    goal_node = (GRID_WIDTH // 2, 0)
    path = path_planner.plan_path(cost_grid, start_node, goal_node)

    # --- 3. DECISION-MAKING MODULE ---
    is_red_light_detected = False
    class_names = object_detector.names
    for r in yolo_results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            if class_names[class_id] == 'traffic light':
                color = get_traffic_light_color(frame, box.xyxy[0])
                if color == 'red':
                    is_red_light_detected = True
                    break
        if is_red_light_detected:
            break
            
    # State Machine Logic
    if is_red_light_detected:
        car_state = "STOPPED"
    elif not is_red_light_detected and car_state == "STOPPED":
        car_state = "DRIVING"

    # --- 4. VISUALIZATION MODULE ---
    # Start with the YOLO annotated frame
    final_frame = yolo_results[0].plot()

    # Create and add the lane overlay
    lane_overlay = np.zeros_like(final_frame)
    lane_overlay[predicted_mask_resized > 128] = (0, 255, 0)
    final_frame = cv2.addWeighted(final_frame, 1, lane_overlay, 0.4, 0)

    # Draw the planned path
    if path:
        for i in range(len(path) - 1):
            p1 = (int(path[i][0] * original_width / GRID_WIDTH), int(path[i][1] * original_height / GRID_HEIGHT))
            p2 = (int(path[i+1][0] * original_width / GRID_WIDTH), int(path[i+1][1] * original_height / GRID_HEIGHT))
            cv2.line(final_frame, p1, p2, (255, 0, 0), 3) # Blue line for path

    # Display the vehicle status
    state_color = (0, 0, 255) if car_state == "STOPPED" else (0, 255, 0)
    cv2.putText(final_frame, f"STATUS: {car_state}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 5)
    cv2.putText(final_frame, f"STATUS: {car_state}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, state_color, 3)

    cv2.imshow("Autonomous Driving Demo", final_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()