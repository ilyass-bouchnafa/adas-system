# ========================================
# Install Dependencies
# ========================================
"""
Install required packages for YOLO object detection, lane detection,
OpenCV for video processing, and tracking algorithms.
"""
# pip install ultralytics opencv-python filterpy lap


# ========================================
# Import Libraries
# ========================================
"""
Import necessary libraries:
- ultralytics: YOLO models for object and lane detection
- cv2: OpenCV for video processing and computer vision
- numpy: Numerical operations
- collections.deque: Efficient buffer for smoothing operations
"""
from ultralytics import YOLO
import cv2
import numpy as np
from collections import deque


# ========================================
# Load Models and Video
# ========================================
"""
Initialize YOLO models:
- yolo_obj: General object detection (cars, trucks, pedestrians, etc.)
- lane_model: Custom model for lane line detection (dashed/solid classification)

Load video and extract basic properties (FPS, dimensions).
"""
# Object detection model
yolo_obj = YOLO("yolov8s.pt")

# Lane detection model (trained for dashed/solid line classification)
lane_model = YOLO("/kaggle/input/lane-detection/pytorch/default/1/best.pt")

# Video configuration
video_path = "/kaggle/input/video7/rain.mp4"
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
dt = 1 / fps

# Read first frame to get video dimensions
ret, first_frame = cap.read()
if not ret:
    raise ValueError("Unable to read video")
H, W = first_frame.shape[:2]
cap.release()

print(f"Video dimensions: {W}x{H}")
print(f"FPS: {fps}")


# ========================================
# Perspective Transformation Setup
# ========================================
"""
Configure Bird's Eye View (BEV) transformation for accurate distance estimation.

The perspective transformation converts the camera view to a top-down view,
enabling real-world distance measurements in meters.

Source points: Trapezoidal region in the original frame
Destination points: Rectangular region representing 40 meters in BEV
"""
# Define source points in original frame (trapezoidal region)
src_points = np.float32([
    [W * 0.40, H * 0.55],  # Top-left (horizon)
    [W * 0.60, H * 0.55],  # Top-right (horizon)
    [W * 0.95, H * 0.90],  # Bottom-right
    [W * 0.05, H * 0.90]   # Bottom-left
])

# Define destination points in BEV (rectangular region)
dst_points = np.float32([
    [200, 0],    # 0 meters
    [400, 0],
    [400, 800],  # 40 meters
    [200, 800]
])

# Compute perspective transformation matrix
perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)

# Calibration: 800 pixels = 40 meters → ~20 pixels per meter
PIXELS_PER_METER = 800 / 40

print(f"Perspective calibration: {PIXELS_PER_METER:.1f} pixels per meter")


# ========================================
# Distance Estimation Functions
# ========================================
"""
Distance estimation using two complementary methods:

1. Perspective-based: Uses BEV transformation (accurate for far objects)
2. Bbox-based: Uses object height in pixels (accurate for near objects)
3. Hybrid: Combines both methods based on object size

Distance smoothing reduces estimation noise using a moving average.
"""

def estimate_distance_perspective(cx, cy, matrix):
    """
    Estimate distance using perspective transformation.
    
    Args:
        cx, cy: Object center coordinates in image frame
        matrix: Perspective transformation matrix
    
    Returns:
        Distance in meters (minimum 0.1m to avoid division errors)
    """
    point = np.array([[[cx, cy]]], dtype=np.float32)
    bev_point = cv2.perspectiveTransform(point, matrix)[0][0]
    bev_y = bev_point[1]
    distance_m = (800 - bev_y) / PIXELS_PER_METER
    return max(0.1, distance_m)


def estimate_distance_hybrid(bbox_height, cx, y2, H, matrix):
    """
    Hybrid distance estimation combining bbox and perspective methods.
    
    - Near objects (bbox_height > 120): Use bbox-based estimation
    - Far objects: Use perspective transformation
    
    Args:
        bbox_height: Height of bounding box in pixels
        cx: Center x-coordinate
        y2: Bottom y-coordinate of bbox
        H: Frame height
        matrix: Perspective transformation matrix
    
    Returns:
        Estimated distance in meters
    """
    # Near objects: bbox-based estimation (empirical formula)
    if bbox_height > 120:
        return 1200 / bbox_height
    # Far objects: perspective-based estimation
    else:
        return estimate_distance_perspective(cx, y2, matrix)


# Distance smoothing buffer (stores recent measurements per object)
distance_buffer = {}

def smooth_distance(obj_id, dist, window=5):
    """
    Smooth distance estimation using moving average.
    
    Args:
        obj_id: Unique object identifier
        dist: Current distance measurement
        window: Number of frames for averaging
    
    Returns:
        Smoothed distance value
    """
    if obj_id not in distance_buffer:
        distance_buffer[obj_id] = deque(maxlen=window)
    distance_buffer[obj_id].append(dist)
    return sum(distance_buffer[obj_id]) / len(distance_buffer[obj_id])


# ========================================
# Speed Estimation
# ========================================
"""
Estimate relative speed of detected objects based on distance changes.

Speed = (previous_distance - current_distance) × FPS
Positive speed indicates approaching vehicle.
"""
prev_distances = {}

def estimate_speed(obj_id, distance, fps):
    """
    Calculate relative speed of object.
    
    Args:
        obj_id: Unique object identifier
        distance: Current distance in meters
        fps: Video frame rate
    
    Returns:
        Relative speed in m/s (positive = approaching)
    """
    if obj_id in prev_distances:
        speed = (prev_distances[obj_id] - distance) * fps
    else:
        speed = 0
    prev_distances[obj_id] = distance
    return speed


# ========================================
# Object Position Classification
# ========================================
"""
Classify lateral position of detected objects relative to ego vehicle.

Two classification levels:
1. Basic: LEFT, FRONT, RIGHT
2. Detailed: FAR_LEFT, LEFT, CENTER, RIGHT, FAR_RIGHT (for lane analysis)
"""

def get_position(cx, width):
    """
    Determine basic lateral position of object.
    
    Args:
        cx: Center x-coordinate of object
        width: Frame width
    
    Returns:
        Position string: "LEFT", "FRONT", or "RIGHT"
    """
    if cx < width * 0.35:
        return "LEFT"
    elif cx > width * 0.65:
        return "RIGHT"
    else:
        return "FRONT"


def get_detailed_position(cx, width):
    """
    Determine detailed lateral position for lane analysis.
    
    Args:
        cx: Center x-coordinate of object
        width: Frame width
    
    Returns:
        Position string: "FAR_LEFT", "LEFT", "CENTER", "RIGHT", or "FAR_RIGHT"
    """
    if cx < width * 0.25:
        return "FAR_LEFT"
    elif cx < width * 0.40:
        return "LEFT"
    elif cx < width * 0.60:
        return "CENTER"
    elif cx < width * 0.75:
        return "RIGHT"
    else:
        return "FAR_RIGHT"


# ========================================
# Lane Detection and Classification
# ========================================
"""
Detect and classify lane markings:
- Types: "solid" (no crossing) vs "dashed" (crossing allowed)
- Positions: LEFT, CENTER, RIGHT

This information is crucial for ADAS decisions on lane changes and overtaking.
"""

def detect_lanes(frame):
    """
    Detect lane markings in frame using trained YOLO model.
    
    Args:
        frame: Input video frame
    
    Returns:
        List of detected lanes with type, bbox, and center position
    """
    res = lane_model(frame, conf=0.4)[0]
    lanes = []
    for box in res.boxes:
        cls_id = int(box.cls.item())
        cls = lane_model.names[cls_id]  # "dashed" or "solid"
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        lanes.append({
            "type": cls,
            "bbox": (x1, y1, x2, y2),
            "cx": cx
        })
    return lanes


def classify_lane_position(cx, width):
    """
    Classify lane marking position (LEFT/CENTER/RIGHT).
    
    Args:
        cx: Center x-coordinate of lane
        width: Frame width
    
    Returns:
        Lane position: "LEFT", "CENTER", or "RIGHT"
    """
    if cx < width * 0.35:
        return "LEFT"
    elif cx > width * 0.65:
        return "RIGHT"
    else:
        return "CENTER"


def get_center_lane_type(lanes, frame_width):
    """
    Identify the type of center lane marking.
    
    Prioritizes "solid" over "dashed" if multiple center lanes detected.
    
    Args:
        lanes: List of detected lanes
        frame_width: Frame width
    
    Returns:
        Lane type: "solid", "dashed", or "unknown"
    """
    center_lanes = [lane for lane in lanes 
                    if classify_lane_position(lane["cx"], frame_width) == "CENTER"]
    if not center_lanes:
        return "unknown"
    # Prioritize "solid" (more restrictive)
    if any(lane["type"] == "solid" for lane in center_lanes):
        return "solid"
    return "dashed"


def get_side_lane_types(lanes, frame_width):
    """
    Identify types of left and right lane markings.
    
    Args:
        lanes: List of detected lanes
        frame_width: Frame width
    
    Returns:
        Tuple: (left_lane_type, right_lane_type)
    """
    left_lane_type = "unknown"
    right_lane_type = "unknown"
    
    left_lanes = [lane for lane in lanes 
                  if classify_lane_position(lane["cx"], frame_width) == "LEFT"]
    right_lanes = [lane for lane in lanes 
                   if classify_lane_position(lane["cx"], frame_width) == "RIGHT"]
    
    if left_lanes:
        # If any solid line detected, classify as solid
        left_lane_type = "solid" if any(l["type"] == "solid" for l in left_lanes) else "dashed"
    
    if right_lanes:
        right_lane_type = "solid" if any(l["type"] == "solid" for l in right_lanes) else "dashed"
    
    return left_lane_type, right_lane_type


# ========================================
# Lane Departure Detection
# ========================================
"""
Detect unintended lane departures.

Alerts when ego vehicle approaches solid lane markings on either side.
Thresholds: <15% (left) or >85% (right) of frame width.
"""

def estimate_lateral_distance(cx_obj, frame_width):
    """
    Calculate normalized lateral distance from center.
    
    Args:
        cx_obj: Object x-coordinate
        frame_width: Frame width
    
    Returns:
        Normalized distance (0-1)
    """
    center_x = frame_width / 2
    return abs(cx_obj - center_x) / (frame_width / 2)


def detect_lane_departure(lanes, frame_width, ego_cx=None):
    """
    Detect lane departure events.
    
    Checks if ego vehicle is too close to solid lane markings.
    
    Args:
        lanes: List of detected lanes
        frame_width: Frame width
        ego_cx: Ego vehicle x-position (default: center)
    
    Returns:
        Warning message string (empty if no departure)
    """
    if ego_cx is None:
        ego_cx = frame_width / 2  # Default center position
    
    left_type, right_type = get_side_lane_types(lanes, frame_width)
    
    # Departure thresholds
    LEFT_THRESHOLD = 0.15
    RIGHT_THRESHOLD = 0.85
    
    departure_msg = ""
    ego_normalized = ego_cx / frame_width
    
    # Left departure
    if ego_normalized < LEFT_THRESHOLD and left_type == "solid":
        departure_msg += "LANE DEPARTURE LEFT! "
    
    # Right departure
    if ego_normalized > RIGHT_THRESHOLD and right_type == "solid":
        departure_msg += "LANE DEPARTURE RIGHT!"
    
    return departure_msg.strip()


# ========================================
# Adjacent Lane Vehicle Detection
# ========================================
"""
Monitor adjacent lanes for vehicles.

Critical for safe lane change decisions - checks for vehicles
within 20 meters in left and right lanes.
"""

def check_vehicles_in_adjacent_lanes(detected_objects, frame_width):
    """
    Check for vehicles in adjacent lanes.
    
    Args:
        detected_objects: List of detected objects with positions
        frame_width: Frame width
    
    Returns:
        Tuple: (left_clear, right_clear, left_vehicles, right_vehicles)
    """
    left_vehicles = []
    right_vehicles = []
    
    for obj in detected_objects:
        cx = obj['cx']
        distance = obj['distance']
        position = get_detailed_position(cx, frame_width)
        
        # Vehicles in left lane (within 20m)
        if position in ["LEFT", "FAR_LEFT"] and distance < 20:
            left_vehicles.append(obj)
        
        # Vehicles in right lane (within 20m)
        if position in ["RIGHT", "FAR_RIGHT"] and distance < 20:
            right_vehicles.append(obj)
    
    # Lane is clear if no nearby vehicles
    left_clear = len(left_vehicles) == 0
    right_clear = len(right_vehicles) == 0
    
    return left_clear, right_clear, left_vehicles, right_vehicles


# ========================================
# Lane Change Decision Logic
# ========================================
"""
Intelligent lane change decision system.

Considers two critical factors:
1. Lane marking type (solid = forbidden, dashed = allowed)
2. Vehicle presence in target lane

Returns detailed status for both left and right lane changes.
"""

def lane_change_decision(left_type, right_type, detected_objects, frame_width):
    """
    Decide if lane changes are safe and legal.
    
    Args:
        left_type: Left lane marking type
        right_type: Right lane marking type
        detected_objects: List of detected objects
        frame_width: Frame width
    
    Returns:
        Tuple: (left_allowed, right_allowed, left_msg, right_msg)
    """
    left_clear, right_clear, left_vehicles, right_vehicles = \
        check_vehicles_in_adjacent_lanes(detected_objects, frame_width)
    
    # Left lane change analysis
    if left_type == "solid":
        left_allowed = False
        left_msg = "LEFT CHANGE FORBIDDEN (SOLID LINE)"
    elif not left_clear:
        left_allowed = False
        left_msg = f"LEFT BLOCKED ({len(left_vehicles)} vehicle(s))"
    else:
        left_allowed = True
        left_msg = "LEFT CHANGE ALLOWED"
    
    # Right lane change analysis
    if right_type == "solid":
        right_allowed = False
        right_msg = "RIGHT CHANGE FORBIDDEN (SOLID LINE)"
    elif not right_clear:
        right_allowed = False
        right_msg = f"RIGHT BLOCKED ({len(right_vehicles)} vehicle(s))"
    else:
        right_allowed = True
        right_msg = "RIGHT CHANGE ALLOWED"
    
    return left_allowed, right_allowed, left_msg, right_msg


# ========================================
# Overtaking Decision Logic
# ========================================
"""
Intelligent overtaking decision system.

Checks multiple conditions:
1. Center lane type (solid = forbidden)
2. Front vehicle distance (must be 15-50m)
3. Left lane clearance (no vehicles within 20m)

Only recommends overtaking when all conditions are met.
"""

def overtaking_decision(center_lane_type, front_vehicle_distance, detected_objects, frame_width):
    """
    Decide if overtaking is safe and legal.
    
    Args:
        center_lane_type: Type of center lane marking
        front_vehicle_distance: Distance to vehicle ahead
        detected_objects: List of detected objects
        frame_width: Frame width
    
    Returns:
        Tuple: (overtake_allowed, status_message)
    """
    # Solid center line = no overtaking
    if center_lane_type == "solid":
        return False, "OVERTAKING FORBIDDEN (SOLID LINE)"
    
    # No vehicle ahead
    if front_vehicle_distance > 50:
        return False, "NO FRONT VEHICLE"
    
    # Vehicle too close
    if front_vehicle_distance < 15:
        return False, f"TOO CLOSE ({front_vehicle_distance:.1f}m)"
    
    # Check left lane clearance
    left_clear, _, left_vehicles, _ = check_vehicles_in_adjacent_lanes(detected_objects, frame_width)
    
    if not left_clear:
        return False, f"LEFT LANE BLOCKED ({len(left_vehicles)} vehicle(s))"
    
    # All conditions met
    return True, f"OVERTAKING ALLOWED ({front_vehicle_distance:.1f}m clear)"


# ========================================
# Video Processing Pipeline
# ========================================
"""
Main video processing pipeline:

1. Initialize video writer
2. Run YOLO tracking on input video
3. For each frame:
   - Detect lane markings
   - Detect and track objects
   - Calculate distances and speeds
   - Make ADAS decisions
   - Render visualizations
4. Save output video

Processing includes:
- Lane detection with solid/dashed classification
- Multi-object tracking with unique IDs
- Distance/speed estimation
- Lane departure warnings
- Lane change recommendations
- Overtaking safety analysis
"""

# Initialize output video writer
out = cv2.VideoWriter(
    "output_adas.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (W, H)
)

# Run YOLO tracking on video stream
model = yolo_obj
results = model.track(
    source=video_path,
    conf=0.25,
    imgsz=960,
    tracker="bytetrack.yaml",
    persist=True,
    stream=True
)

# Process each frame
for result in results:
    frame = result.orig_img.copy()
    
    # ===== LANE DETECTION =====
    lanes = detect_lanes(frame)
    center_lane_type = get_center_lane_type(lanes, W)
    left_lane_type, right_lane_type = get_side_lane_types(lanes, W)
    
    # Store all detected objects for analysis
    detected_objects = []
    front_vehicle_distance = float("inf")
    
    # ===== VISUALIZE LANE MARKINGS =====
    # Draw lanes with transparency overlay
    overlay = frame.copy()
    for lane in lanes:
        x1, y1, x2, y2 = lane["bbox"]
        
        # Color coding: Solid = cyan, Dashed = dark blue
        if lane["type"] == "solid":
            color = (255, 255, 0)  # Cyan for solid
            alpha = 0.3
        else:
            color = (200, 0, 0)  # Dark blue for dashed
            alpha = 0.4
        
        # Draw filled rectangle with transparency
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        
        # Draw border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Add label
        pos = classify_lane_position(lane["cx"], W)
        label = f"{lane['type']} {pos}"
        
        cv2.putText(frame, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Apply transparency
    frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
    
    # ===== OBJECT DETECTION & TRACKING =====
    if result.boxes is not None:
        for box in result.boxes:
            if box.id is None:
                continue
            
            obj_id = int(box.id.item())
            cls_id = int(box.cls.item())
            cls_name = model.names[cls_id]
            
            # Filter relevant object classes
            if cls_name not in ["car", "truck", "bus", "person", "bicycle", "motorcycle"]:
                continue
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            bbox_h = y2 - y1
            
            # ===== DISTANCE & SPEED ESTIMATION =====
            raw_distance = estimate_distance_hybrid(bbox_h, cx, y2, H, perspective_matrix)
            distance = smooth_distance(obj_id, raw_distance)
            speed = estimate_speed(obj_id, distance, fps)
            position = get_position(cx, W)
            detailed_pos = get_detailed_position(cx, W)
            
            # Store object data
            detected_objects.append({
                'id': obj_id,
                'class': cls_name,
                'cx': cx,
                'distance': distance,
                'speed': speed,
                'position': position,
                'detailed_position': detailed_pos,
                'bbox': (x1, y1, x2, y2)
            })
            
            # Update front vehicle distance
            if position == "FRONT":
                front_vehicle_distance = min(front_vehicle_distance, distance)
            
            # ===== DETERMINE SAFETY STATUS =====
            if distance < 8 and speed > 0:
                status = "DANGER"
                color = (0, 0, 255)  # Red
                thickness = 3
            elif distance < 15:
                status = "WARNING"
                color = (0, 255, 255)  # Yellow
                thickness = 2
            else:
                status = "SAFE"
                color = (0, 255, 0)  # Green
                thickness = 2
            
            # ===== DRAW BOUNDING BOX & INFO =====
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Semi-transparent background for text
            overlay_obj = frame.copy()
            cv2.rectangle(overlay_obj, (x1, y1 - 40), (x2, y1), color, -1)
            frame = cv2.addWeighted(overlay_obj, 0.4, frame, 0.6, 0)
            
            # Object label (class + ID)
            label = f"{cls_name.upper()} ID:{obj_id}"
            cv2.putText(frame, label, (x1 + 5, y1 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Distance and position
            label2 = f"{distance:.1f}m | {detailed_pos}"
            cv2.putText(frame, label2, (x1 + 5, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    
    # ===== ADAS DECISION MAKING =====
    
    # 1. Lane departure detection
    departure_msg = detect_lane_departure(lanes, W)
    
    # 2. Lane change safety analysis
    left_change_ok, right_change_ok, left_msg, right_msg = \
        lane_change_decision(left_lane_type, right_lane_type, detected_objects, W)
    
    # 3. Overtaking feasibility
    overtake_ok, overtake_msg = \
        overtaking_decision(center_lane_type, front_vehicle_distance, detected_objects, W)
    
    # ===== DRAW HUD (HEADS-UP DISPLAY) =====
    hud_height = 150
    
    # Semi-transparent background
    hud_overlay = frame.copy()
    cv2.rectangle(hud_overlay, (0, 0), (W, hud_height), (20, 20, 20), -1)
    frame = cv2.addWeighted(hud_overlay, 0.65, frame, 0.35, 0)
    
    # Border line
    cv2.line(frame, (0, hud_height), (W, hud_height), (80, 80, 80), 2)
    
    y_offset = 28
    
    # Display center lane type
    if center_lane_type == "solid":
        lane_color = (100, 255, 255)  # Yellow
        lane_text = "CENTER LINE: SOLID"
    elif center_lane_type == "dashed":
        lane_color = (255, 200, 100)  # Orange
        lane_text = "CENTER LINE: DASHED"
    else:
        lane_color = (150, 150, 150)  # Gray
        lane_text = "CENTER LINE: UNKNOWN"
    
    cv2.putText(frame, lane_text, (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, lane_color, 2, cv2.LINE_AA)
    
    # Display overtaking decision
    y_offset += 32
    overtake_color = (80, 255, 80) if overtake_ok else (80, 80, 255)
    cv2.putText(frame, overtake_msg, (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, overtake_color, 2, cv2.LINE_AA)
    
    # Display lane departure warning
    y_offset += 32
    if departure_msg:
        cv2.putText(frame, departure_msg, (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "NO LANE DEPARTURE", (15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 80), 2, cv2.LINE_AA)
    
    # Display lane change recommendations (side by side)
    y_offset += 32
    
    # Left change
    left_color = (80, 255, 80) if left_change_ok else (80, 80, 255)
    cv2.putText(frame, left_msg, (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, left_color, 1, cv2.LINE_AA)
    
    # Right change
    right_color = (80, 255, 80) if right_change_ok else (80, 80, 255)
    cv2.putText(frame, right_msg, (W // 2 + 20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, right_color, 1, cv2.LINE_AA)
    
    # Display side lane types (subtle, bottom right)
    side_text = f"L:{left_lane_type.upper()} | R:{right_lane_type.upper()}"
    cv2.putText(frame, side_text, (W - 300, hud_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    
    # Write processed frame to output video
    out.write(frame)

# ===== CLEANUP =====
out.release()
print("✅ ADAS video processed successfully → output_adas.mp4")