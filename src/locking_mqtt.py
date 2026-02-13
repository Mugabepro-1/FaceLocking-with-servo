import cv2
import numpy as np
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import paho.mqtt.client as mqtt

try:
    import mediapipe as mp
except ImportError:
    mp = None

from .recognize import FaceDBMatcher, ArcFaceEmbedderONNX, HaarFaceMesh5pt, load_db_npz, align_face_5pt

@dataclass
class ActionRecord:
    timestamp: float
    action_type: str
    description: str

class FaceLockingMQTT:
    def __init__(self, db_path: Path, team_id: str, broker: str, model_path: str = "models/arcface.onnx"):
        self.db_path = db_path
        self.team_id = team_id
        self.broker = broker
        self.matcher = FaceDBMatcher(load_db_npz(db_path), dist_thresh=0.35)
        self.embedder = ArcFaceEmbedderONNX(model_path=model_path)
        self.detector = HaarFaceMesh5pt()
        
        # Locking state
        self.selected_name: Optional[str] = None
        self.is_locked = False
        self.last_seen_time = 0
        self.lock_timeout = 3.0 # seconds
        
        # Tracking Stability
        self.smooth_box: Optional[np.ndarray] = None # [x1, y1, x2, y2]
        self.prev_centroid: Optional[np.ndarray] = None
        self.ema_alpha = 0.5 # Smoothing for box
        
        # MQTT
        self.mqtt_client = mqtt.Client()
        self.topic_movement = f"vision/{team_id}/movement"
        self.topic_heartbeat = f"vision/{team_id}/heartbeat"
        self.last_heartbeat = 0
        self.current_state = "NO_FACE"
        
        # Landmarks indices for EAR/MAR
        self.L_EYE = [33, 160, 158, 133, 153, 144]
        self.R_EYE = [362, 385, 387, 263, 373, 380]
        self.MOUTH = [61, 291, 0, 17]

    def connect_mqtt(self):
        try:
            self.mqtt_client.connect(self.broker, 1883, 60)
            self.mqtt_client.loop_start()
            print(f"Connected to MQTT broker at {self.broker}")
        except Exception as e:
            print(f"Failed to connect to MQTT: {e}")

    def publish_movement(self, status: str, confidence: float):
        if status != self.current_state:
            self.current_state = status
            payload = {
                "status": status,
                "confidence": round(float(confidence), 2),
                "timestamp": int(time.time())
            }
            self.mqtt_client.publish(self.topic_movement, json.dumps(payload))
            print(f"Published movement: {status}")

    def publish_heartbeat(self):
        now = time.time()
        if now - self.last_heartbeat > 5: # Every 5 seconds
            payload = {
                "node": "pc",
                "status": "ONLINE",
                "timestamp": int(now)
            }
            self.mqtt_client.publish(self.topic_heartbeat, json.dumps(payload))
            self.last_heartbeat = now

    def process_frame(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        faces = self.detector.detect(frame)
        
        for f in faces:
            aligned, _ = align_face_5pt(frame, f.kps, out_size=(112, 112))
            f.emb = self.embedder.embed(aligned)
            f.mr = self.matcher.match(f.emb)
            f.name = f.mr.name if f.mr.accepted else "Unknown"
            f.dist = f.mr.distance

        locked_face_found = False
        target_f = None
        
        for f in faces:
            if f.mr.accepted and f.name == self.selected_name:
                locked_face_found = True
                target_f = f
                self.is_locked = True
                self.last_seen_time = time.time()
                break
        
        if not locked_face_found and self.is_locked:
            now = time.time()
            if now - self.last_seen_time < self.lock_timeout:
                if self.prev_centroid is not None and faces:
                    best_dist = float('inf')
                    for f in faces:
                        curr_centroid = np.array([(f.x1 + f.x2)/2, (f.y1 + f.y2)/2])
                        dist = np.linalg.norm(curr_centroid - self.prev_centroid)
                        if dist < 150 and dist < best_dist:
                            if f.mr.accepted and f.name != self.selected_name:
                                continue
                            best_dist = dist
                            target_f = f
                            locked_face_found = True
                            self.last_seen_time = time.time() 
            else:
                self.is_locked = False
                self.smooth_box = None

        movement_status = "NO_FACE"
        confidence = 0.0

        if target_f:
            # Box Smoothing (EMA)
            curr_box = np.array([target_f.x1, target_f.y1, target_f.x2, target_f.y2], dtype=np.float32)
            if self.smooth_box is None:
                self.smooth_box = curr_box
            else:
                self.smooth_box = self.ema_alpha * self.smooth_box + (1.0 - self.ema_alpha) * curr_box
            
            # Centroid & Movement State
            curr_centroid = np.array([(self.smooth_box[0] + self.smooth_box[2])/2, 
                                      (self.smooth_box[1] + self.smooth_box[3])/2])
            self.prev_centroid = curr_centroid
            
            # Normalize X coordinate
            norm_x = curr_centroid[0] / W
            
            if norm_x < 0.4:
                movement_status = "MOVE_LEFT"
            elif norm_x > 0.6:
                movement_status = "MOVE_RIGHT"
            else:
                movement_status = "CENTERED"
            
            # Confidence can be inverse of distance if matched, or a flat value for tracking
            if target_f.mr.accepted:
                confidence = 1.0 - target_f.dist # Simple heuristic
            else:
                confidence = 0.5 # Tracking confidence

        self.publish_movement(movement_status, confidence)
        self.publish_heartbeat()

        return target_f, faces

    def set_selected_name(self, name: str):
        if name != self.selected_name:
            self.selected_name = name
            self.is_locked = False
            self.smooth_box = None
            self.prev_centroid = None
            print(f"Selected identity: {name}")

def main():
    db_path = Path("data/db/face_db.npz")
    broker = '157.173.101.159'
    team_id = 'third_team'
    topic = f"vision/{team_id}/#"
    
    system = FaceLockingMQTT(db_path, team_id, broker)
    system.connect_mqtt()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Camera not available")
        return

    names = sorted(system.matcher.db.keys())
    selected_idx = 0
    if names:
        system.set_selected_name(names[selected_idx])

    while True:
        ok, frame = cap.read()
        if not ok: break
        
        target_f, all_faces = system.process_frame(frame)
        vis = frame.copy()
        
        for f in all_faces:
            label = f.name
            dist = f.dist
            color = (100, 100, 100)
            if f.mr.accepted: color = (255, 192, 203)

            is_target = target_f and f.x1 == target_f.x1 and f.y1 == target_f.y1
            if is_target:
                color = (0, 255, 0) if system.is_locked else (0, 255, 255)
                bx = system.smooth_box.astype(int) if system.smooth_box is not None else [f.x1, f.y1, f.x2, f.y2]
                cv2.rectangle(vis, (bx[0], bx[1]), (bx[2], bx[3]), color, 3)
                cv2.putText(vis, f"{system.current_state}", (bx[0], bx[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), color, 1)

        cv2.putText(vis, f"State: {system.current_state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Face Locking MQTT", vis)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('n') and names:
            selected_idx = (selected_idx + 1) % len(names)
            system.set_selected_name(names[selected_idx])
        elif key == ord('p') and names:
            selected_idx = (selected_idx - 1) % len(names)
            system.set_selected_name(names[selected_idx])

    cap.release()
    cv2.destroyAllWindows()
    system.mqtt_client.loop_stop()
    system.mqtt_client.disconnect()

if __name__ == "__main__":
    main()
