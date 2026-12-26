from pythonosc.osc_server import AsyncIOOSCUDPServer
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_message_builder import OscMessageBuilder

import argparse

import cv2
from typing import List, Any
import asyncio

MAX_CONCURRENT_ENCODES = 4
GUI_ENCODE_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_ENCODES)

import numpy as np
import time
from camera_direction import CameraDirection
from setup_cameras import CameraSetup
from model_controller import ModelController, Detector, DetectedFrame
from model_target import ModelTarget

from typing import NamedTuple

import logging

import sys
import traceback
import concurrent.futures
from collections import defaultdict

import json
import os

import time
from method_timer import timeit_async

from pythonosc.udp_client import SimpleUDPClient

from metal_video_bridge import MetalVideoBridge
from syphon import SyphonMetalServer
import objc

from web.web_interface import WebInterface

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s.%(msecs)03d | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)

logger = logging.getLogger("HollowMen")

# set this to true to debug the raw frame (which is sent to Metal) 
INCLUDE_ORIGINAL_FRAME_IN_GUI = False

 # Shared executor for computations (models, video)
compute_executor = concurrent.futures.ThreadPoolExecutor(max_workers=16)

# Dedicated executor for pushing frames to gpu (syphon)
gpu_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

ip = "127.0.0.1"
recieve_port = 5061
maxmsp_send_port = 5056 # MaxMSP
maxmsp_send_client = SimpleUDPClient(ip, maxmsp_send_port)

td_send_port = 5058 # TouchDesigner
td_send_client = SimpleUDPClient(ip, td_send_port)

# For TocuhDesigner event routing
class TdRouteKey(NamedTuple):
    semantic_camera_name: str
    hand: str

def load_gesture_map(filepath):
    if not os.path.exists(filepath):
        logger.info(f"[WARNING] {filepath} not found. Routing disabled.")
        return {}
    with open(filepath, 'r') as f:
        return json.load(f)

SCENE_3_GESTURE_MAP = load_gesture_map("scene_3_gesture_map.json")
gesture_heartbeats = {}

# for scene 3, keep track of the active gestures. This maps from Python terms to the td_id.
scene_3_active_routes: dict[TdRouteKey, int] = {}
route_last_seen: dict[TdRouteKey, float] = {}

class ModelKey(NamedTuple):
    camera_name: str
    detector: Detector
    model_target: ModelTarget

    def __str__(self):
        return f"{self.camera_name}_{self.detector.name}_{self.model_target}"

model_controllers: dict[ModelKey, ModelController] = {}
running_tasks: dict[ModelKey, asyncio.Task] = {}

_active_tasks = set()

def get_model_key(camera_name, detector):
    return f"{camera_name}_{detector.name}"

detectors_to_enabled = {}

DetectionMap = dict[str, DetectedFrame]
latest_detections: DetectionMap = {}

syphon_bridges = {}

in_setup_phase = False

camera_setup = CameraSetup()

W, H = 1280, 720
SEND_TO_TD = True



class StreamState:
    def __init__(self):
        # Data
        self.frames = {}       # { "Camera_0_HANDS": ndarray, ... }
        self.frame_bytes = {}  # { "0": jpeg_bytes, "1": jpeg_bytes } for web
        self.frame_ids = {}    
        # Logic State
        self.event_number = -1
        self.current_gesture = None
        self.next_gesture = None
        self.extra_info = ""
        # Stats
        self.mps_osc = 0
        self.fps_gpu = 0
        self.last_updated = time.time()


# Web page for performer tracking.
stream_state = StreamState() # Initialize globally
# use port 80, which allows client to skip setting the port entirely!
web = WebInterface(port=80, stream_state=stream_state) # otherwise use port=8191


class LaptopDebugger:
    """The 'Local View' - Responsible for the laptop's OpenCV window."""
    def __init__(self, window_name="Hollow Man Debug View"):
        self.window_name = window_name
        cv2.namedWindow(self.window_name)

    def update(self, frames_dict, stats):
        frames_to_stack = []
        for name in sorted(frames_dict.keys()):
            frame = frames_dict[name]
            if frame is not None:
                frames_to_stack.append(resize_frame(frame))

        if frames_to_stack:
            combined = np.vstack(frames_to_stack)
            # Use your existing draw_hud logic here
            final_image = draw_hud(combined, stats)
            cv2.imshow(self.window_name, final_image)
            return cv2.waitKey(1) & 0xFF != ord('q')
        return True

local_view = LaptopDebugger()

class NetworkStats:
    def __init__(self, log_interval=1.0):
        self.start_time = time.time()
        self.start_time = time.time()
        self.log_interval = log_interval
        
        # Accumulators (reset every tick)
        self.msg_count = 0
        self.byte_count = 0
        self.metal_count = 0
        self.address_counts = defaultdict(int)

        # Public Display vars (for HUD)
        self.display_rate = 0.0
        self.display_kbps = 0.0
        self.metal_rate = 0.0

    def check_tick(self):
        """Call this in your main loop."""
        now = time.time()
        elapsed = now - self.start_time
        
        if elapsed >= self.log_interval:
            # 1. Update HUD Stats
            self.display_rate = self.msg_count / elapsed
            self.display_kbps = (self.byte_count * 8) / 1000 / elapsed
            self.metal_rate = self.metal_count / elapsed

            # 2. Print (Helper Method)
            self._print_log(elapsed)

            # 3. Reset
            self.msg_count = 0
            self.byte_count = 0
            self.metal_count = 0
            self.address_counts.clear()
            self.start_time = now

    def record_metal(self):
        """Call this right before publishing to GPU metal"""
        self.metal_count += 1

    def record_send(self, address, args):
        """Call this right before client.send_message"""
        self.msg_count += 1
        # Estimate size: Address string + 4 bytes per float/int arg + 20 bytes overhead
        size_est = len(address) + 20
        if isinstance(args, list):
            size_est += len(args) * 4
        else:
            size_est += 4

        self.address_counts[address] += 1
        self.byte_count += size_est  

    def record_no_send(self):
        """Call this when we have a loop iteration with nothing sent"""
        return   

    def _print_log(self, elapsed):
        """Dedicated helper for console output."""
        if self.msg_count == 0:
            return 

        # 1. Format the details list into a single string
        # Example: "/detect/face: 22 | /detect/hand: 15"
        sorted_addresses = sorted(self.address_counts.items(), key=lambda x: x[1], reverse=True)
        details = " | ".join([f"{addr}: {count}" for addr, count in sorted_addresses])
        
        # 2. Print one consolidated line
        logger.info(f"[HEARTBEAT] {self.display_rate:>4.1f} m/s | {self.display_kbps:>5.1f} Kbps :: {details}")   


# Initialize globally
net_stats = NetworkStats()

def handle_cameras(address: str, *args: List[Any]) -> None:
    logger.info("address: {}, message: {}".format(address, args))
    # We expect an even number of args. For "select" should be pairs of camera_name, model_type, no args for the other commands.
    if not len(args) % 2 == 0:
        logger.error("Unexpected dispatcher arguments for {}: {}".format(address, args))
        return

    # Check that address is expected
    if not address in ["/controller/cameras/start", "/controller/cameras/stop", "/controller/cameras/select", "/controller/cameras/direction"]:
        logger.info("Unexpected dispatcher address: {}".format(address))
        return

    global cameras_enabled
    global camera_name_to_detector
    global in_setup_phase
    command = address.removeprefix("/controller/cameras/")
    if command == "start":
        logger.info("Starting the cameras.")
        camera_setup.start_all_videos()
        in_setup_phase = True
    elif command == "stop":
        logger.info("Stopping the Cameras.")
        camera_setup.close_preview_windows()
        in_setup_phase = False
    elif command == "direction":
        # Expects: [camera_name, orientation_string]
        # Example: ["Camera_0", "FLIP_SIDE"]
        logger.info("changing camera direction.")
        if len(args) != 2:
            logger.error(f"Error: orientation requires [camera_name, mode]. Got: {args}")
            return
            
        target_cam = args[0]
        mode_str = args[1]

        # VALIDATION: Ensure the string matches a valid Enum
        try:
            direction = CameraDirection(mode_str)
        except ValueError:
            valid_keys = [e.value for e in CameraDirection]
            logger.error(f"Error: Invalid orientation '{mode_str}'. Must be one of: {valid_keys}")
            return

        manager = camera_setup.video_managers.get(target_cam)
        if manager:
            logger.info(f"changing camera direction: {target_cam} {mode_str}")
            manager.set_camera_direction(direction)
        else:
            logger.warn(f"didn't find manager for camera {target_cam}")    
        return    
    else:
        logger.error("unrecognized command: " + command)
  

def setup_selected_models(keys_to_spawn: list, camera_name_to_camera: dict) -> None:
    global model_controllers
    # Clear the specific category if needed, or just update
    logger.info(f"setup_selected_models pairs {keys_to_spawn} {camera_name_to_camera}")
    
    for key in keys_to_spawn:
        camera_name = key.camera_name
        detector_type = key.detector
        model_target = key.model_target
        
        if camera_name != "None":
            if key not in model_controllers:
                camera_obj = camera_name_to_camera.get(camera_name)

                if camera_obj is None:
                    logger.error(f"[ERROR] Could not assign {detector_type.name} to {camera_name}. Camera does not exist or is not started.")
                    continue # Skip this iteration

                logger.info(f"Initializing {key}")

                model_controllers[key] = ModelController(
                    key,
                    camera_obj, 
                    detector_type,
                    model_target,
                    compute_executor
                )
    logger.info("finished initializing model controllers for detectors {}".format(model_controllers.keys()))    
 


def setup_segment_models(camera_name_to_camera: dict) -> None:
    global model_controllers
    logger.info(f"setup_segment_models {camera_name_to_camera}")
    for cam_name, camera in camera_name_to_camera.items():
        if cam_name != "None":
            key = ModelKey(cam_name, Detector.SEGMENT, ModelTarget.BODY)
            if key not in model_controllers:
                model_controllers[key] = ModelController(key, camera, key.detector, key.model_target, compute_executor)

def handle_models(address: str, *args: List[Any]) -> None:
    logger.info("address: {}, message: {}".format(address, args))

    expected_addresses = ["/controller/models/assign", 
    "/controller/models/HANDS/on", "/controller/models/HANDS/off", 
    "/controller/models/FACE/on", "/controller/models/FACE/off", 
    "/controller/models/HANDS_AND_FACE/on", "/controller/models/HANDS_AND_FACE/off"]


    if not address in expected_addresses:
        logger.error("Unexpected dispatcher address: {}".format(address))
        return

    global detectors_to_enabled
    global latest_detections
    global model_controllers
    global running_tasks
    global syphon_bridges
    global stream_state

    model_instruction = address.removeprefix("/controller/models/").split("/")

    if model_instruction[0] == "assign":
        logger.info(f"Received /assign command. Resetting state with args: {args}")

        if latest_detections:
            latest_detections.clear()
        for task in running_tasks.values():
            task.cancel()
        running_tasks.clear()
        for controller in model_controllers.values():
            controller.close()
        model_controllers.clear()
        for bridge in syphon_bridges.values():
            bridge.close()
        syphon_bridges.clear()

        stream_state = StreamState() # reset
        if web is not None:
            web.stream_state = stream_state
        
        logger.info("Selecting models to use and pairing with cameras.")
        
        if len(args) < 2 or len(args) % 2 != 0:
            logger.error("Unexpected args, must have at least one camera to use, and must have camera-model pairs.")
            return

        keys_to_spawn = []

        # Track which logic flags we need to initialize in detectors_to_enabled
        assigned_modes_present = set()
        active_cameras = set()
            
        camera_detector_pairs = []
        for i in range(0, len(args), 2):
            camera_name = args[i]
            if camera_name == "None": continue
            
            active_cameras.add(camera_name)
            detector_type = Detector[args[i+1]]
            
            assigned_modes_present.add(detector_type)

            # Determine which physical controllers (ModelKeys) to create
            if detector_type == Detector.HANDS_AND_FACE:
                keys_to_spawn.append(ModelKey(camera_name, Detector.HANDS_AND_FACE, ModelTarget.HANDS_FRONT))
                #keys_to_spawn.append(ModelKey(camera_name, Detector.HANDS, ModelTarget.HANDS_FRONT))
                #keys_to_spawn.append(ModelKey(camera_name, Detector.FACE, ModelTarget.FACE))
            elif detector_type == Detector.HANDS:
                keys_to_spawn.append(ModelKey(camera_name, detector_type, ModelTarget.HANDS_BACK))
            elif detector_type == Detector.FACE:
                keys_to_spawn.append(ModelKey(camera_name, detector_type, ModelTarget.FACE))
            elif detector_type == Detector.SEGMENT:
                keys_to_spawn.append(ModelKey(camera_name, detector_type, ModelTarget.BODY))
            else: raise ValueError(f"Unrecognized detector {detector_type}.")
     

        logger.info(f"Creating controllers for keys: {keys_to_spawn}")

        # Reset enabled state based on the *Assignments* requested
        detectors_to_enabled = {mode: False for mode in assigned_modes_present}
        logger.info(f"Initial detector states: {detectors_to_enabled}")
        
        # Clean up unused cameras
        unique_cameras = set(k.camera_name for k in keys_to_spawn)
        camera_setup.stop_unused_cameras(list(unique_cameras))
        
        # Initialize controllers using ModelKeys
        # Note: We need to adapt setup_selected_models to accept ModelKeys 
        # or simple list of (cam, detector) tuples. 
        # Since setup_selected_models in your original code took tuples, 
        # we can pass ModelKeys directly as they are NamedTuples (behave like tuples).
        setup_selected_models(keys_to_spawn, camera_setup.video_managers)
        setup_segment_models(camera_setup.video_managers)
        logger.info("Done assigning models.")
        return

    command = model_instruction[1]
    detector = Detector[model_instruction[0]]
    if command == "on":
        logger.info("Starting the {} model.".format(detector))
        detectors_to_enabled[detector] = True
    elif command == "off":
        logger.info("Stopping the {} model.".format(detector))
        detectors_to_enabled[detector] = False
    else:
        logger.error("unrecognized command: " + command)            


def handle_feedback(address: str, *args: List[Any]) -> None:
    logger.info("address: {}, message: {}".format(address, args))
    # We expect 3 args {event number, current gesture, next gesture}
    if len(args) < 4:
        logger.error("Unexpected dispatcher arguments for {}: {}".format(address, args))
        return

    # Check that address is expected
    if not address in ["/feedback/events"]:
        logger.error("Unexpected dispatcher address: {}".format(address))
        return

    global stream_state

    command = address.removeprefix("/feedback/")
    if command == "events":
        logger.info(f"Got an event change: {args}")
        stream_state.last_updated = time.time()
        stream_state.event_number = args[0]
        stream_state.current_gesture = args[1]
        stream_state.next_gesture = args[2]

        # Join arbitrary number of arguments for the long instruction
        # This handles: "lh", "duck", "and", "rh", "open" -> "lh duck and rh open"
        instruction_text = " ".join(map(str, args[3:]))
        stream_state.extra_info = instruction_text.replace("_", " ")

        # Clear extra info if it is exactly the same as the next gesture
        if stream_state.extra_info == str(stream_state.next_gesture).replace("_", " "):
            stream_state.extra_info = ""
    else:
        logger.error("unrecognized command: " + command)

def handle_gesture_event(address: str, *args: List[Any]) -> None:
    global scene_3_active_routes
    if not args: return
    gesture_name = args[0]
    
    if gesture_name not in SCENE_3_GESTURE_MAP:
        return

    mapping = SCENE_3_GESTURE_MAP[gesture_name]
    td_id = mapping["td_id"]

    route_key = TdRouteKey(
        semantic_camera_name=mapping["semantic_camera_name"].lower(),
        hand=mapping["hand"].lower()
    )
        
    if address.endswith("/start"):
        # If this hand was doing something else, explicitly kill the old slot in TD!
        if route_key in scene_3_active_routes:
            old_gesture = scene_3_active_routes[route_key]
            if old_gesture != gesture_name:
                td_send_client.send_message(f"/td/v2/event/{old_gesture}", ["end"])
                
        scene_3_active_routes[route_key] = gesture_name
        
    elif address.endswith("/end"):
        if route_key in scene_3_active_routes:
            # BLIND POP FIX: Only pop the route if the ending sound is the CURRENTly tracked gesture.
            if scene_3_active_routes[route_key] == gesture_name:
                stored_gesture = scene_3_active_routes.pop(route_key)
                
                v2_end_path = f"/td/v2/event/{stored_gesture}"
                td_send_client.send_message(v2_end_path, ["end"])
                
                if stored_gesture in gesture_heartbeats:
                    del gesture_heartbeats[stored_gesture]
            else:
                # Max finished fading an OLD sound. Do NOT pop the dictionary (a new gesture owns it now).
                # Just pass the explicit 'end' to TD for cleanup.
                td_send_client.send_message(f"/td/v2/event/{gesture_name}", ["end"])
                if gesture_name in gesture_heartbeats:
                    del gesture_heartbeats[gesture_name]


dispatcher = Dispatcher()

# @deprecated
# Test the cameras, to assign cameras to models.
#dispatcher.map("/controller/camera-setup*", deprecated_handle_camera)

# Start the cameras, to assign cameras to models.
dispatcher.map("/controller/cameras*", handle_cameras)

# handle the model lifecycle to start or stop them
dispatcher.map("/controller/models*", handle_models)

# handle feedback during the performance to track instructions.
dispatcher.map("/feedback/events*", handle_feedback)

# handle gesture lifecycle for touch designer visualization
dispatcher.map("/event/gesture/start", handle_gesture_event)
dispatcher.map("/event/gesture/end", handle_gesture_event)

def compute_60fps_sleep_time(start_time):
    target_fps = 60
    ideal_frame_duration = 1.0 / target_fps  # 0.01666...
    end_time = asyncio.get_event_loop().time()
    loop_duration = end_time - start_time
    sleep_time = ideal_frame_duration - loop_duration
    if sleep_time > 0:
        # We finished early! Sleep only the remainder.
        return sleep_time
    else:
        # We are running slow! Don't sleep at all, yield to others.
        return 0.001

def log_task_exceptions(task: asyncio.Task):
    """
    Callback to print errors from background tasks.
    """
    # 1. Ensure we remove it from the active set (Cleanup)
    _active_tasks.discard(task)

    # 2. Check for errors
    try:
        # This retrieves the exception if one occurred
        exc = task.exception() 
        if exc:
            logger.error(f"\n[!!! CRITICAL TASK FAILURE !!!]")
            # This prints the actual error line numbers
            traceback.print_exception(type(exc), exc, exc.__traceback__)
            logger.error("[!!! END ERROR REPORT !!!]\n")
    except asyncio.CancelledError:
        # This is normal during shutdown
        pass
    except Exception as e:
        logger.error(f"[ERROR] Could not retrieve task exception: {e}")

async def model_supervisor():
    """Manages the lifecycle of model workers using ModelKey abstraction."""
    while True:
        # 1. Identify what should be running based on current registry
        desired_keys = set(model_controllers.keys())
        active_keys = set(running_tasks.keys())

        # 2. Spawn new models
        for key in desired_keys - active_keys:
            controller = model_controllers[key]
            logger.info(f"[SUPERVISOR] Spawning worker: {key}")
            
            task = asyncio.create_task(model_worker(controller))
            running_tasks[key] = task
            _active_tasks.add(task)
            task.add_done_callback(log_task_exceptions)
            #task.add_done_callback(_active_tasks.discard)

        # 3. Kill removed models
        for key in active_keys - desired_keys:
            logger.info(f"[SUPERVISOR] Pruning worker: {key}")
            running_tasks[key].cancel()
            del running_tasks[key]

        await asyncio.sleep(0.5)


def is_detector_active(key: ModelKey):
    """
    Determines if a worker should run based purely on its own detector toggle.
    No master assignments or special treatment.
    """
    camera_name = key.camera_name
    detector_type = key.detector

    # Piggyback Logic for TouchDesigner Video (Segment)
    if detector_type == Detector.SEGMENT:
        # Run if manually turned on
        if detectors_to_enabled.get(Detector.SEGMENT, False):
            return True

        # Run if ANY other model on this exact camera is currently enabled
        for controller_key in model_controllers.keys():
            if controller_key.camera_name == camera_name and controller_key.detector != Detector.SEGMENT:
                if detectors_to_enabled.get(controller_key.detector, False):
                    return True
        return False

    return detectors_to_enabled.get(detector_type, False)
          

def calculate_square_crop(x, y, w, h):
    """
    Converts a raw bounding box into a centered perfect square.
    Returns the centroid (cx, cy) and the target size (longest edge).
    """
    cx = x + (w / 2.0)
    cy = y + (h / 2.0)
    size = max(w, h)
    return cx, cy, size


def route_bbox_to_td(key: str, message: list, detector: Detector):
    """Helper to evaluate and route bounding boxes to TouchDesigner."""
    semantic_cam = "table" if detector == Detector.HANDS else "front"
    anatomy = key.split("/")[1] 
    
    route_key = TdRouteKey(semantic_camera_name=semantic_cam, hand=anatomy)

    current_time = time.time()
    last_seen = route_last_seen.get(route_key, current_time)
    route_last_seen[route_key] = current_time
    
    if route_key in scene_3_active_routes:
        # If hand was physically gone for >300ms, the dictionary gesture is stale.
        # Wipe it and abort. We wait for MaxMSP to send a fresh /start.
        if (current_time - last_seen) > 0.3:
            scene_3_active_routes.pop(route_key)
            return

        gesture_name = scene_3_active_routes[route_key]
        
        # 1. Unpack raw bounding box
        x, y, w, h = message[0], message[1], message[2], message[3]
        
        # 2. Convert to Steadicam format
        cx, cy, size = calculate_square_crop(x, y, w, h)
        
        # ==========================================
        # V2 STATE: The 1-Second Heartbeat (DAT)
        # ==========================================
        current_time = time.time()
        last_beat = gesture_heartbeats.get(gesture_name, 0)
        
        # Send the trigger instantly on first appearance, then only once per 100ms.
        # This completely stops the 60fps DAT hammering while keeping the TD Watchdog alive.
        if (current_time - last_beat) > 0.1:
            v2_event_path = f"/td/v2/event/{gesture_name}"
            td_send_client.send_message(v2_event_path, ["trigger"])
            gesture_heartbeats[gesture_name] = current_time

        # ==========================================
        # V2 STREAM: Continuous Data (CHOP)
        # ==========================================
        # Atomic payload, running at full 60fps
        v2_stream_path = f"/td/v2/stream/{gesture_name}"
        v2_stream_payload = [cx, cy, size]
        td_send_client.send_message(v2_stream_path, v2_stream_payload)      


async def model_worker(controller):
    """Isolated loop for a single model/camera pairing."""
    model_key = controller.key
    try:
        while True:
            start_time = asyncio.get_event_loop().time()
            
            # DYNAMIC CHECK: Is my camera-specific task needed right now?
            if not is_detector_active(model_key):
                if controller.name in latest_detections:
                    latest_detections[controller.name] = None
                #latest_detections.pop(controller.name)            
                #print(f"detector {controller.enabled_detector} is not active")
                await asyncio.sleep(0.1)
                continue
                
            detection = await controller.detect()
            #print(f"detector {controller.enabled_detector} got detection")
            
            if detection:
                entry = {controller.name : detection}
                latest_detections.update(entry)
                osc_messages = detection.detection_dict
                if osc_messages:
                    for key, message in osc_messages.items():
                        if message is not None:
                            if "bbox" in key:
                                route_bbox_to_td(key, message, controller.key.detector)
                            else:
                                path = "/detect/" + key
                                #print("sending osc message to {}".format(path))
                                maxmsp_send_client.send_message(path, message)
                                net_stats.record_send(path, message)
                else:
                    net_stats.record_no_send()

            await asyncio.sleep(compute_60fps_sleep_time(start_time))        
    except asyncio.CancelledError:
        pass # Task was intentionally killed
    finally:
        # 1. Close hardware connections
        controller.close()
        # 2. Scrub the ghost frame from the dictionary!
        if controller.name in latest_detections:
            latest_detections.pop(controller.name, None)


async def camera_selection():
    while True:
        while camera_setup.is_open() and in_setup_phase:
            camera_setup.do_loop(True)
            await asyncio.sleep(0.001)   
        await asyncio.sleep(0.1)

def encode_frame_task(frame):
    """
    Compresses frame to JPEG. 
    Running this in a thread is critical for low latency.
    """
    ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
    return buffer.tobytes() if ret else None

def draw_hud(frame, stats):
    """
    Prepends a black header and writes stats.
    Returns the new frame with the header.
    """
    height, width = frame.shape[:2]
    header_height = 40
    
    # 1. Create a black background for the header
    # (We could simply draw a rectangle, but padding the image is safer for aspect ratio)
    header = cv2.copyMakeBorder(
        frame, 
        top=header_height, 
        bottom=0, 
        left=0, 
        right=0, 
        borderType=cv2.BORDER_CONSTANT, 
        value=(0, 0, 0) # Black
    )

    # Calculate stats
    net_stats.check_tick()
    
    # 2. Format the text
    text = f"OSC out {int(stats.display_rate)} mps | {stats.display_kbps:.1f}  Kbps | GPU out {int(stats.metal_rate)} fps"
    
    # 3. Dynamic color: Green if healthy (<600 msgs), Red if high load
    color = (0, 255, 0) if stats.display_rate < 600 else (0, 0, 255)
    
    # 4. Put Text
    cv2.putText(
        header, 
        text, 
        (10, 25), # Position (x, y)
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.4, # Font Scale
        color, 
        1, # Thickness
        cv2.LINE_AA
    )
    
    return header

def resize_frame(frame):
    # Optional: Resize to ensure they match widths
    target_w = 480 #1024 #640 for low bandwidth. 1280 would be ideal if we weren't stacking frames.
    h, w = frame.shape[:2]
    return cv2.resize(frame, (target_w, int(h * target_w / w)))

async def safe_encode_frame(frame, executor):
    """
    Wraps the blocking cv2.imencode task with a strict queue guard.
    Preserves parallel execution but sheds load instantly if saturated.
    """
    # If the semaphore is locked, the GUI queue is full (network backpressure).
    # Immediately drop the frame to protect the core compute pool.
    if GUI_ENCODE_SEMAPHORE.locked():
        logger.debug("[LOAD SHEDDING] GUI thread limit reached. Dropping frame, the Web UI may be noticeably jittery.")
        return None

    async with GUI_ENCODE_SEMAPHORE:
        loop = asyncio.get_running_loop()
        # Execute the CPU-bound compression safely in the isolated thread pool
        return await loop.run_in_executor(executor, encode_frame_task, frame)


#@timeit_async
async def gui_manager_iteration(latest_detections):
    # 1. Update Model Stats for the HUD
    net_stats.check_tick()
    stream_state.mps_osc = net_stats.display_rate
    stream_state.fps_gpu = net_stats.metal_rate

    # 2. Update Model Frames
    current_frames = {}
    # Sorting ensures consistent stacking order on the laptop
    active_keys = [k for k in latest_detections.keys() if latest_detections[k] is not None]
    sorted_keys = sorted(active_keys)

    new_frame_bytes = {}

    encode_tasks = []
    
    # Fire off all compression tasks simultaneously
    for i, name in enumerate(sorted_keys):
        detection = latest_detections[name]
        if detection and detection.annotated_frame is not None:
            raw_frame = detection.annotated_frame
            current_frames[name] = raw_frame
            
            loop = asyncio.get_running_loop()
            # Do NOT await yet. Just schedule the task.
            task = asyncio.create_task(safe_encode_frame(raw_frame, compute_executor))
            encode_tasks.append((str(i), task))

    # Wait for all threads to finish in parallel
    for video_id, task in encode_tasks:
        jpeg = await task
        if jpeg:
            new_frame_bytes[video_id] = jpeg
            stream_state.frame_ids[video_id] = stream_state.frame_ids.get(video_id, 0) + 1

    stream_state.frame_bytes = new_frame_bytes
    stream_state.last_updated = time.time()

    # 3. Trigger the Local View (Laptop Debugger)
    # This draws the vertical stack + HUD on your laptop screen
    active = local_view.update(current_frames, net_stats)
    return active        


async def gui_manager():
    global latest_detections
    window_name = "Hollow Man Debug View"
    cv2.namedWindow(window_name)

    while True:
        start_time = asyncio.get_event_loop().time()
        active = await gui_manager_iteration(latest_detections)
        if not active:
            break

        await asyncio.sleep(compute_60fps_sleep_time(start_time))

def publish_to_metal(bridge, frame):
    with objc.autorelease_pool():        
        bridge.publish_to_metal(frame)


#@timeit_async
async def syphon_manager_iteration(loop, latest_detections, syphon_bridges):
    segment_detections = [
        d for d in latest_detections.values()
        if d and d.detector == Detector.SEGMENT
    ]

    if not segment_detections:
        return

    net_stats.record_metal()    

    for detection in segment_detections:
        frame = detection.original_frame
        if frame is None:
            continue

        # Determine Syphon stream names by checking what else this camera is assigned to do
        stream_names = set()
        for key in model_controllers.keys():
            if key.camera_name == detection.camera_name:
                if key.detector == Detector.HANDS:
                    stream_names.add("Table")
                elif key.detector in (Detector.FACE, Detector.HANDS_AND_FACE):
                    stream_names.add("Front")
        
        # Fallback just in case no other models are assigned
        if not stream_names:
            stream_names.add("Front")

        # Publish the single frame to all required Syphon outputs for this camera
        for semantic_name in stream_names:
            if semantic_name not in syphon_bridges:
                output_name = "HollowManVideo_" + semantic_name
                syphon_bridges[semantic_name] = MetalVideoBridge(W, H, output_name)
                logger.info("Created new MetalVideoBridge, sending video to metal as: {}".format(output_name))

            await loop.run_in_executor(gpu_executor, publish_to_metal, syphon_bridges[semantic_name], frame)


async def syphon_manager():
    global latest_detections
    global syphon_bridges

    loop = asyncio.get_running_loop()

    if SEND_TO_TD:
        while True:
            start_time = asyncio.get_event_loop().time()
            await syphon_manager_iteration(loop, latest_detections, syphon_bridges)
            await asyncio.sleep(compute_60fps_sleep_time(start_time))


def inject_osc_message(address, args_list):
    """
    Wraps data into an OSC packet and feeds it to the dispatcher.
    This triggers all wildcard matches (e.g., /controller/cameras*).
    """
    builder = OscMessageBuilder(address=address)
    for val in args_list:
        builder.add_arg(val)
    
    msg = builder.build()
    # .dgram is the raw byte packet. 
    # We pass a dummy IP/Port as the "sender".
    dispatcher.call_handlers_for_packet(msg.dgram, ("127.0.0.1", 0))

async def test_sequence_injector(model_mapping):
    """
    Simulates a sequence of OSC messages to automate the setup process.
    """

    logger.info("\n[TEST LAYER] Starting automated test sequence...")
    await asyncio.sleep(1)

    # 1. Start the cameras
    logger.info("[TEST LAYER] camera setup starting: /controller/cameras/start")
    inject_osc_message("/controller/cameras/start", [])
    await asyncio.sleep(0.5)
    logger.info("[TEST LAYER] camera setup done: /controller/cameras/stop")
    inject_osc_message("/controller/cameras/stop", [])


    logger.info(f"[TEST LAYER] Starting models: /controller/models/assign {model_mapping}")
    inject_osc_message("/controller/models/assign", model_mapping)
    await asyncio.sleep(2)

    # 3. Dynamically enable every model mentioned in the assignment
    # We step by 2, looking at index 1, 3, 5...
    for i in range(1, len(model_mapping), 2):
        model_name = model_mapping[i]
        osc_path = f"/controller/models/{model_name}/on"
        
        logger.info(f"[TEST LAYER] Enabling model: {osc_path}")
        inject_osc_message(osc_path, [])
        
        # Small delay between activations to prevent race conditions
        await asyncio.sleep(0.5)
    
    logger.info("[TEST LAYER] Sequence complete. Server is now running in test state.\n")

async def cleanup():
    """Gracefully shuts down all components in the correct order"""
    logger.info("\n--- Starting Graceful Shutdown ---")

    for key, task in running_tasks.items():
        logger.info(f"Cancelling task: {key}")
        task.cancel()

    if running_tasks:
        await asyncio.gather(*running_tasks.values(), return_exceptions=True)

    # Close Model Controllers
    logger.info(f"Closing {len(model_controllers)} model controllers...")
    for (cam_name, detector, model_target), controller in model_controllers.items():
        try:
            controller.close()
        except Exception as e:
            #print(f"Error closing controller {detector}: {e}")
            pass
    model_controllers.clear()        
    
    logger.info("Closing cameras...")
    camera_setup.close()

    # Shutdown the ThreadPoolExecutor
    logger.info("Shutting down executors...")
    compute_executor.shutdown(wait=True, cancel_futures=True)
    gpu_executor.shutdown(wait=True, cancel_futures=True)

    # Close Metal Bridges (Crucial: Stop Syphon before Metal device is killed)
    logger.info(f"Closing {len(syphon_bridges)} Syphon bridges...")
    for name, bridge in syphon_bridges.items():
        try:
            bridge.close() # This calls syphon_server.stop()
        except Exception as e:
            logger.info(f"Error closing bridge {name}: {e}")
    syphon_bridges.clear()

    logger.info("Stopping Web Interface...")
    await web.stop()    
    
    # Destroy OpenCV Windows
    cv2.destroyAllWindows()
    logger.info("--- Shutdown Complete ---")



async def monitor_thread_pool(executor, pool_name, timeout=1.0, check_interval=2.0):
    """Submits a canary task. If it hangs, the pool is starved."""
    def canary():
        return True # Trivial task
    
    while True:
        loop = asyncio.get_running_loop()
        try:
            # Give the pool 'timeout' seconds to process an empty function
            await asyncio.wait_for(
                loop.run_in_executor(executor, canary), 
                timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.critical(f"[THREAD STARVATION] {pool_name} ThreadPool is completely deadlocked/full!")
        except Exception as e:
            logger.error(f"Monitor error: {e}")
            
        await asyncio.sleep(check_interval)

async def monitor_event_loop_lag():
    """Measures if the main async loop is being blocked."""
    target_sleep = 0.5
    while True:
        start = asyncio.get_event_loop().time()
        await asyncio.sleep(target_sleep)
        elapsed = asyncio.get_event_loop().time() - start
        
        lag = elapsed - target_sleep
        if lag > 0.05: # Warn if the loop blocked for more than 50ms
            logger.warning(f"[LOOP LAG] Event loop was blocked for {lag * 1000:.1f}ms!")

# When in test mode, test python code without a MaxMsp dependancy. Turn this OFF when using MaxMsp!
async def main(test_mode=False):    
    server = AsyncIOOSCUDPServer((ip, recieve_port), dispatcher, asyncio.get_event_loop())
    transport, protocol = await server.create_serve_endpoint()  # Create datagram endpoint and start serving
    
    tasks = [
        model_supervisor(),       # Manages model worker lifecycles
        camera_selection(), # Manages camera setup phase
        gui_manager(),      # OpenCV debug window
        syphon_manager(),   # GPU / Syphon output
        web.start(), # publish to web for iPad
        # --- Health Monitors ---
        monitor_thread_pool(compute_executor, "ComputeExecutor"),
        monitor_thread_pool(gpu_executor, "GPUExecutor"),
        monitor_event_loop_lag()
    ]

    # Adjust this as needed when testing
    #model_mapping = ["Camera_0", "FACE"]
    #model_mapping = ["Camera_1", "HANDS"]
    #model_mapping = ["Camera_0", "FACE", "Camera_1", "HANDS"]
    model_mapping = ["Camera_0", "FACE", "Camera_0", "HANDS_AND_FACE", "Camera_0", "HANDS"]
    #model_mapping = ["Camera_1", "FACE", "Camera_1", "HANDS_AND_FACE", "Camera_1", "HANDS"]
    #model_mapping = ["Camera_1", "HANDS_AND_FACE"]


    if test_mode:
        logger.info("[INFO] Running in TEST MODE.")
        tasks.append(test_sequence_injector(model_mapping))

    try:
        # Using return_exceptions=True can prevent one task crash from killing the whole app, but we don't want that generally!
        await asyncio.gather(*tasks, return_exceptions=False)
    except asyncio.CancelledError:
        pass
    finally:
        transport.close()
        await cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Hollow Men OSC Controller")
    parser.add_argument('--test', action='store_true', help="Enable test mode to run without MaxMSP dependency.")
    args = parser.parse_args()
    try:
        asyncio.run(main(test_mode=args.test))
    except KeyboardInterrupt:
        # This catch prevents the ugly traceback on Ctrl+C
        pass