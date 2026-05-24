"""EmotiPaw_robot controller."""

import os
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '0'

import time

#standard library
import math

#Webots Controller API
from controller import Robot, Keyboard

#Computer Vision
import numpy as np
import cv2

#deep learning emotion classifier
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    
import threading


#e-puck max speed in rad/s
MAX_SPEED = 6.28

#e-puck physical dimension (m)
WHEEL_RADIUS = 0.0205
AXLE_LENGTH = 0.052

#IR sensor thresholds (0-4095)
IR_OBSTACLE = 80.0
IR_TOO_CLOSE = 200.0

#FSM distance threshold
DIST_DETECT = 0.30 #wake from SLEEP if this close

SPEED_FWD = 3.0
SPEED_TURN = 2.0
SPEED_CIRCLE_L = 2.5
SPEED_CIRCLE_R = 1.0
SPEED_BACKOFF = -2.5
SPEED_IDLE = 0.0

#Scanning
SCAN_STEPS = 60 #control steps to rotate before reversing
SCAN_SWEEPS_MAX = 4 #give up after 4 full sweeps if no face

#Timed-state step counters
READ_HOLD_STEPS = 60 #steps to hold in READ before deciding
BACKOFF_HOLD_STEPS = 60 #steps to reverse before re-evaluating
AWARE_HOLD_STEPS = 60   # steps in AWARE before reading emotion (~3 seconds)
COMFORT_MIN_STEPS = 60   # stay in COMFORT at least ~4 seconds
PLAYFUL_MIN_STEPS = 60   # stay in PLAYFUL at least ~4 seconds

#Vision: centroid based face tracking
KP_VISION = 3.0 #proportional gain for centroid steering
BASE_SPEED = 3.0 #forward speed component during tracking

#emotion smoothing
EMOTION_BUFFER_SIZE = 10
ADAPT_SAD_FAST_THRESHOLD = 3 #comfort visits before buffer shrinks
SLEEP_IGNORE_FRAMES = 10 
#Audio
AUDIO_REPEAT_STEPS = 200  # repeat roughly every ~3 seconds instead of 500


#FSM State constants
class State:
    SLEEP = "SLEEP"          #no human detected
    SCANNING = "SCANNING"    #rotating to search
    AWARE = "AWARE"          #face found, steering toward it
    READ = "READ"            #holding still, classifying emotion
    COMFORT = "COMFORT"      #sad -> approach
    PLAYFUL = "PLAYFUL"      #happy -> circle
    BACKOFF = "BACKOFF"      #angry/too close -> retreat
   

AUDIO_CUES = {
    State.SLEEP: None,
    State.SCANNING: ("soft_bark.wav"),
    State.AWARE: None,
    State.READ: None,
    State.COMFORT: ("gentle_cry.wav"),
    State.PLAYFUL: ("happy_bark.wav"),
    State.BACKOFF: ("low_growl.wav"),
}


#-------------------VISION HELPERS-----------------
#Haar cascade for frontal face detection (ships with OpenCV)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
      
#Haar cascade face dtection on BGR image
#Returns list of (x, y, w, h) bounding values, or [] if none found
def detect_faces_opencv(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor = 1.1, minNeighbors = 5, minSize = (30, 30))
    return list(faces) if len(faces) > 0 else []
    

webcam_emotion = "neutral"
webcam_face = False
webcam_face_confidence = 0  # Counter for face detection stabilization

# Face detection stabilization parameters
FACE_CONFIRM_FRAMES = 2    # Frames needed to confirm face detected
FACE_LOST_FRAMES = 5       # Frames without face before considering it lost


def webcam_thread():
    global webcam_emotion, webcam_face, webcam_face_confidence
    cap = cv2.VideoCapture(0) #0 = built-in webcam
    time.sleep(1)          # give camera time to warm up
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        faces = detect_faces_opencv(frame)
        if len(faces) > 0:
            # Face detected this frame - increase confidence
            webcam_face_confidence = min(webcam_face_confidence + 2, FACE_LOST_FRAMES + 2)
            largest = max(faces, key=lambda f: f[2] * f[3])
            if DEEPFACE_AVAILABLE:
                webcam_emotion = classify_emotion_deepface(frame, largest)
        else:
            # No face this frame - decrease confidence
            webcam_face_confidence = max(webcam_face_confidence - 1, 0)
        
        # Only report face as detected if confidence is high enough
        # Only report face as lost if confidence drops to zero
        if webcam_face_confidence >= FACE_CONFIRM_FRAMES:
            webcam_face = True
        elif webcam_face_confidence == 0:        
            webcam_face = False
            

#DeepFace neural network emotion classification on cropped face region
def classify_emotion_deepface(img_bgr, face_box):
    x, y, w, h = face_box
    face_crop = img_bgr[y:y+h, x:x+w]
    try:
        result = DeepFace.analyze(face_crop, actions=["emotion"], enforce_detection=False, silent=True)
        dominant = result[0]["dominant_emotion"].lower()
        if dominant in ("happy", "surprise"):
            return "happy"
        elif dominant in ("sad", "fear", "disgust"):
            return "sad"
        elif dominant == "angry":
            return "angry"
        else:
            return "neutral"
    except Exception:
        return "neutral"


#-----------------NAVIGATION HELPERS-----------------

#Obstacle avoidance using front IR sensors, ps[0] & ps[7]
#Obstacle detected, turn left
def obstacle_avoid(vals, threshold = IR_OBSTACLE):
    front_left = vals[7]
    front_right = vals[0]
    if max(front_left, front_right) > threshold:
        return -SPEED_TURN, SPEED_TURN, True
    return SPEED_FWD, SPEED_FWD, False
    

#Dead-reckoning odometry from encoder tick deltas
#Updates and returns new world-frame pose (x, y, theta)               
def update_odometry(x, y, theta, dL, dR, r, L):
    dl = dL * r
    dr = dR * r
    dc = (dl+dr)/2.0
    dtheta = (dr - dl)/L
    
    theta += dtheta
    x += dc * math.cos(theta)
    y += dc * math.sin(theta)
    
    return x, y, theta


#Proportional heading controller toward waypoint(gx, gy)
#Returns (vl, vr, reached)
#Heading error wrapped to [-pi, pi] via modulo arithmetic
def goto_goal(x, y, theta, gx, gy, speed = SPEED_FWD, k =6.0, stop_dist = 0.05):
    dx = gx - x
    dy = gy - y
    dist = math.hypot(dx, dy)
    if dist < stop_dist:
        return 0.0, 0.0, True
    desired = math.atan2(dy , dx)
    err =(desired - theta + math.pi) % (2* math.pi) - math.pi
    
    vl = speed - k * err
    vr = speed + k * err
    
    return vl, vr, False

#Convert e-puck IT raw values to metres
#0 = nothing (far), 4095 = very close
#inverted and normalised to 0.0 - 0.3m range
def ir_to_metres(raw):
    return 0.3 * (1.0 - min(raw / 4095.0, 1.0))
    

# create the Robot instance.
robot = Robot()

# get the time step of the current world.
timestep = int(robot.getBasicTimeStep())

#IR sensors
ps = []
        
for i in range(8):
    sensor = robot.getDevice(f'ps{i}')
    sensor.enable(timestep)
    ps.append(sensor)

#Camera
camera = robot.getDevice('camera')
camera.enable(timestep)

#Wheel motors 
leftMotor = robot.getDevice('left wheel motor')
rightMotor = robot.getDevice('right wheel motor')
leftMotor.setPosition(float('inf'))
rightMotor.setPosition(float('inf'))
leftMotor.setVelocity(0.0)
rightMotor.setVelocity(0.0)

#Wheel encoders
leftEnc = robot.getDevice('left wheel sensor')
rightEnc = robot.getDevice('right wheel sensor')
leftEnc.enable(timestep)
rightEnc.enable(timestep)

#Speaker
speaker = robot.getDevice('speaker')

if speaker is None:
    print('[EmotiPaw] No speaker device found')

#Keyboard
kb = robot.getKeyboard()
kb.enable(timestep)


#-----------------STATE Variables----------

#Odometry
x,y,theta = 0.0, 0.0, 0.0
robot.step(timestep)
prevL = leftEnc.getValue()
prevR = rightEnc.getValue()

#FSM starts in SLEEP
state = State.SLEEP
prev_state = None

audio_counter = 0

#Timed-state step counters for READ and BACKOFF
read_hold_count = 0
backoff_hold_count = 0
aware_hold_count = 0
comfort_hold_count = 0
playful_hold_count = 0

sleep_hold = 0

#Scanning state variables, counters
scan_step_count = 0
scan_dir = 1
scan_sweeps = 0

#Emotion smoothing buffer
emotion_buffer = []
current_emotion = "neutral"
adapt_frames = EMOTION_BUFFER_SIZE

#Adaptive behaviour counter
comfort_visits = 0

#Keyboard emotion override for demo purposes
kb_emotion_override = None

#Safety: sensor stale detection
last_ir_val = None
ir_stale_count = 0
sensor_failure = False

#--------Helper Functions-----------

#Clamp speeds to MAX_SPEED and apply to wheel motors
def set_motors(vl, vr):
    vl = max(-MAX_SPEED, min(MAX_SPEED, vl))
    vr = max(-MAX_SPEED, min(MAX_SPEED, vr))
    leftMotor.setVelocity(vl)
    rightMotor.setVelocity(vr)

#Play the audio cue once
def play_audio(new_state):
    cue = AUDIO_CUES.get(new_state)  
    
    if cue is None or speaker is None:
        return
    if not isinstance(cue, str):
        return
    if cue.strip() == "" or cue.strip() == "/":
        return
    
    if not os.path.exists(cue):
        print(f'[Audio] Missing file: {cue}')
        return   
         
    print(f'[Audio] Playing: {cue}')
    # Use None for left/right (mono), no loop; we’ll manually repeat
    speaker.playSound(speaker, speaker, cue, 1.0, 1.0, 0.0, False)

        

#2-stage camera processing
#Keyboard override bypasses camera for demo use
def read_emotion_from_camera():
    global current_emotion, emotion_buffer

    # Keyboard override still takes priority for demo
    if kb_emotion_override is not None:
        return True, 0.0, kb_emotion_override

    # Use real webcam data from background thread
    face_detected = webcam_face
    raw_emotion   = webcam_emotion

    if not face_detected:
        return False, 0.0, 'neutral'

    # Smoothing buffer
    emotion_buffer.append(raw_emotion)
    if len(emotion_buffer) > adapt_frames:
        emotion_buffer.pop(0)
    counts = {}
    for e in emotion_buffer:
        counts[e] = counts.get(e, 0) + 1
    emotion = max(counts, key=counts.get)

    current_emotion = emotion
    return True, 0.0, emotion
    

#-----------MAIN LOOP---------------------
t = threading.Thread(target=webcam_thread, daemon=True)
t.start()

print("[EmotiPaw] Ready. DeepFace: ", DEEPFACE_AVAILABLE)
print("[EmotiPaw] Keys:\n W = start scan\n H=happy, S=sad, A=angry, N=neutral (emotion override)\n C = clear\n 2 = SLEEP")

step = 0
print('[EmotiPaw] Control loop started')

while robot.step(timestep) != -1:
    step += 1
    
    #********************SENSE****************************
    
    # Read keyboard
    key = kb.getKey()
    if key in (ord('W'), ord('w')):
        if state == State.SLEEP:
            state = State.SCANNING
            scan_step_count = 0
            scan_sweeps     = 0
            scan_dir        = 1
            print('[KB] W pressed → SCANNING')
            
    elif key in (ord('H'), ord('h')):
        kb_emotion_override = 'happy'
        print('[KB] override → HAPPY')
        
    elif key in (ord('S'), ord('s')):
        kb_emotion_override = 'sad'
        print('[KB] override → SAD')
        
    elif key in (ord('A'), ord('a')):
        kb_emotion_override = 'angry'
        print('[KB] override → ANGRY')
        
    elif key in (ord('N'), ord('n')):
        kb_emotion_override = 'neutral'
        print('[KB] override → NEUTRAL')
        
    elif key in (ord('C'), ord('c')):
        kb_emotion_override = None
        print('[KB] override cleared')
        
    elif key == ord('2'):
        state = State.SLEEP
        sleep_hold = SLEEP_IGNORE_FRAMES 
        print('[KB] → SLEEP')


    # Read the sensors:
    vals = [s.getValue() for s in ps]
    
    #Sensor stale detection (safety)
    if vals[0] == last_ir_val:
        ir_stale_count += 1
    else:
        ir_stale_count = 0
    last_ir_val = vals[0]
    sensor_failure = ir_stale_count > 10
    if sensor_failure:
        print('[SAFETY] IR sensor stale – forcing SLEEP.')
 
    # Front distance in metres
    front_dist = ir_to_metres(vals[0])
 
    # Read camera: face detection + emotion
    face_detected, bearing, emotion = read_emotion_from_camera()
    
    # If we just pressed SLEEP, ignore face for a short window
    if sleep_hold > 0:
        sleep_hold -= 1
        face_detected = False
    
    #Update odometry
    curL = leftEnc.getValue()
    curR = rightEnc.getValue()
    dL = curL - prevL
    dR = curR - prevR
    prevL, prevR = curL, curR
    x, y, theta = update_odometry(x, y, theta, dL, dR, WHEEL_RADIUS, AXLE_LENGTH)
    
    
    #************************THINK - FSM*****************************
    # SAFETY: sensor failure → SLEEP
    if sensor_failure:
        state = State.SLEEP
 
    # SAFETY: dangerously close → BACKOFF
    elif vals[0] > IR_TOO_CLOSE or vals[7] > IR_TOO_CLOSE:
        if state != State.BACKOFF:
            print(f'[FSM] {state} → BACKOFF  (too close)')
            backoff_hold_count = 0
            state = State.BACKOFF
 
    elif state == State.SLEEP:
        set_motors(0, 0)
        continue
 
    elif state == State.SCANNING:
        scan_step_count += 1
        if scan_step_count >= SCAN_STEPS:
            scan_step_count = 0
            scan_dir *= -1
            scan_sweeps += 1
 
        if face_detected:
            print(f'[FSM] SCANNING → AWARE  (bearing={math.degrees(bearing):.1f}°)')
            state = State.AWARE
        elif scan_sweeps >= SCAN_SWEEPS_MAX:
            print('[FSM] SCANNING → SLEEP  (no face found)')
            state = State.SLEEP
 
    elif state == State.AWARE:
        if not face_detected:
            print('[FSM] AWARE → SCANNING  (face lost)')
            scan_step_count = 0 
            scan_sweeps = 0
            scan_dir = 1
            aware_hold_count = 0
            state = State.SCANNING
        else:
            aware_hold_count += 1
            if aware_hold_count >= AWARE_HOLD_STEPS:
                print('[FSM] AWARE → READ')
                read_hold_count = 0
                aware_hold_count = 0
                state = State.READ
 
    elif state == State.READ:
        if not face_detected:
            print('[FSM] READ → SCANNING')
            scan_step_count = 0
            scan_sweeps = 0
            scan_dir = 1
            state = State.SCANNING
        else:
            read_hold_count += 1
            if read_hold_count >= READ_HOLD_STEPS:
                if emotion == 'sad':
                    print('[FSM] READ → COMFORT')
                    comfort_visits += 1
                    if comfort_visits >= ADAPT_SAD_FAST_THRESHOLD:
                        adapt_frames = max(2, adapt_frames - 1)
                        print(f'[Adaptive] buffer→{adapt_frames} frames')
                    state = State.COMFORT
                elif emotion == 'happy':
                    print('[FSM] READ → PLAYFUL')
                    state = State.PLAYFUL
                elif emotion == 'angry':
                    print('[FSM] READ → BACKOFF')
                    backoff_hold_count = 0
                    state = State.BACKOFF
                else:
                    read_hold_count = 0   # neutral → keep analysing
 
    elif state == State.COMFORT:
        comfort_hold_count += 1  
        if not face_detected:
            print('[FSM] COMFORT → SCANNING')
            scan_step_count = 0 
            scan_sweeps = 0 
            scan_dir = 1
            comfort_hold_count = 0
            state = State.SCANNING
        elif comfort_hold_count >= COMFORT_MIN_STEPS:
            if emotion == 'happy':
                print('[FSM] COMFORT → PLAYFUL') 
                comfort_hold_count = 0
                state = State.PLAYFUL
            elif emotion == 'angry':
                print('[FSM] COMFORT → BACKOFF')
                comfort_hold_count = 0
                backoff_hold_count = 0 
                state = State.BACKOFF
            elif emotion == 'neutral':
                print('[FSM] COMFORT → AWARE')   
                comfort_hold_count = 0
                aware_hold_count = 0
                state = State.AWARE
            
 
    elif state == State.PLAYFUL:
        playful_hold_count += 1
        if not face_detected:
            print('[FSM] PLAYFUL → SCANNING')
            scan_step_count = 0 
            scan_sweeps = 0 
            scan_dir = 1
            playful_hold_count = 0
            state = State.SCANNING
        elif playful_hold_count >= PLAYFUL_MIN_STEPS:
            if emotion == 'sad':
                print('[FSM] PLAYFUL → COMFORT') 
                playful_hold_count = 0
                state = State.COMFORT
            elif emotion == 'angry':
                print('[FSM] PLAYFUL → BACKOFF')
                playful_hold_count = 0
                backoff_hold_count = 0 
                state = State.BACKOFF
            elif emotion == 'neutral':
                print('[FSM] PLAYFUL → AWARE')  
                playful_hold_count = 0 
                aware_hold_count = 0
                state = State.AWARE
                
 
    elif state == State.BACKOFF:
        backoff_hold_count += 1
        if backoff_hold_count >= BACKOFF_HOLD_STEPS:
            if front_dist > DIST_DETECT:
                print('[FSM] BACKOFF → SLEEP') 
                state = State.SLEEP
            elif emotion == 'sad':
                print('[FSM] BACKOFF → COMFORT')  
                state = State.COMFORT
            elif emotion == 'happy':
                print('[FSM] BACKOFF → PLAYFUL')  
                state = State.PLAYFUL
            elif emotion == 'neutral':
                print('[FSM] BACKOFF → AWARE')  
                state = State.AWARE
                aware_hold_count = 0
            else:
                backoff_hold_count = 0   # still angry, keep backing off
 
    # Detect state change
    if state != prev_state:
        audio_counter = 0
        # play audio immediately on state entry
        play_audio(state)
        prev_state = state
    
    #***************************ACT***********************************   
 
    # Increment audio counter and repeat sound while in same state
    # Repeat audio ONLY if this state has an audio file
    if AUDIO_CUES[state] is not None:
        audio_counter += 1
        if audio_counter >= AUDIO_REPEAT_STEPS:
            play_audio(state)
            audio_counter = 0
    
        
    if state == State.SLEEP:
        set_motors(SPEED_IDLE, SPEED_IDLE)
 
    elif state == State.SCANNING:
        spin = SPEED_TURN * scan_dir
        set_motors(-spin, spin)
 
    elif state == State.AWARE:
        turn = KP_VISION * bearing
        vl   = BASE_SPEED + turn
        vr   = BASE_SPEED - turn
        _, _, obstacle = obstacle_avoid(vals)
        if obstacle:
            vl, vr = -SPEED_TURN, SPEED_TURN
        set_motors(vl, vr)
 
    elif state == State.READ:
        set_motors(SPEED_IDLE, SPEED_IDLE)
 
    elif state == State.COMFORT:
        goal_x = x + 0.15 * math.cos(theta)
        goal_y = y + 0.15 * math.sin(theta)
        vl, vr, _ = goto_goal(x, y, theta, goal_x, goal_y, speed=2.0)
        _, _, obstacle = obstacle_avoid(vals)
        if obstacle:
            vl, vr = -SPEED_TURN, SPEED_TURN
        set_motors(vl, vr)
 
    elif state == State.PLAYFUL:
        _, _, obstacle = obstacle_avoid(vals)
        if obstacle:
            vl, vr = -SPEED_TURN, SPEED_TURN
        else:
            vl, vr = SPEED_CIRCLE_L, SPEED_CIRCLE_R
        set_motors(vl, vr)
 
    elif state == State.BACKOFF:
        if vals[0] > IR_OBSTACLE or vals[7] > IR_OBSTACLE:
            # obstacle cleared — stop and hold position
            set_motors(SPEED_IDLE, SPEED_IDLE)
        else:
            # still too close — keep reversing
            set_motors(SPEED_BACKOFF, SPEED_BACKOFF)
 
    # ── Debug print every 30 steps (~2 seconds) ───────────────────────
    if step % 30 == 0:
        vl_current = leftMotor.getVelocity()
        vr_current = rightMotor.getVelocity()
        print(
            f'[{step:05d}] {state:<10} '
            f'pos=({x:.2f},{y:.2f}) '
            f'motors=L:{vl_current:.2f} R:{vr_current:.2f} '
            f'face={face_detected} '
            f'emotion={emotion} ir={vals[0]:.0f}'
        )
