#eye tracking
import cv2 as cv
import mediapipe as mp
import time
import math
import numpy as np

#eye blink
from pathlib import Path
import cv2
import time
from FaceAnalyzer import FaceAnalyzer

#head pose esimtation
import matplotlib.pyplot as plt
import pandas as pd

import pickle
import glob
import scipy.io

import threading
import csv
import streamlit as st

from datetime import datetime
import time


# def dateTime():
#     while True:
#         current_datetime = datetime.now()
#         formatted_timestamp = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
#         print(formatted_timestamp)
try:
    if st.session_state['res_flag1']:
        csv_warning="warnings.csv"
        f = open(csv_warning, "w+")
        f.close()

        csv_file_open=open(csv_warning,'w',newline='')
        writer = csv.writer(csv_file_open)

        field = ["User","Name","Date_Time","Warning","Count"]
        writer.writerow(field)
except Exception as e:
    pass


# Constants
EXAM_DURATION = 2 * 60 * 60  # Set the exam duration in seconds (e.g., 1 hour)

# variables 
frame_counter =0
CEF_COUNTER =0
TOTAL_BLINKS =0

# Global variables
left_eye_count = 0
right_eye_count = 0
eye_tracking_flag = False

top_count=0
bottom_count=0
right_count=0
left_count=0
top_left_count=0
top_right_count=0
bottom_left_count=0
bottom_right_count=0
head_pos_flag=False

# constants
CLOSED_EYES_FRAME =3
FONTS =cv2.FONT_HERSHEY_COMPLEX

# face bounder indices 
FACE_OVAL=[ 10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103,67, 109]

# lips indices for Landmarks
LIPS=[ 61, 146, 91, 181, 84, 17, 314, 405, 321, 375,291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,185, 40, 39, 37,0 ,267 ,269 ,270 ,409, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78 ]
LOWER_LIPS =[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
UPPER_LIPS=[ 185, 40, 39, 37,0 ,267 ,269 ,270 ,409, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78] 
# Left eyes indices 
LEFT_EYE =[ 362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385,384, 398 ]
LEFT_EYEBROW =[ 336, 296, 334, 293, 300, 276, 283, 282, 295, 285 ]

# right eyes indices
RIGHT_EYE=[ 33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161 , 246 ]  
RIGHT_EYEBROW=[ 70, 63, 105, 66, 107, 55, 65, 52, 53, 46 ]

map_face_mesh = mp.solutions.face_mesh
# camera object 
#vid='test.mp4'

#===================================eye blink===============================================


# Build a window
#cv2.namedWindow('Eye processing', flags=cv2.WINDOW_NORMAL)
#cv2.resizeWindow('Eye processing', (640,480))
# FPS processing
prev_frame_time = time.time()
curr_frame_time = time.time()

# Prepare perclos buffers
short_perclos_buffer = []
long_perclos_buffer = []
short_perclos_ready = False
long_perclos_ready = False

# Build face analyzer
fa = FaceAnalyzer(max_nb_faces=1)
#========================================eye blink==========================================

#========================================head pose==========================================
model = pickle.load(open('./model.pkl', 'rb'))

cols = []
for pos in ['nose_', 'forehead_', 'left_eye_', 'mouth_left_', 'chin_', 'right_eye_', 'mouth_right_']:
    for dim in ('x', 'y'):
        cols.append(pos+dim)

def extract_features(img, face_mesh):
    NOSE = 1
    FOREHEAD = 10
    LEFT_EYE = 33
    MOUTH_LEFT = 61
    CHIN = 199
    RIGHT_EYE = 263
    MOUTH_RIGHT = 291

    result = face_mesh.process(img)
    face_features = []
    
    if result.multi_face_landmarks != None:
        for face_landmarks in result.multi_face_landmarks:
            for idx, lm in enumerate(face_landmarks.landmark):
                if idx in [FOREHEAD, NOSE, MOUTH_LEFT, MOUTH_RIGHT, CHIN, LEFT_EYE, RIGHT_EYE]:
                    face_features.append(lm.x)
                    face_features.append(lm.y)

    return face_features

def normalize(poses_df):
    normalized_df = poses_df.copy()
    
    for dim in ['x', 'y']:
        # Centerning around the nose 
        for feature in ['forehead_'+dim, 'nose_'+dim, 'mouth_left_'+dim, 'mouth_right_'+dim, 'left_eye_'+dim, 'chin_'+dim,
                        'right_eye_'+dim]:
            normalized_df[feature] = poses_df[feature] - poses_df['nose_'+dim]
        
        
        # Scaling
        diff = normalized_df['mouth_right_'+dim] - normalized_df['left_eye_'+dim]
        for feature in ['forehead_'+dim, 'nose_'+dim, 'mouth_left_'+dim, 'mouth_right_'+dim, 'left_eye_'+dim, 'chin_'+dim,
                        'right_eye_'+dim]:
            normalized_df[feature] = normalized_df[feature] / diff
    
    return normalized_df

def draw_axes(img, pitch, yaw, roll, tx, ty, size=50):
    yaw = -yaw
    rotation_matrix = cv2.Rodrigues(np.array([pitch, yaw, roll]))[0].astype(np.float64)
    axes_points = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0]
    ], dtype=np.float64)
    axes_points = rotation_matrix @ axes_points
    axes_points = (axes_points[:2, :] * size).astype(int)
    axes_points[0, :] = axes_points[0, :] + tx
    axes_points[1, :] = axes_points[1, :] + ty
    
    new_img = img.copy()
    cv2.line(new_img, tuple(axes_points[:, 3].ravel()), tuple(axes_points[:, 0].ravel()), (255, 0, 0), 3)    
    cv2.line(new_img, tuple(axes_points[:, 3].ravel()), tuple(axes_points[:, 1].ravel()), (0, 255, 0), 3)    
    cv2.line(new_img, tuple(axes_points[:, 3].ravel()), tuple(axes_points[:, 2].ravel()), (0, 0, 255), 3)
    return new_img

face_mesh = mp.solutions.face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
#===============================================head pose=================================================

# landmark detection function 
def landmarksDetection(img, results, draw=False):
    img_height, img_width= img.shape[:2]
    # list[(x,y), (x,y)....]
    mesh_coord = [(int(point.x * img_width), int(point.y * img_height)) for point in results.multi_face_landmarks[0].landmark]
    if draw :
        [cv2.circle(img, p, 2, (0,255,0), -1) for p in mesh_coord]

    # returning the list of tuples for each landmarks 
    return mesh_coord

# Euclaidean distance 
def euclaideanDistance(point, point1):
    x, y = point
    x1, y1 = point1
    distance = math.sqrt((x1 - x)**2 + (y1 - y)**2)
    return distance


# Eyes Extrctor function,
def eyesExtractor(img, right_eye_coords, left_eye_coords):
    # converting color image to  scale image 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # getting the dimension of image 
    dim = gray.shape

    # creating mask from gray scale dim
    mask = np.zeros(dim, dtype=np.uint8)

    # drawing Eyes Shape on mask with white color 
    cv2.fillPoly(mask, [np.array(right_eye_coords, dtype=np.int32)], 255)
    cv2.fillPoly(mask, [np.array(left_eye_coords, dtype=np.int32)], 255)

    # showing the mask 
    # cv.imshow('mask', mask)
    
    # draw eyes image on mask, where white shape is 
    eyes = cv2.bitwise_and(gray, gray, mask=mask)
    # change black color to gray other than eys 
    # cv.imshow('eyes draw', eyes)
    eyes[mask==0]=155
    
    # getting minium and maximum x and y  for right and left eyes 
    # For Right Eye 
    r_max_x = (max(right_eye_coords, key=lambda item: item[0]))[0]
    r_min_x = (min(right_eye_coords, key=lambda item: item[0]))[0]
    r_max_y = (max(right_eye_coords, key=lambda item : item[1]))[1]
    r_min_y = (min(right_eye_coords, key=lambda item: item[1]))[1]

    # For LEFT Eye
    l_max_x = (max(left_eye_coords, key=lambda item: item[0]))[0]
    l_min_x = (min(left_eye_coords, key=lambda item: item[0]))[0]
    l_max_y = (max(left_eye_coords, key=lambda item : item[1]))[1]
    l_min_y = (min(left_eye_coords, key=lambda item: item[1]))[1]

    # croping the eyes from mask 
    cropped_right = eyes[r_min_y: r_max_y, r_min_x: r_max_x]
    cropped_left = eyes[l_min_y: l_max_y, l_min_x: l_max_x]

    # returning the cropped eyes 
    return cropped_right, cropped_left

# Eyes Postion Estimator 
def positionEstimator(cropped_eye):
    # getting height and width of eye 
    h, w =cropped_eye.shape
    
    if h>0 and w>0:
        # remove the noise from images
        gaussain_blur = cv2.GaussianBlur(cropped_eye, (9,9),0)
        median_blur = cv2.medianBlur(gaussain_blur, 3)

        # applying thrsholding to convert binary_image
        ret, threshed_eye = cv2.threshold(median_blur, 130, 255, cv2.THRESH_BINARY)

        # create fixd part for eye with 
        piece = int(w/3) 

        # slicing the eyes into three parts 
        right_piece = threshed_eye[0:h, 0:piece]
        center_piece = threshed_eye[0:h, piece: piece+piece]
        left_piece = threshed_eye[0:h, piece +piece:w]

        # calling pixel counter function
        eye_position, color = pixelCounter(right_piece, center_piece, left_piece)

        return eye_position, color 

# creating pixel counter function 
def pixelCounter(first_piece, second_piece, third_piece):
    # counting black pixel in each part 
    right_part = np.sum(first_piece==0)
    center_part = np.sum(second_piece==0)
    left_part = np.sum(third_piece==0)
    # creating list of these values
    eye_parts = [right_part, center_part, left_part]

    # getting the index of max values in the list 
    max_index = eye_parts.index(max(eye_parts))
    pos_eye ='' 
    if max_index==0:
        pos_eye="RIGHT"
        color=[(255, 0, 0), (0, 255, 0)]
    elif max_index==1:
        pos_eye = 'CENTER'
        color = [(255, 255, 0), (255, 165, 0)]
    elif max_index ==2:
        pos_eye = 'LEFT'
        color = [(128, 128, 128), (0, 255, 255)]
    else:
        pos_eye="Closed"
        color = [(128, 128, 128), (0, 255, 255)]
    return pos_eye, color

def head_pose(frame,csv_formatted_timestamp):
    global top_count,bottom_count,right_count,left_count,top_left_count,top_right_count,bottom_left_count,bottom_right_count,head_pos_flag

    img = cv2.flip(frame, 1)
    img_h, img_w, img_c = img.shape
    text = ''


    face_features = extract_features(img, face_mesh)
    if len(face_features):
        face_features_df = pd.DataFrame([face_features], columns=cols)
        face_features_normalized = normalize(face_features_df)
        pitch_pred, yaw_pred, roll_pred = model.predict(face_features_normalized).ravel()
        nose_x = face_features_df['nose_x'].values * img_w
        nose_y = face_features_df['nose_y'].values * img_h
        img = draw_axes(img, pitch_pred, yaw_pred, roll_pred, nose_x, nose_y)

        if pitch_pred > 0.3:
            text = 'Top'
            top_count+=1
            #print([User,Name, "Head_Position_Top", "1"])
            writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Top", "1"])
            if yaw_pred > 0.3:
                text = 'Top Left'
                top_left_count+=1
                #print([User,Name, "Head_Position_Top_Left", "1"])
                writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Top_Left", "1"])
            elif yaw_pred < -0.3:
                text = 'Top Right'
                top_right_count+=1
                #print([User,Name, "Head_Position_Top_Right", "1"])
                writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Top_Right", "1"])
        elif pitch_pred < -0.3:
            text = 'Bottom'
            bottom_count+=1
            #print([User,Name, "Head_Position_Bottom", "1"])
            writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Bottom", "1"])
            if yaw_pred > 0.3:
                text = 'Bottom Left'
                bottom_left_count+=1
                #print([User,Name, "Head_Position_Bottom_Left", "1"])
                writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Bottom_Left", "1"])
            elif yaw_pred < -0.3:
                text = 'Bottom Right'
                bottom_right_count+=1
                #print([User,Name, "Head_Position_Bottom_Right", "1"])
                writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Bottom_Right", "1"])
        elif yaw_pred > 0.3:
            text = 'Left'
            left_count+=1
            #print([User,Name, "Head_Position_Left", "1"])
            writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Left", "1"])
        elif yaw_pred < -0.3:
            text = 'Right'
            right_count+=1
            #print([User,Name, "Head_Position_Right", "1"])
            writer.writerow([User,Name,csv_formatted_timestamp, "Head_Position_Right", "1"])
        else:
            text = 'Forward'
        if top_count>=5 or bottom_count>=5 or right_count>=5 or left_count>=5 or top_left_count>=5 or top_right_count>=5 or bottom_left_count>=5 or bottom_right_count>=5:
            head_pos_flag=True
            #writer.writerow([User,Name, "Head_Position_Change", "1"])


    cv2.putText(frame, text, (25, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 32, 0), 2)
                
    return head_pos_flag

def eye_tracking(frame,csv_formatted_timestamp):
    global left_eye_count, right_eye_count, eye_tracking_flag

    results  = face_mesh.process(frame)
    if results.multi_face_landmarks:
        mesh_coords = landmarksDetection(frame, results, False)

        right_coords = [mesh_coords[p] for p in RIGHT_EYE]
        left_coords = [mesh_coords[p] for p in LEFT_EYE]
        crop_right, crop_left = eyesExtractor(frame, right_coords, left_coords)

        try:
            eye_position, color = positionEstimator(crop_right)
             # Right Eye Text
            text1 = f'R eye: {eye_position}'
            text_size = cv2.getTextSize(text1, FONTS, 1.0, 2)[0]
            cv2.putText(frame, text1, (40, 220), FONTS, 1.0, color[1], 2)
            #frame_placeholder.image(frame, channels="RGB")

            eye_position_left, color = positionEstimator(crop_left)
            text2 = f'L eye: {eye_position_left}'
            text_size = cv2.getTextSize(text2, FONTS, 1.0, 2)[0]
            cv2.putText(frame, text2, (40, 320), FONTS, 1.0, color[1], 2)
            
            
            
            # Update eye count based on the eye position
            if eye_position == 'RIGHT' and eye_position_left == 'RIGHT':
                right_eye_count += 1
                #print([User,Name, "Eye_Position_Right", "1"])
                #print(writer)
               
                writer.writerow([User,Name,csv_formatted_timestamp, "Eye_Position_Right", "1"])
               
                
            elif eye_position == 'LEFT' and eye_position_left == 'LEFT':
                left_eye_count += 1
                #print([User,Name, "Eye_Position_Left", "1"])
                writer.writerow([User,Name,csv_formatted_timestamp, "Eye_Position_Left", "1"])

            #print(right_eye_count,left_eye_count)
            # Check if both eye counts reach 5
            if right_eye_count >= 5 and left_eye_count >= 5:
                eye_tracking_flag = True
            else:
                eye_tracking_flag = False
                
        except Exception as e:
            pass
        
    return eye_tracking_flag

# Blinks counter
n_blinks = 0
def eye_blink(frame):
    
    global n_blinks
    
    fa.process(frame)
    #Now if we find a face
    if fa.nb_faces==1:
        # Computes eyes opening level and blinks
        left_eye_opening, right_eye_opening, is_blink, last_blink_duration = fa.faces[0].process_eyes(frame,
                                                                                                      detect_blinks=True,
                                                                                                      blink_th=0.35) 
        #, normalize=True
        if is_blink:
            cv2.putText(frame, f"Blinking : {n_blinks}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0),4)
            
            #print(f"Blinking : {n_blinks}")
            n_blinks += 1
        else:
            cv2.putText(frame, f"Blinking : {n_blinks}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0),2)
            
    else:
        pass
    
    #n_blinks=0
def multi_face_detection(frame,csv_formatted_timestamp):
    multi_face_detect_flag=False    
    # Build face analyzer
    fa_new = FaceAnalyzer(max_nb_faces=3)
    fa_new.process(frame)
    face_count=fa_new.nb_faces
    
    cv2.putText(frame, f"Face Count: {face_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    if face_count>1:
        
        writer.writerow([User,Name,csv_formatted_timestamp, "Face_Count",face_count])
        multi_face_detect_flag=True
        
    return multi_face_detect_flag        


    
#vid='office2.mp4'        
camera = cv2.VideoCapture(0)

#with map_face_mesh.FaceMesh(min_detection_confidence =0.5, min_tracking_confidence=0.5) as face_mesh:

# starting time here 
start_time = time.time()


def process_frame(frame,remaining_time,csv_formatted_timestamp):
    global frame_counter
    frame_counter += 1

    # Resizing frame
    frame = cv2.resize(frame, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    frame_height, frame_width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Head pose processing
    head_pos_flag = head_pose(frame,csv_formatted_timestamp)

    # Eye tracking processing
    eye_tracking_flag = eye_tracking(frame,csv_formatted_timestamp)

    # Eye blink processing
    eye_blink_frame = eye_blink(frame)
    
    multi_face_flag = multi_face_detection(frame,csv_formatted_timestamp)
    
    cv2.putText(frame, f"Time: {remaining_time}", (frame.shape[1] - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    
    if eye_tracking_flag:
        eye_tracking_flag=eye_tracking_flag
        #print("eye_tracking 5 times",eye_tracking_flag)
        
    if head_pos_flag:
        head_pos_flag=head_pos_flag
        #print("head_pos_5 times",head_pos_flag)
    if multi_face_flag:
        multi_face_flag=multi_face_flag
    #frame_placeholder.image(frame)
    # Show the output
    cv2.imshow('Monitoring', frame)

   
    key = cv2.waitKey(2)
    
    if key == ord('q') or key == ord('Q'):
        cv2.destroyAllWindows()
        camera.release()
        
    return eye_tracking_flag,head_pos_flag,multi_face_flag


stop_threads = threading.Event()
global csv_formatted_timestamp
def frame_capture():
    global frame
     
        
    while camera.isOpened() and not stop_threads.is_set():
        ret, frame = camera.read()
        
        if ret:
            current_datetime = datetime.now()
            csv_formatted_timestamp = current_datetime.strftime("%Y-%m-%d %H:%M:%S")

            elapsed_time = time.time() - start_time
            time.time()
            remaining_seconds = max(0, EXAM_DURATION - int(elapsed_time))

            hours, remainder = divmod(remaining_seconds, 3600)
            minutes, seconds = divmod(remainder, 60)

            formatted_time = f"{hours:02}:{minutes:02}:{seconds:02}"
            #print(formatted_time)
            
            eye_tracking_flag,head_pos_flag,multi_face_flag=process_frame(frame,formatted_time,csv_formatted_timestamp)
            
            if elapsed_time >= EXAM_DURATION:
                st.error("Exam time limit reached. Closing the camera.")
                stop_threads.set()
                
                
            if (eye_tracking_flag and head_pos_flag) or multi_face_flag:
                #st.error("Due to warnings this exam automatically cancelled", icon="🚨")
                print("eye tracked minimum 5 times warning",eye_tracking_flag)
                print("head position tracked minimum 5 times warning",head_pos_flag)
                csv_file_open.close()
                break
        else:
            print("No Video Found!!")
            
            break        
#test
# st.write(st.session_state['res_flag1'])
# st.write(st.session_state['stud_name'])
# st.write(st.session_state['ID'])

#User = None
#Name = None


#global frame_placeholder
# frame_placeholder = st.empty()
# default_image = np.ones((50, 700, 3), dtype=np.uint8) * [144, 238, 144]
# frame_placeholder.image(default_image)

st.title("Online Exam Portal")

if 'button_clicked' not in st.session_state:
    st.session_state['button_clicked'] = False

def callback():
    st.session_state.button_clicked=True

stud_details=st.button("Student_Details",key="stud_det",on_click=callback)

try:
    global User,Name
    User=st.session_state['ID']
    Name=st.session_state['stud_name']

    if st.session_state['res_flag1'] and (st.session_state.button_clicked or stud_details):
        st.success(f"  Student_Name  :  {Name}   |  Student ID  :  {User}  ")
    if not st.session_state['res_flag1'] and (st.session_state.button_clicked or stud_details):    
        st.error("")
except Exception as e:
    pass
start_exam=st.button("Start Exam",key="start_exam")


try: 
    
    print(st.session_state['res_flag1'])
    #User="1001"
    #Name="Sabari"
    if st.session_state['res_flag1'] and start_exam:
        # Start the frame capture thread
        frame_thread = threading.Thread(target=frame_capture)
        process_frame_thread=threading.Thread(target=process_frame)
        blink_thread=threading.Thread(target=eye_blink)
        eye_tracking_thread=threading.Thread(target=eye_tracking)
        head_pose_thread=threading.Thread(target=head_pose)
        multi_face_detect=threading.Thread(target=multi_face_detection)
        #datTime_thread=threading.Thread(target=dateTime)
        
        frame_thread.start()
        process_frame_thread.start()
        blink_thread.start()
        eye_tracking_thread.start()
        head_pose_thread.start()
        multi_face_detect.start()
        #datTime_thread.start()

        # Wait for the thread to finish
        frame_thread.join()
        process_frame_thread.join()
        blink_thread.join()
        eye_tracking_thread.join()
        head_pose_thread.join()
        multi_face_detect.join()
        #datTime_thread.join()
        
        st.session_state['res_flag1']=False
    if not st.session_state['res_flag1']:
        #st.error("Due to warnings this exam automatically cancelled", icon="🚨")
        st.error("Please verify login!!")

except Exception as e:
    st.info('Once you Login, Then we can start exam!', icon="ℹ️")
    
    #st.write("Once you Login, Then we can start exam!")
