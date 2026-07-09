import threading
import streamlit as st
import cv2
from PIL import Image
from deepface import DeepFace
import os
from datetime import datetime
import random
import numpy as np
#from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import time

st.set_page_config(page_title="Login")

st.markdown("# Login ")
st.sidebar.header("Login System 2A")
st.write(
    """This Login system has ID verification and Face Verification!"""
)
inst=st.text_area("","Don't switch other pages until finish face login!!\n1.Enter your valid ID \n2.Face verification give 5 seconds to fit your face in camera",height=5)
#font_css="""<style>div[class*="stTextArea"] label p { font-size:26px;color:red;}</style>"""
#st.write(font_css,unsafe_allow_html=True)
def face_prediction1(frame, metric, model, id_db_folder_name, stud_name):
    
    global res_flag
    res = ''
    
    backends = ['opencv', 'ssd', 'dlib', 'mtcnn', 'retinaface', 'mediapipe', 'yolov8', 'yunet', 'fastmtcnn']

    id_db_dir = os.path.join('database1', id_db_folder_name)
    try:
        face_objs = DeepFace.extract_faces(img_path=frame, target_size=(224, 224), detector_backend=backends[4])
        types = bool(face_objs)
        dis = []
        images_of_student = os.listdir(id_db_dir)
        for img in images_of_student:
            
            result1 = DeepFace.verify(img1_path=frame, img2_path=os.path.join(id_db_dir, img),distance_metric=metric,
                                      model_name=model, enforce_detection=False)
            dis.append(result1['distance'])

        min_val = min(dis)
        ind_of_min_dis_val = dis.index(min_val)

        if min_val < 0.7:
            res = f"Welcome to online exam {stud_name.upper()}!!"
            res_flag=True
        else:
            res = "Unknown Person!!"
            res_flag=False

    except Exception as e:
        res = "No face detected!!"
        res_flag=False
        dis=""
        images_of_student=""

    return res, dis, images_of_student,res_flag


def video_capture_thread(login_auth,id_db_folder_name, stud_name):
    #cap = cv2.VideoCapture(r'C:\Users\gts\Downloads\office3.mp4')
    cap = cv2.VideoCapture(0)
    i=50
    while True:
        
        ret, frame = cap.read()
        
        if not ret:
            st.write("No video found!!")
            break
        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            #st.write(frame)
            # Display the frame
            font=cv2.FONT_HERSHEY_SIMPLEX
            fontScale=2
            color=(50,255,50)
            thickness=2
            if i%10 == 0:
                i1=i/10
            frame=cv2.putText(frame,str(i1).split('.')[0],(100,100),font,fontScale,color,thickness,cv2.LINE_AA)
            frame_placeholder.image(frame, channels="RGB")
            #st.write(frame)

            #st.write("Please wait!!")
            #st.write("i",i)
            # st.write(id_db_folder_name)
            # st.write(stud_name)
            
            if i==0:
                with st.spinner('Please wait...'):
                    face_res_val, db, images_of_student,res_flag = face_prediction1(frame, metrics[2], models[2], id_db_folder_name,
                                                                       stud_name)
                    if res_flag:
                        st.success(face_res_val)
                        st.info("Please go to Online Exam page and start the exam!") 
                    else:
                        st.error(face_res_val)
                    res_flag=res_flag
                return res_flag
                break
            #st.write(db)
            #st.write(images_of_student)
            login_auth=False  
            i=i-1
          
    cap.release()
    cv2.destroyAllWindows()
    
def id_verification(id_names):
    #print('res_flag1')
    global stud_name, id_res,ID
    id_res = ""
    stud_name = None

    ID = st.text_input("Enter Your Registered ID:")

    id_db_folder_name = None  # Initialize the variable outside the loop
    login_auth = False
    i = 0
    for ids in id_names:
        if ID == ids.split('_')[0]:
            stud_name = ids.split('_')[1]
            id_db_folder_name = id_names[i]
            login_auth = True
        i += 1
    
    if 'Entry_button_clicked' not in st.session_state:
        st.session_state['Entry_button_clicked'] = False

    def Entry_callback():
        st.session_state.Entry_button_clicked=True
        
    if st.button('Enter', key="001@#$",on_click=Entry_callback) or st.session_state.Entry_button_clicked:
        if login_auth:
            id_res = "ID verification successful!!"
        else:
            id_res = "ID is not verified!!"
    return id_res, id_db_folder_name, login_auth, stud_name

models = ["VGG-Face", "Facenet", "Facenet512", "OpenFace", "DeepFace", "DeepID", "ArcFace", "Dlib", "SFace"]
metrics = ["cosine", "euclidean", "euclidean_l2"]

# Load your database
id_names = os.listdir('database1')
# Streamlit UI
st.title("Face Recognition and ID Verification")

global login_auth
id_res, id_db_folder_name, login_auth, stud_name = id_verification(id_names)
try: 
    if login_auth:
        st.success(id_res)
    else:
        st.error(id_res)
except Exception as e:
    pass
st.session_state['stud_name']=stud_name
st.session_state['ID']=ID

# Initialize Streamlit elements
frame_placeholder = st.empty()
start_camera = st.button('Start Camera', key='start_cam')
default_image = np.zeros((400, 730, 3), dtype=np.uint8)
frame_placeholder.image(default_image, channels="RGB")
#Capture = st.button("Capture Face", key="cap_face")
#stop = st.button("Stop", key="stop_button")

# if login_auth: 
#     st.success("ID Login : Success")
# else: 
#     st.warning("ID Login : Waiting")

# if res_flag:                                 
#     st.write("Face Login : Success")
# else:
#     st.warning("Face Login : Waiting")       
                                
                              
#global res_flag

#res_flag=False
#global res_flag1
global res_flag1
res_flag1 = False

# def display_login_status(label, success_flag):
#     if success_flag:
#         st.success(f"{label} Login: Success")
#     else:
#         st.warning(f"{label} Login: Waiting")

# Display login status
#display_login_status("ID", login_auth)
#display_login_status("Face", res_flag1)  


if login_auth and start_camera:
    
    #nonlocal res_flag
    
    res_flag1=video_capture_thread(login_auth,id_db_folder_name, stud_name)
    
    #res_flag1=res_flag
    #res_flag1 = True
    #st.write("result flag :",res_flag1)
    #st.write("result flag :",res_flag1)
    st.session_state['res_flag1']=res_flag1
    
    

        
#print("before",res_flag1)

# strt = st.button("Online Exam", key= 'online')

# next_module=False
# if(strt== True):
#     #print(res_flag1)
#     if(st.session_state['res_flag1']==True):
#         st.write("next module")
        
#         next_module=True
#     else:
#         st.warning("Please Verify your face")
        #st.write("Please Verify your face")
        
#    if res_flag2 :    
#        st.write("next module")
#    else:    
#        st.write("Please Verify your face")

if not login_auth and start_camera:
    st.warning("Please Verify ID!!")
#============================================    

