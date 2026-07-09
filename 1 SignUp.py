import streamlit as st
import cv2
import os
import numpy as np

st.set_page_config(page_title="SignUp")

st.markdown("# SignUp ")
st.sidebar.header("ID and Face Registration")
st.info("""This Registration system has ID and Face Image Storage..!""")
inst = st.text_area("",
                   "Don't switch to other pages until finish face SignUp!!\n1. Enter your valid ID and Name\n2. Face capturing will take 5 sec",
                   height=5)


#id_entry = st.button("Enter", key="id entry")



def ID_Store(student_ID):
    global stud_id_validated
    
    stud_id_validated=""
    st.session_state['stud_id_validated'] = False
    st.session_state['student_name_validated'] = False
    
    
    id_names = os.listdir('database1')
    students_ids = [ids.split('_')[0] for ids in id_names]
    
    st.session_state['ID_Verify']=False
    Id_Reg=False
    
    if student_ID not in students_ids:
        if student_ID.isdigit() and len(student_ID) == 4:
            stud_id_validated = student_ID
            st.session_state['stud_id_validated'] = True
            Id_Reg=True
        else:
            st.warning('Student ID should be a 4-digit number.', icon="⚠️")
    else:
        st.warning('Student ID already exists. Please provide a new ID or try login.', icon="⚠️")

    return Id_Reg,stud_id_validated

def Name_Store(Id_Reg,Id,student_name):
    
    folder_path=''
    id_name_reg=False
    
    if Id_Reg:
        if student_name.isalpha():

            student_name_validated = student_name    
            folder_path = f'database1/{Id}_{student_name_validated}'
            os.makedirs(folder_path, exist_ok=True)
            st.success('Folder Created!!')

            print('In',folder_path)
            id_name_reg=True
            #student_name=None
            #Id=None
        else:
            st.warning('Student name should contain only alphabets!', icon="⚠️")
    else:
        st.warning("Please enter valid id", icon="⚠️")

    return folder_path,id_name_reg       

def Face_Registratoin(folder_path):
    #print(folder_path)
    
    cap = cv2.VideoCapture(0)
    i=50

    
    captured_frames = []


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

            if i==0:

                captured_frames.append(frame.copy())
                

                #if frames_to_capture == 0:
                    
                break

            i=i-1

    cap.release()
    cv2.destroyAllWindows()

    if folder_path is not None:
        # Specify the directory to save the frames
        save_directory = folder_path

        # Create the directory if it doesn't exist
        os.makedirs(save_directory, exist_ok=True)

        # Save the captured frames
        for idx, captured_frame in enumerate(captured_frames):
            save_path = os.path.join(save_directory, f"captured_frame_{idx + 1}.png")
            cv2.imwrite(save_path, cv2.cvtColor(captured_frame, cv2.COLOR_RGB2BGR))
            st.write(f"Frame {idx + 1} saved at: {save_path}")
try:
    global Id_Reg,Id,folder_path,student_ID,id_name_reg


    Id_Reg=False
    Id=False
    id_name_reg=False
    folder_path=False
    #st.session_state['id_name_reg']=id_name_reg

    student_ID = st.text_input("Enter Student ID:")

    if st.button('Enter', key="02451@#$"):
        Id_Reg,Id=ID_Store(student_ID)
        st.session_state['Id_Reg']=Id_Reg
        st.session_state['Id']=Id

    student_name = st.text_input('Enter Student Name:')

    if st.button('Enter', key="0245121@#$"):
        folder_path,id_name_reg=Name_Store(st.session_state['Id_Reg'],st.session_state['Id'],student_name)
        st.session_state['folder_path']=folder_path
        st.session_state['id_name_reg']=id_name_reg

    #print("ID REG",st.session_state['Id_Reg'])
    #print("ID Name REG",st.session_state['id_name_reg'])
    ##########################################
    frame_placeholder = st.empty()

    default_image = np.zeros((400, 730, 3), dtype=np.uint8)
    frame_placeholder.image(default_image, channels="RGB")

    start_cam=st.button('Start camera')


    if st.session_state['id_name_reg'] and start_cam:
        print('Out',st.session_state['folder_path'])
        Face_Registratoin(st.session_state['folder_path'])
except:
    pass