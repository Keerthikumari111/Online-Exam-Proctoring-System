import streamlit as st

st.set_page_config(
    page_title="Home",
    
)

st.write("# Welcome to Online Exam!")

#st.sidebar.success("Select a demo above.")

st.success(
    """
    Welcome to the Online Exam This Exam has some set of rules!!!
    """
)
st.subheader("1.Signup")
st.info("In signup page, you have to give 4 digit id and name it will create folder named {id}_{name} if the folder creation success then start camera it will give 5 sec to fit your face in camera frame after it will automatically capture!")
st.subheader("2.Login")
st.info("Once you enter login tab dont switch tab until complete full login. only if you complete ID verification and Face verification then only you can take exam!")
st.subheader("3.Online Exam")
st.info("You can see your details are name and id if you click student details and click start exam to take exam it has some rules so you should watch straighly to the camera if you see left,right,top,bottom it will automatically logout at some particular time! ")
st.subheader("4.Statistics")
st.info("It includes which warnings are you have and analytics of warnings by plots!")
