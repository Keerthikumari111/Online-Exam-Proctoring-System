# app.py
import streamlit as st
import pandas as pd
import plotly.express as px

def main():
    st.title("Warnings Analytics")

    # Upload CSV file
    uploaded_file = "warnings.csv"
    
    try:
        if uploaded_file is not None:
            # Load CSV data
            df = pd.read_csv(uploaded_file)

            # Unique count of Warning column
            unique_warnings1 = df['Warning'].nunique()
            unique_warnings = df['Warning'].unique()
            st.info(f"### Unique Warnings: {unique_warnings1}")
            st.warning("If Eye_Position_Right and Eye_Position_Left are must be true and if any one of head position comes true then it quit the exam or if more than one face occur in the camera it will automatically logout!!")
            st.write("")
            
            #{"Warning List": "Head_Position_Top", "Minimum Reach Count": 5, "Is Reached": "✅"},  # Example 1
            #{"Warning List": "Head_Position_Top_Left", "Minimum Reach Count": 5, "Is Reached": "❌"},  # Example 2            
            # Create a DataFrame with the specified data


            data = {
                "S_No": ["1", "2", "3", "4", "5","6","7","8","9","10","11"],
                "Warning List": ["Head_Position_Top", "Head_Position_Top_Left", "Head_Position_Top_Right", "Head_Position_Bottom", "Head_Position_Bottom_Left","Head_Position_Bottom_Right","Head_Position_Left","Head_Position_Right","Eye_Position_Right","Eye_Position_Left","Face_Count"],
                "Minimum Reach Count": ["5", "5", "5", "5", "5","5", "5", "5", "5", "5","2"],
                "Is Reached": ["❌", "❌", "❌", "❌", "❌","❌", "❌", "❌", "❌", "❌","❌"],
            }

            # Create DataFrame from data
            df_new = pd.DataFrame(data)

            # Update "Is Reached" column based on matching warnings
            df_new['Is Reached'] = df_new['Warning List'].apply(lambda x: '✅' if x in unique_warnings else '❌')

            # Display the unique warnings and the updated DataFrame
            #st.write("Unique Warnings:", unique_warnings)
            st.table(df_new.set_index('S_No'))
            
            
            
            # Bar plot of Warning counts
            st.write("### Warning Counts")
            warning_counts = df['Warning'].value_counts()
            fig_bar = px.bar(warning_counts, x=warning_counts.index, y=warning_counts.values, labels={'x': 'Warning', 'y': 'Count'})
            fig_bar.update_layout(xaxis_title='Warning', yaxis_title='Count')
            st.plotly_chart(fig_bar)

            # Pie chart of Warning distribution
            st.write("### Warning Distribution")
            fig_pie = px.pie(warning_counts, names=warning_counts.index, values=warning_counts.values, title='Warning Distribution')
            st.plotly_chart(fig_pie)
            
            # Line plot with 'Date_Time' as y-axis and 'Warning' as x-axis
            st.write("### Counts Over Time")

            # Convert 'Date_Time' column to datetime format
            df['Date_Time'] = pd.to_datetime(df['Date_Time'], format='%Y-%m-%d %H:%M:%S')

            # Create line plot
            fig_line = px.line(df, x='Date_Time', y='Warning', labels={'x': 'Date & Time', 'y': 'Warning'})

            # Customize x-axis and y-axis labels
            fig_line.update_layout(xaxis_title='Warning', yaxis_title='Date & Time')

            st.plotly_chart(fig_line)

    except Exception as e:
        st.write(e)
#        st.warning("You should complete online exam!!")
        

if __name__ == "__main__":
    main()
