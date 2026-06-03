import streamlit as st
from sklearn import linear_model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from streamlit_option_menu import option_menu

import plotly.express as px

st.set_page_config(layout="wide")

select = option_menu(
    menu_title=None,
    options=["Home","Predict Price","About Tesla Y","About Dev"],
    orientation="horizontal"
)


df=pd.read_csv("teslay.csv")

if select == "Home":

    st.title("Tesla Y Model Price Analysis for 2024 and 2025")

    #col3, col4 = st.columns(2)
    #with col3:
    col5,col6,col7,col8 = st.columns(4)
    with col5:
        st.metric("Total colors of cars",df["color"].nunique())
    with col6:
        st.metric("Average Prices of Tesla Y Model",round(df["price"].mean(),2))
    with col7:
        st.metric("Maximum Price of Tesla Y Model",round(df["price"].max(),2))
    with col8:
        st.metric("Minimum Price of Tesla Y Model",round(df["price"].min(),2))


    col3,col4=st.columns(2)
    with col3:
        st.title("Total Value Count Color wise!")
        df2=df["color"].value_counts()
        st.dataframe(df2)

    with col4:

        st.title("Year wise (model) price trend!")

        date_year = df.groupby("year")["price"].mean().reset_index()

        fig=px.line(
            date_year,
            x="year",
            y="price",
            title="Price Trend"
        )

        st.plotly_chart(fig)

    col1,col2=st.columns(2)

    with col1:
        st.subheader("Raw Data set")
        st.dataframe(df)

    with col2:
        st.subheader("Color Wise Dataset")

        fig_price = px.bar(
            df,
            x="color",
            y="price",
            text="color",
            color="color"
        )

        st.plotly_chart(fig_price)

if select== "Predict Price":

    st.title("Predict the price of Tesla Y Model")
   

    le=LabelEncoder()

    df['color']=le.fit_transform(df['color'])

    x=df[["year","km","color"]]
    y=df.price

    # st.dataframe(x)
    # st.dataframe(y)

    model=linear_model.LinearRegression()
    model.fit(x,y)

    col9,col10=st.columns(2)
    with col9:
        st.info("by Selecting year, color, and km's")
        year=st.selectbox("Enter year:",[2020,2021,2022,2023,2024,2025,2026,2027,2028])
        km=int(st.number_input("Enter Kilometers:",min_value=6000))
        color=st.selectbox("select color",le.classes_)
        pred=st.button("Predict")


    with col10:
        col_ch=le.transform([color])[0]
        predicted_price=model.predict([[year,km,col_ch]])
        score=model.score(x,y)
        acuracy=int(score*100)
        st.metric("Accuracy of Current Model as per recent data!",acuracy,"%")
        if pred:
           
            if color:
                col_ch=le.transform([color])[0]
                predicted_price=model.predict([[year,km,col_ch]])
                st.balloons()
                score=model.score(x,y)
                acuracy=int(score*100)
                st.subheader("How accurate the predicted price is!")
                st.info(f"{acuracy}%")
                st.subheader("Here is your Predicted Price for Tesla Y")
                predic=int(predicted_price[0])
                st.info(predic)

            existing_data=pd.read_csv("teslay.csv")
            new_data=pd.DataFrame({"year":[year],"km":[km],"color":[color],"price":[predic]})
            updated_data=pd.concat([existing_data,new_data])
            updated_data.to_csv("teslay.csv",index=False)

if select == "About Tesla Y":

    st.title("About Tesla Model Y")
   
    col1, col2 = st.columns(2)

    with col1:
            st.image(
                "https://upload.wikimedia.org/wikipedia/commons/e/e8/Tesla_logo.png",
                width=150
            )

            st.image(
                "S000FTNS.jpg",
                caption="Tesla Model Y"
            )

    with col2:
            st.write("""
            ## Tesla Model Y

            Tesla Model Y is an all-electric compact SUV developed by Tesla.
            It combines high performance, advanced technology, and long-range
            battery capabilities.

            ### Key Features
            - ⚡ Fully Electric Vehicle
            - 🔋 Long Driving Range
            - 🚀 Fast Acceleration
            - 🛡️ Advanced Safety Features
            - 🤖 Autopilot Support
            - 🌍 Environment Friendly

            ### About This Project
            This Machine Learning application predicts the estimated price of a
            Tesla Model Y based on vehicle specifications such as:
            
            - Manufacturing Year
            - Battery Range
            - Mileage
            - Vehicle Condition
            - Performance Features

            The prediction is generated using a trained Machine Learning model
            to help users estimate Tesla Model Y market prices quickly and accurately.
            """)

if select == "About Dev":
    
    st.title("Project Conclusion")

    st.success("Tesla Model Y Price Prediction Project")

    st.write("""
    #### Developed by Saboora Khalil
             

    This project was developed to analyze and predict Tesla Model Y prices using Machine Learning techniques.

    #### Project Overview
    In this application, Tesla Model Y vehicle data was analyzed based on factors such as manufacturing year, mileage (KM driven), and color. After preprocessing the dataset, a Linear Regression model was trained to predict vehicle prices.

    #### Technologies Used
    - 🐍 Python
    - 📊 Pandas
    - 🤖 Scikit-Learn
    - 🌐 Streamlit
    - 📈 Plotly                       
    

    #### Key Features
    - 📊 Interactive Dashboard
    - 📈 Data Visualization
    - 🚗 Tesla Price Prediction
    - 👨‍💻 User-Friendly Interface
    - 🤖 Real-Time Machine Learning Predictions

    #### Skills Demonstrated
    - 📊 Data Analysis
    - 🤖 Machine Learning
    - 📉 Linear Regression
    - 📈 Data Visualization
    - 🌐 Streamlit App Development

    #### Final Outcome
    This project showcases my ability to build complete end-to-end Machine Learning applications, from data analysis and model training to deployment through an interactive Streamlit web application.

    Thank you for exploring my project.
    """)

    st.info("Created by Saboora Khalil | Python Data Analyst | Machine Learning Enthusiast | Python Developer")
