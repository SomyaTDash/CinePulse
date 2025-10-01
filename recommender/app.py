import streamlit as st
from content.content_recommender import recommend

st.title("🎬 CinePulse Movie Recommender")
st.write("Get personalized movie recommendations based on your favorite title!")

# Input movie
movie_name = st.text_input("Enter a movie/show title:")

if st.button("Recommend"):
    if movie_name:
        results = recommend(movie_name, top_n=5)
        st.write("### Recommended Movies:")
        for r in results:
            st.write("- ", r)
    else:
        st.warning("Please enter a movie name.")
