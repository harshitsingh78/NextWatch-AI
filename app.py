import streamlit as st
import pickle
import pandas as pd

# Page Configuration - Set to "wide" for premium dashboard feeling
st.set_page_config(page_title="NextWatch AI", layout="wide")

# App Header Components
st.title('🎬 NextWatch AI')
st.caption('Predictive Content Recommendation Engine | Decision Science Model')
st.markdown("---")

try:
    # Load Model Artifacts
    movies_dict = pickle.load(open('movie_dict.pkl', 'rb'))
    movies = pd.DataFrame(movies_dict)
    similarity = pickle.load(open('similarity.pkl', 'rb'))

    # Structural Grid for a cleaner control row
    col_select, col_empty = st.columns([2, 1])
    
    with col_select:
        selected_movie = st.selectbox(
            'Select or type a movie name to generate recommendations:',
            movies['title'].values
        )
        
        # Execution Button placed directly under the dropdown for minimal spacing
        trigger_btn = st.button('Generate Recommendations')

    # Recommendation Logic
    def recommend(movie_name):
        movie_index = movies[movies['title'] == movie_name].index[0]
        distances = sorted(list(enumerate(similarity[movie_index])), reverse=True, key=lambda x: x[1])
        recommended_movies = []
        for i in distances[1:6]:
            recommended_movies.append(movies.iloc[i[0]].title)
        return recommended_movies

    # Execution Action
    if trigger_btn:
        with st.spinner('Computing similarity matrices...'):
            results = recommend(selected_movie)
            
        st.markdown("---")
        st.markdown("### 🍿 Top 5 Predicted Matches:")
        st.markdown("##")

        # Display recommendations inside 5 premium horizontal columns using Native UI Cards
        grid_cols = st.columns(5)
        
        for index, name in enumerate(results):
            with grid_cols[index]:
                # Streamlit's native container creates a clean padded card effect automatically
                with st.container(border=True):
                    st.markdown(f"🥇 **Rank {index+1}**")
                    st.write(name)

except Exception as e:
    st.error(f"Error loading system artifacts: {e}")