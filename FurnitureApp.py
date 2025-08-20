import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load the dataset
@st.cache_data
def load_data():
    df = pd.read_csv('ikea_data.csv')
    df['short_description'] = df['short_description'].fillna('')
    df['combined_features'] = df['category'] + ' ' + df['short_description']
    return df


df = load_data()

# Get unique categories for the dropdown
unique_categories = sorted(df['category'].unique())


# Compute TF-IDF matrix
@st.cache_data
def compute_tfidf(df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    return tfidf, tfidf_matrix


tfidf, tfidf_matrix = compute_tfidf(df)
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


# Recommendation function
def recommend_items_by_category_and_price(category: str, price_min: float, price_max: float,
                                          num_recommendations: int = 5):
    filtered_df = df[(df['category'].str.lower() == category.lower()) &
                     (df['price'] >= price_min) &
                     (df['price'] <= price_max)]

    if filtered_df.empty:
        st.warning("No items found in the specified category and price range.")
        return pd.DataFrame()

    # Compute similarity matrix for the filtered subset
    filtered_indices = filtered_df.index.tolist()
    filtered_cosine_sim = cosine_sim[filtered_indices, :][:, filtered_indices]

    # Choose a random item from the filtered subset as the basis for recommendations
    idx = filtered_indices[0]  # Can modify to pick a specific item if needed

    sim_scores = list(enumerate(filtered_cosine_sim[0]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get indices of the top `num_recommendations` similar items (excluding itself)
    sim_item_indices = [filtered_indices[i[0]] for i in sim_scores[1:num_recommendations + 1]]

    # Return recommended items
    return df.iloc[sim_item_indices][['item_id', 'name', 'link', 'short_description']]


# Streamlit UI
st.title("Office Furniture Recommendation System")

# Dropdown for Category Selection
category_input = st.selectbox("Select a category:", unique_categories)

# Sliders for Price Range
price_min, price_max = st.slider(
    "Select the price range:",
    min_value=0.0,
    max_value=5000.0,
    value=(0.0, 1000.0)
)

# Slider for Number of Recommendations
num_recommendations = st.slider("Number of recommendations:", min_value=1, max_value=10, value=5)

# Recommendation Button
if st.button("Get Recommendations"):
    recommendations = recommend_items_by_category_and_price(category_input, price_min, price_max, num_recommendations)

    if not recommendations.empty:
        st.subheader("Recommended Items:")
        for _, row in recommendations.iterrows():
            st.write(f"**{row['name']}**")
            st.write(f"Description: {row['short_description']}")
            st.write(f"[View Item]({row['link']})")
            st.write("---")
