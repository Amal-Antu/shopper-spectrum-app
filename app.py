import difflib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Shopper Spectrum | E-Commerce Analytics",
    page_icon="🛒",
    layout="wide",
)

# Load Saved Models & Lookup Table (cached for fast performance)
@st.cache_resource
def load_artifacts():
    kmeans = joblib.load("kmeans_model.joblib")
    scaler = joblib.load("scaler.joblib")
    cluster_labels = joblib.load("cluster_labels.joblib")
    product_recs = joblib.load("product_recommendations.joblib")
    return kmeans, scaler, cluster_labels, product_recs


try:
    kmeans_model, scaler, cluster_labels, product_recs = load_artifacts()
    all_products = sorted(product_recs.keys())
except FileNotFoundError:
    st.error(
        "Model files not found! Ensure kmeans_model.joblib, scaler.joblib, "
        "cluster_labels.joblib, and product_recommendations.joblib are in the repository root."
    )
    st.stop()

# Segment Descriptions for Business Context
SEGMENT_INFO = {
    "High-Value": (
        "success",
        "Frequent, recent, and high-spending VIP customers. Target with loyalty perks and early access.",
    ),
    "Regular": (
        "info",
        "Steady, reliable shoppers with moderate spend and frequency. Good candidates for upselling and bundles.",
    ),
    "Occasional": (
        "warning",
        "Recent or light shoppers with lower order frequency and spend. Nurture with personalized recommendations.",
    ),
    "At-Risk": (
        "error",
        "Haven't purchased in a long time with low frequency and spend. Trigger win-back offers or reminder emails.",
    ),
}

# Sidebar Navigation
st.sidebar.title("🛒 Shopper Spectrum")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Clustering", "Recommendation"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.caption("E-Commerce Customer Segmentation & Product Recommendations")

# ==========================================
# PAGE 1: HOME
# ==========================================
if page == "Home":
    st.title("🛒 Shopper Spectrum: E-Commerce Analytics Dashboard")
    st.markdown(
        """
        Welcome to **Shopper Spectrum**—an interactive analytics application powered by
        **RFM Customer Segmentation (K-Means)** and **Item-Based Collaborative Filtering (Cosine Similarity)**.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Unique Products Indexed", f"{len(all_products):,}")
    col2.metric("Customer Segments", f"{len(cluster_labels)}")
    col3.metric("Recommendations per Item", "Top 5")

    st.markdown("---")
    st.subheader("What You Can Do Here")
    st.markdown(
        """
        - **Clustering (Customer Segmentation):** Enter a customer's **Recency**, **Frequency**, and **Monetary** values to predict whether they are *High-Value*, *Regular*, *Occasional*, or *At-Risk*.
        - **Recommendation (Product Recommender):** Type or pick any product from the catalog to instantly retrieve the **5 most similar products** based on customer co-purchase behavior.
        """
    )
    st.info("👈 Use the sidebar on the left to switch between **Clustering** and **Recommendation**.")

# ==========================================
# PAGE 2: CUSTOMER SEGMENTATION (CLUSTERING)
# ==========================================
elif page == "Clustering":
    st.title("👥 Customer Segmentation")
    st.write("Enter a customer's RFM metrics below to predict their behavioral segment.")

    recency = st.number_input(
        "Recency (days since last purchase)",
        min_value=0,
        max_value=1000,
        value=30,
        step=1,
    )
    frequency = st.number_input(
        "Frequency (number of purchases)",
        min_value=1,
        max_value=500,
        value=5,
        step=1,
    )
    monetary = st.number_input(
        "Monetary (total spend)",
        min_value=0.0,
        max_value=1000000.0,
        value=1200.00,
        step=10.0,
        format="%.2f",
    )

    if st.button("Predict Segment", type="primary"):
        # Match exact preprocessing from training: log1p -> StandardScaler -> KMeans
        input_df = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=["Recency", "Frequency", "Monetary"],
        )
        input_scaled = scaler.transform(np.log1p(input_df))
        cluster_id = int(kmeans_model.predict(input_scaled)[0])
        segment_name = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

        st.markdown("---")
        st.subheader(f"Predicted Segment: **{segment_name} Shopper**")
        st.caption(f"Assigned Cluster ID: `{cluster_id}`")

        status_type, explanation = SEGMENT_INFO.get(
            segment_name, ("info", "Customer segment predicted from RFM profile.")
        )
        getattr(st, status_type)(explanation)

# ==========================================
# PAGE 3: PRODUCT RECOMMENDER
# ==========================================
elif page == "Recommendation":
    st.title("🔍 Product Recommender")
    st.write("Enter a product name to get the top 5 similar products based on purchase history.")

    input_mode = st.radio(
        "Choose input method:",
        ["Type Product Name", "Select from Catalog Dropdown"],
        horizontal=True,
    )

    if input_mode == "Type Product Name":
        product_input = st.text_input(
            "Enter Product Name",
            value="GREEN VINTAGE SPOT BEAKER",
            placeholder="e.g., GREEN VINTAGE SPOT BEAKER",
        )
    else:
        default_idx = (
            all_products.index("GREEN VINTAGE SPOT BEAKER")
            if "GREEN VINTAGE SPOT BEAKER" in all_products
            else 0
        )
        product_input = st.selectbox("Select a Product", all_products, index=default_idx)

    if st.button("Get Recommendations", type="primary"):
        cleaned_query = product_input.strip().upper()

        if not cleaned_query:
            st.warning("Please enter a product name first.")
        elif cleaned_query in product_recs:
            st.markdown("---")
            st.subheader(f"Recommended Products for `{cleaned_query}`:")
            for rank, (rec_name, score) in enumerate(product_recs[cleaned_query], start=1):
                with st.container(border=True):
                    c1, c2 = st.columns([4, 1])
                    c1.markdown(f"**{rank}. {rec_name}**")
                    c2.markdown(f"Similarity: `{score:.2%}`")
        else:
            st.error(f"Product `{cleaned_query}` was not found in the catalog.")
            close_matches = difflib.get_close_matches(cleaned_query, all_products, n=5, cutoff=0.4)
            if close_matches:
                st.info("Did you mean one of these?")
                for match in close_matches:
                    st.write(f"- `{match}`")
