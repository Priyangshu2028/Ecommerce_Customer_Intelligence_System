
import os
import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="E-Commerce Customer Intelligence",
    page_icon="🛍️",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #172554;
}
.subtitle {
    color: #64748b;
    font-size: 15px;
    margin-bottom: 25px;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
.footer {
    text-align: center;
    color: #64748b;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    dashboard = pd.read_csv(
        os.path.join(DATA_DIR, "dashboard_summary.csv")
    )

    monthly_revenue = pd.read_csv(
        os.path.join(DATA_DIR, "monthly_revenue.csv")
    )

    rfm = pd.read_csv(
        os.path.join(DATA_DIR, "customer_rfm.csv")
    )

    product_lookup = pd.read_csv(
        os.path.join(DATA_DIR, "product_lookup.csv")
    )

    return dashboard, monthly_revenue, rfm, product_lookup


# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    kmeans = joblib.load(
        os.path.join(MODEL_DIR, "kmeans_model.pkl")
    )

    scaler = joblib.load(
        os.path.join(MODEL_DIR, "scaler.pkl")
    )

    purchase_matrix_sparse = joblib.load(
        os.path.join(MODEL_DIR, "purchase_matrix_sparse.pkl")
    )

    product_codes = joblib.load(
        os.path.join(MODEL_DIR, "product_codes.pkl")
    )

    customer_id_to_index = joblib.load(
        os.path.join(MODEL_DIR, "customer_id_to_index.pkl")
    )

    return (
        kmeans,
        scaler,
        purchase_matrix_sparse,
        product_codes,
        customer_id_to_index
    )


# ==========================================
# LOAD APPLICATION RESOURCES
# ==========================================

try:

    dashboard, monthly_revenue, rfm, product_lookup = load_data()

    (
        kmeans,
        scaler,
        purchase_matrix_sparse,
        product_codes,
        customer_id_to_index
    ) = load_models()

except Exception as e:

    st.error("Unable to load application data or models.")
    st.exception(e)
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🛍️ E-Commerce Customer Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Customer Analytics | RFM Segmentation | '
    'Machine Learning | Personalized Product Recommendations</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Customer Segmentation",
        "Product Recommendations"
    ]
)


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("Business Overview")

    summary = dashboard.iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{int(summary['Total Customers']):,}"
    )

    col2.metric(
        "Total Products",
        f"{int(summary['Total Products']):,}"
    )

    col3.metric(
        "Total Revenue",
        f"£{summary['Total Revenue']:,.0f}"
    )

    col4.metric(
        "Total Orders",
        f"{int(summary['Total Orders']):,}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Segment Distribution")

        segment_counts = rfm["Customer_Segment"].value_counts()

        st.bar_chart(segment_counts)

    with col2:

        st.subheader("Revenue by Customer Segment")

        revenue_segment = (
            rfm.groupby("Customer_Segment")["Monetary"]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(revenue_segment)

    st.divider()

    st.subheader("Monthly Revenue Trend")

    monthly = monthly_revenue.copy()

    monthly["Month"] = monthly["Month"].astype(str)

    st.line_chart(
        monthly.set_index("Month")["Revenue"]
    )


# ==========================================
# CUSTOMER SEGMENTATION
# ==========================================

elif page == "Customer Segmentation":

    st.subheader("Customer Segmentation")

    st.write(
        "Analyze customer purchasing behavior using "
        "Recency, Frequency and Monetary analysis."
    )

    st.subheader("Customer Segment Summary")

    segment_summary = (
        rfm.groupby("Customer_Segment")
        .agg(
            Customers=("Customer ID", "count"),
            Average_Recency=("Recency", "mean"),
            Average_Frequency=("Frequency", "mean"),
            Total_Revenue=("Monetary", "sum")
        )
        .reset_index()
    )

    segment_summary["Total_Revenue"] = (
        segment_summary["Total_Revenue"].map(
            lambda x: f"£{x:,.2f}"
        )
    )

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Search Customer")

    customer_id = st.number_input(
        "Enter Customer ID",
        min_value=0,
        step=1
    )

    if st.button("Analyze Customer"):

        customer = rfm[
            pd.to_numeric(rfm["Customer ID"], errors="coerce")
            == customer_id
        ]

        if not customer.empty:

            customer = customer.iloc[0]

            st.success("Customer found!")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Recency",
                f"{int(customer['Recency'])} days"
            )

            col2.metric(
                "Frequency",
                int(customer["Frequency"])
            )

            col3.metric(
                "Monetary",
                f"£{customer['Monetary']:,.2f}"
            )

            st.write(
                f"**Customer Segment:** {customer['Customer_Segment']}"
            )

            if "Cluster_Segment" in customer.index:

                st.write(
                    f"**ML Cluster:** {customer['Cluster_Segment']}"
                )

            st.write(
                f"**RFM Score:** {customer['RFM_Score']}"
            )

        else:

            st.error("Customer ID not found.")


# ==========================================
# PRODUCT RECOMMENDATIONS
# ==========================================

elif page == "Product Recommendations":

    st.subheader("Personalized Product Recommendations")

    st.write(
        "Discover products a customer may like "
        "using collaborative filtering."
    )

    customer_id = st.number_input(
        "Enter Customer ID",
        min_value=0,
        step=1,
        key="recommend_customer"
    )

    if st.button("Generate Recommendations"):

        if customer_id not in customer_id_to_index:

            st.error("Customer ID not found.")

        else:

            with st.spinner("Generating recommendations..."):

                customer_index = customer_id_to_index[customer_id]

                similarity_scores = cosine_similarity(
                    purchase_matrix_sparse[customer_index],
                    purchase_matrix_sparse
                ).flatten()

                similarity_scores[customer_index] = -1

                similar_customers = (
                    similarity_scores.argsort()[::-1][:10]
                )

                recommendations = (
                    purchase_matrix_sparse[
                        similar_customers
                    ].sum(axis=0).A1
                )

                purchased_products = (
                    purchase_matrix_sparse[
                        customer_index
                    ].toarray().ravel()
                )

                recommendations[purchased_products > 0] = 0

                top_indices = (
                    recommendations.argsort()[::-1][:5]
                )

                top_products = pd.DataFrame({
                    "StockCode": [
                        product_codes[i] for i in top_indices
                    ],
                    "Recommended Quantity": [
                        recommendations[i] for i in top_indices
                    ]
                })

                top_products = top_products[
                    top_products["Recommended Quantity"] > 0
                ]

                product_lookup["StockCode"] = pd.to_numeric(
                    product_lookup["StockCode"],
                    errors="coerce"
                )

                top_products["StockCode"] = pd.to_numeric(
                    top_products["StockCode"],
                    errors="coerce"
                )

                recommended_products = top_products.merge(
                    product_lookup,
                    on="StockCode",
                    how="left"
                )

            if not recommended_products.empty:

                st.success(
                    f"Recommendations generated for Customer {customer_id}!"
                )

                st.dataframe(
                    recommended_products[
                        [
                            "StockCode",
                            "Description",
                            "Recommended Quantity"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("No new recommendations available.")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">'
    'E-Commerce Customer Intelligence System | '
    'Built with Python, Scikit-learn and Streamlit'
    '</div>',
    unsafe_allow_html=True
)
