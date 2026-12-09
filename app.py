import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

CLEAN_DATA_PATH = os.path.join("cleaned_data", "medical_insurance_clean.csv")
MODEL_PATH = os.path.join("models", "best_model.pkl")
COMPARISON_PATH = os.path.join("models", "model_comparison.csv")
METADATA_PATH = os.path.join("models", "model_metadata.json")

st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide",
)


def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


@st.cache_data
def load_data():
    return pd.read_csv(CLEAN_DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# Verify required files exist
missing_files = [
    p for p in [CLEAN_DATA_PATH, MODEL_PATH, COMPARISON_PATH, METADATA_PATH] if not os.path.exists(p)
]
if missing_files:
    st.error(
        "Required project files are missing:\n\n"
        + "\n".join(f"- `{p}`" for p in missing_files)
        + "\n\nPlease run `python data_prep.py` and `python train_models.py` first."
    )
    st.stop()

df = load_data()
model = load_model()
comparison_df = load_comparison()
metadata = load_metadata()

# Sidebar Navigation
st.sidebar.title("🏥 Insurance Predictor")
st.sidebar.caption("Healthcare & Insurance ML Dashboard")

page = st.sidebar.radio(
    "Navigate to:",
    [
        "🏠 Overview & KPIs",
        "🔮 Predict Insurance Cost",
        "📊 Exploratory Data Analysis (EDA)",
        "🤖 Model Comparison & MLflow",
        "👤 About Creator",
    ],
)

# ==========================================
# PAGE 1: OVERVIEW & KPIs
# ==========================================
if page == "🏠 Overview & KPIs":
    st.title("🏥 Medical Insurance Cost Prediction")
    st.markdown(
        """
        An end-to-end Machine Learning regression application built with **Python, Scikit-Learn, XGBoost, MLflow, Plotly, and Streamlit**
        to estimate individual medical insurance charges based on age, gender, BMI, smoking status, dependents, and region.
        """
    )

    smoker_pct = (df["smoker"] == "yes").mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Policyholders", f"{len(df):,}")
    c2.metric("Average Annual Charges", f"${df['charges'].mean():,.2f}")
    c3.metric("Average BMI", f"{df['bmi'].mean():.2f}")
    c4.metric("Best Model R² Score", f"{metadata['r2_score']:.4f}", delta=metadata["best_model_name"])

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Key Business Takeaways")
        smoker_avg = df[df["smoker"] == "yes"]["charges"].mean()
        non_smoker_avg = df[df["smoker"] == "no"]["charges"].mean()
        obese_smoker_avg = df[(df["smoker"] == "yes") & (df["bmi"] > 30)]["charges"].mean()
        st.markdown(
            f"""
            - **Smoking Impact:** Smokers pay an average of **${smoker_avg:,.2f}** compared to **${non_smoker_avg:,.2f}** for non-smokers (**{smoker_avg / non_smoker_avg:.1f}x higher**).
            - **High-Risk Segment:** Obese smokers (BMI > 30) incur the highest average costs at **${obese_smoker_avg:,.2f}**.
            - **Smoker Share:** **{smoker_pct:.1f}%** of policyholders in the cleaned dataset are smokers.
            - **Production Model:** **{metadata['best_model_name']}** achieved the best test performance with **RMSE = ${metadata['rmse']:,.2f}** and **MAE = ${metadata['mae']:,.2f}**.
            """
        )

    with col2:
        st.subheader("Average Charges: Smokers vs. Non-Smokers")
        smk_df = df.groupby("smoker", as_index=False)["charges"].mean()
        smk_df["smoker"] = smk_df["smoker"].str.capitalize()
        fig = px.bar(
            smk_df,
            x="smoker",
            y="charges",
            color="smoker",
            text_auto=".2s",
            labels={"smoker": "Smoker Status", "charges": "Average Charges ($)"},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Sample Cleaned Dataset Preview")
    st.dataframe(df.head(20), width="stretch")

# ==========================================
# PAGE 2: PREDICT INSURANCE COST
# ==========================================
elif page == "🔮 Predict Insurance Cost":
    st.title("🔮 Medical Insurance Cost Estimator")
    st.markdown(
        f"Enter individual health and demographic details below to estimate annual medical insurance costs using our trained **{metadata['best_model_name']}** model."
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.slider("Age (Years)", min_value=18, max_value=80, value=32)
            sex = st.selectbox("Gender", ["male", "female"], format_func=lambda x: x.capitalize())

        with col2:
            bmi = st.number_input("BMI (Body Mass Index)", min_value=14.0, max_value=55.0, value=26.5, step=0.1)
            children = st.number_input("Number of Dependents (Children)", min_value=0, max_value=10, value=1, step=1)

        with col3:
            smoker = st.selectbox("Smoking Status", ["no", "yes"], format_func=lambda x: "Yes (Smoker)" if x == "yes" else "No (Non-Smoker)")
            region = st.selectbox(
                "Residential Region",
                ["northeast", "northwest", "southeast", "southwest"],
                format_func=lambda x: x.capitalize(),
            )

        submitted = st.form_submit_button("Estimate Insurance Cost", type="primary")

    if submitted:
        bmi_cat = get_bmi_category(bmi)
        is_obese = int(bmi >= 30)
        smoker_flag = 1 if smoker == "yes" else 0

        input_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "bmi": bmi,
                    "children": children,
                    "is_obese": is_obese,
                    "smoker_flag": smoker_flag,
                    "obese_smoker": is_obese * smoker_flag,
                    "bmi_smoker": bmi * smoker_flag,
                    "age_smoker": age * smoker_flag,
                    "sex": sex,
                    "smoker": smoker,
                    "region": region,
                    "bmi_category": bmi_cat,
                }
            ]
        )

        prediction = max(0.0, float(model.predict(input_df)[0]))
        mae_margin = float(metadata.get("mae", 2500.0))
        low_est = max(0.0, prediction - mae_margin)
        high_est = prediction + mae_margin

        st.divider()
        st.subheader("Estimation Results")

        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated Annual Cost", f"${prediction:,.2f}")
        r2.metric("Estimated Monthly Cost", f"${prediction / 12:,.2f}")
        r3.metric("BMI Classification", bmi_cat)

        st.info(
            f"**Expected Cost Range (± MAE Error Margin of ${mae_margin:,.2f}):** "
            f"**${low_est:,.2f}** to **${high_est:,.2f}** per year."
        )

        # Risk factor summary
        if smoker == "yes" and bmi >= 30:
            st.warning("High-Risk Profile Detected: Both smoking status and BMI ≥ 30 significantly increase expected medical charges.")
        elif smoker == "yes":
            st.warning("Smoking is the strongest driver of higher medical insurance premiums in this model.")
        else:
            st.success("Lower-Risk Profile: Non-smoking status keeps estimated medical costs considerably lower.")

        # Visual comparison against dataset benchmarks
        avg_all = df["charges"].mean()
        avg_peer = df[df["smoker"] == smoker]["charges"].mean()
        comp_df = pd.DataFrame(
            {
                "Category": ["Your Estimate", f"Avg ({'Smoker' if smoker == 'yes' else 'Non-Smoker'})", "Overall Dataset Avg"],
                "Annual Cost ($)": [prediction, avg_peer, avg_all],
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Category",
            y="Annual Cost ($)",
            color="Category",
            text_auto=".2s",
            title="Your Estimated Cost vs. Dataset Benchmarks",
        )
        st.plotly_chart(fig_comp, width="stretch")

# ==========================================
# PAGE 3: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
elif page == "📊 Exploratory Data Analysis (EDA)":
    st.title("📊 Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Univariate Analysis",
            "2. Bivariate Analysis",
            "3. Multivariate Analysis",
            "4. Outlier Detection",
            "5. Correlation Analysis",
        ]
    )

    # TAB 1: UNIVARIATE
    with tab1:
        st.subheader("Single-Variable Distributions")
        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.histogram(df, x="charges", nbins=40, title="Distribution of Medical Insurance Charges")
            st.plotly_chart(fig1, width="stretch")
        with c2:
            fig2 = px.histogram(df, x="age", nbins=25, title="Age Distribution of Policyholders")
            st.plotly_chart(fig2, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            smk_counts = df["smoker"].value_counts().reset_index()
            smk_counts.columns = ["Smoker", "Count"]
            fig3 = px.pie(smk_counts, names="Smoker", values="Count", hole=0.4, title="Smokers vs. Non-Smokers")
            st.plotly_chart(fig3, width="stretch")
        with c4:
            reg_counts = df["region"].value_counts().reset_index()
            reg_counts.columns = ["Region", "Count"]
            fig4 = px.bar(reg_counts, x="Region", y="Count", color="Region", title="Policyholders by Region")
            st.plotly_chart(fig4, width="stretch")

        st.info(f"Average BMI across all policyholders: **{df['bmi'].mean():.2f}** (Median: **{df['bmi'].median():.2f}**)")
        fig5 = px.histogram(df, x="bmi", nbins=35, color="bmi_category", title="BMI Distribution by Category")
        st.plotly_chart(fig5, width="stretch")

    # TAB 2: BIVARIATE
    with tab2:
        st.subheader("Two-Variable Relationships with Insurance Charges")
        c1, c2 = st.columns(2)
        with c1:
            fig_b1 = px.scatter(df, x="age", y="charges", opacity=0.65, title="How Charges Vary with Age")
            st.plotly_chart(fig_b1, width="stretch")
        with c2:
            fig_b2 = px.box(df, x="smoker", y="charges", color="smoker", title="Charges: Smokers vs. Non-Smokers")
            st.plotly_chart(fig_b2, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fig_b3 = px.scatter(df, x="bmi", y="charges", opacity=0.65, title="Impact of BMI on Insurance Charges")
            st.plotly_chart(fig_b3, width="stretch")
        with c4:
            sex_avg = df.groupby("sex", as_index=False)["charges"].mean()
            fig_b4 = px.bar(sex_avg, x="sex", y="charges", color="sex", text_auto=".2s", title="Average Charges by Gender")
            st.plotly_chart(fig_b4, width="stretch")

        child_avg = df.groupby("children", as_index=False)["charges"].mean()
        fig_b5 = px.bar(
            child_avg,
            x="children",
            y="charges",
            text_auto=".2s",
            title="Average Insurance Charges by Number of Dependents (Children)",
        )
        st.plotly_chart(fig_b5, width="stretch")

    # TAB 3: MULTIVARIATE
    with tab3:
        st.subheader("Combined Multi-Factor Impact on Charges")
        c1, c2 = st.columns(2)
        with c1:
            fig_m1 = px.scatter(
                df,
                x="age",
                y="charges",
                color="smoker",
                title="Age + Smoking Status vs. Medical Charges",
            )
            st.plotly_chart(fig_m1, width="stretch")
        with c2:
            smokers_only = df[df["smoker"] == "yes"]
            sr_df = smokers_only.groupby(["region", "sex"], as_index=False)["charges"].mean()
            fig_m2 = px.bar(
                sr_df,
                x="region",
                y="charges",
                color="sex",
                barmode="group",
                title="Smokers Only: Average Charges by Region & Gender",
            )
            st.plotly_chart(fig_m2, width="stretch")

        fig_m3 = px.scatter(
            df,
            x="bmi",
            y="charges",
            color="smoker",
            size="age",
            hover_data=["sex", "region", "children"],
            title="Age (Size), BMI, and Smoking Status vs. Insurance Charges",
        )
        st.plotly_chart(fig_m3, width="stretch")

        # Obese Smokers vs Non-Obese Non-Smokers
        df_seg = df.copy()
        df_seg["risk_group"] = np.where(
            (df_seg["bmi"] > 30) & (df_seg["smoker"] == "yes"),
            "Obese Smoker (BMI > 30)",
            np.where(
                (df_seg["bmi"] <= 30) & (df_seg["smoker"] == "no"),
                "Non-Obese Non-Smoker",
                "Other Groups",
            ),
        )
        seg_avg = df_seg.groupby("risk_group", as_index=False)["charges"].mean().sort_values("charges", ascending=False)
        fig_m4 = px.bar(
            seg_avg,
            x="risk_group",
            y="charges",
            color="risk_group",
            text_auto=".2s",
            title="Obese Smokers vs. Non-Obese Non-Smokers (Average Charges)",
        )
        st.plotly_chart(fig_m4, width="stretch")

    # TAB 4: OUTLIER DETECTION
    with tab4:
        st.subheader("Outlier Detection (Charges & BMI)")
        c1, c2 = st.columns(2)
        with c1:
            fig_o1 = px.box(df, y="charges", points="outliers", title="Charges Outlier Analysis")
            st.plotly_chart(fig_o1, width="stretch")
        with c2:
            fig_o2 = px.box(df, y="bmi", points="outliers", title="BMI Outlier Analysis")
            st.plotly_chart(fig_o2, width="stretch")

        q1_c, q3_c = df["charges"].quantile(0.25), df["charges"].quantile(0.75)
        iqr_c = q3_c - q1_c
        charge_outliers = df[df["charges"] > q3_c + 1.5 * iqr_c].sort_values("charges", ascending=False)

        q1_b, q3_b = df["bmi"].quantile(0.25), df["bmi"].quantile(0.75)
        iqr_b = q3_b - q1_b
        bmi_outliers = df[(df["bmi"] > q3_b + 1.5 * iqr_b) | (df["bmi"] < q1_b - 1.5 * iqr_b)].sort_values("bmi", ascending=False)

        st.write(f"**Top Highest-Cost Policyholders (Total IQR Charge Outliers: {len(charge_outliers)}):**")
        st.dataframe(charge_outliers[["age", "sex", "bmi", "children", "smoker", "region", "charges"]].head(15), width="stretch")

        st.write(f"**Extreme BMI Records (Total IQR BMI Outliers: {len(bmi_outliers)}):**")
        st.dataframe(bmi_outliers[["age", "sex", "bmi", "smoker", "region", "charges"]].head(15), width="stretch")

    # TAB 5: CORRELATION ANALYSIS
    with tab5:
        st.subheader("Numeric & Engineered Feature Correlations")
        num_cols = ["age", "bmi", "children", "smoker_flag", "is_obese", "obese_smoker", "charges"]
        corr_matrix = df[num_cols].corr().round(2)

        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap with Insurance Charges",
        )
        st.plotly_chart(fig_corr, width="stretch")

        target_corr = corr_matrix["charges"].drop("charges").sort_values(ascending=False).reset_index()
        target_corr.columns = ["Feature", "Correlation with Charges"]
        fig_tcorr = px.bar(
            target_corr,
            x="Feature",
            y="Correlation with Charges",
            color="Correlation with Charges",
            title="Strongest Predictors of Medical Insurance Charges",
        )
        st.plotly_chart(fig_tcorr, width="stretch")

# ==========================================
# PAGE 4: MODEL COMPARISON & MLFLOW
# ==========================================
elif page == "🤖 Model Comparison & MLflow":
    st.title("🤖 Regression Model Comparison & MLflow Tracking")

    st.success(
        f"**Registered Best Model:** `{metadata['registered_model_name']}` → **{metadata['best_model_name']}** "
        f"| **R²:** `{metadata['r2_score']}` | **RMSE:** `${metadata['rmse']:,.2f}` | **MAE:** `${metadata['mae']:,.2f}`"
    )

    st.subheader("All 6 Trained Regression Models")
    st.dataframe(comparison_df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = px.bar(
            comparison_df,
            x="Model",
            y="R2_Score",
            color="R2_Score",
            text_auto=".4f",
            title="Model Comparison by R² Score (Higher is Better)",
        )
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        fig_err = px.bar(
            comparison_df,
            x="Model",
            y=["RMSE", "MAE"],
            barmode="group",
            title="Model Comparison by RMSE & MAE (Lower is Better)",
        )
        st.plotly_chart(fig_err, width="stretch")

    st.subheader("MLflow Experiment Tracking & Model Registry")
    st.markdown(
        f"""
        - **MLflow Tracking Backend:** `sqlite:///mlflow.db`
        - **Best Run ID:** `{metadata['mlflow_run_id']}`
        - **Registered Model Name:** `{metadata['registered_model_name']}`
        - **Launch MLflow UI Locally:** Run the following command in your terminal to inspect all logged parameters, metrics, artifacts, and registered versions:
        """
    )
    st.code("py -3.11 -m mlflow ui --backend-store-uri sqlite:///mlflow.db", language="bash")

# ==========================================
# PAGE 5: ABOUT CREATOR
# ==========================================
elif page == "👤 About Creator":
    st.title("👤 About Creator")
    st.subheader("Project Developer")
    st.write("**Project:** Medical Insurance Cost Prediction (Regression + MLflow + Streamlit)")
    st.write("**Tech Stack:** Python, Pandas, Scikit-Learn, XGBoost, MLflow, Plotly, Streamlit")
    st.markdown(
        """
        - **Name:** Shubham jaswal
        - **Email:** Shubhamjaswal1996@gmail.com
        - **LinkedIn:** https://www.linkedin.com/in/shubham-jaswal-151980135
        - **GitHub:** https://github.com/Shubhamjaswal3692-bit!
        """
    )
