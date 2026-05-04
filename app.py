"""
app.py — AI-Based Food Calorie Detector (Streamlit Application)
===============================================================
Premium dark-mode UI for food image classification and calorie tracking.
"""

import streamlit as st
import os
import sys
from pathlib import Path
from PIL import Image

# ── Page Config (must be first Streamlit call) ──
st.set_page_config(
    page_title="🍽️ Food Calorie Detector",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_model, predict, get_nutrition
from tracker import (
    add_meal, get_today_meals, get_daily_totals,
    get_meals_by_type, get_history, delete_meal, clear_today, init_db,
)

# ──────────────────────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ──────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global Styles ── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Hero Section ── */
    .hero-container {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 20px;
        padding: 2.5rem;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF6B6B, #FF8E53, #FEC89A);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }
    .hero-subtitle {
        color: #a0aec0;
        font-size: 1.1rem;
        font-weight: 300;
        letter-spacing: 0.5px;
    }

    /* ── Card Styles ── */
    .metric-card {
        background: linear-gradient(145deg, #1e2a3a, #1a2332);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.06);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        text-align: center;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    .metric-unit {
        font-size: 1rem;
        color: #718096;
        font-weight: 400;
    }

    /* ── Color Variants ── */
    .calories-value { color: #FF6B6B; }
    .protein-value { color: #4ECDC4; }
    .carbs-value { color: #FFD93D; }
    .fats-value { color: #FF8E53; }
    .fiber-value { color: #6BCB77; }

    /* ── Prediction Card ── */
    .prediction-card {
        background: linear-gradient(145deg, #1e2a3a, #1a2332);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.06);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        margin: 1rem 0;
    }
    .food-name {
        font-size: 2rem;
        font-weight: 700;
        color: #FAFAFA;
        margin-bottom: 0.3rem;
        text-transform: capitalize;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    .confidence-high {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: #fff;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #1a1a2e;
    }
    .confidence-low {
        background: linear-gradient(135deg, #eb3349, #f45c43);
        color: #fff;
    }

    /* ── Progress Bars ── */
    .macro-bar-container {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        height: 10px;
        margin: 0.5rem 0 1rem 0;
        overflow: hidden;
    }
    .macro-bar {
        height: 100%;
        border-radius: 10px;
        transition: width 0.8s ease;
    }
    .macro-bar-protein { background: linear-gradient(90deg, #4ECDC4, #2ecc71); }
    .macro-bar-carbs { background: linear-gradient(90deg, #FFD93D, #f39c12); }
    .macro-bar-fats { background: linear-gradient(90deg, #FF8E53, #e74c3c); }
    .macro-bar-fiber { background: linear-gradient(90deg, #6BCB77, #27ae60); }

    /* ── Upload Zone ── */
    .upload-zone {
        background: linear-gradient(145deg, #1e2a3a, #1a2332);
        border: 2px dashed rgba(255, 107, 107, 0.3);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        transition: border-color 0.3s ease;
    }
    .upload-zone:hover {
        border-color: rgba(255, 107, 107, 0.6);
    }

    /* ── Sidebar Styles ── */
    .sidebar-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #FF6B6B;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(255, 107, 107, 0.2);
    }
    .daily-total-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .daily-total-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FF6B6B;
    }
    .daily-total-label {
        font-size: 0.8rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ── Meal Log Entry ── */
    .meal-entry {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        border-left: 3px solid #FF6B6B;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .meal-entry-name {
        font-weight: 600;
        color: #FAFAFA;
        text-transform: capitalize;
    }
    .meal-entry-cal {
        color: #FF6B6B;
        font-weight: 700;
    }

    /* ── Top-5 Bar ── */
    .top5-item {
        display: flex;
        align-items: center;
        margin: 0.4rem 0;
        gap: 0.8rem;
    }
    .top5-label {
        min-width: 120px;
        font-size: 0.9rem;
        color: #a0aec0;
        text-transform: capitalize;
    }
    .top5-bar-bg {
        flex: 1;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 6px;
        height: 24px;
        overflow: hidden;
    }
    .top5-bar-fill {
        height: 100%;
        border-radius: 6px;
        display: flex;
        align-items: center;
        padding-left: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        color: #fff;
        transition: width 0.8s ease;
    }

    /* ── Section Divider ── */
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255, 107, 107, 0.3), transparent);
        margin: 2rem 0;
    }

    /* ── Image Container ── */
    .image-container {
        border-radius: 16px;
        overflow: hidden;
        border: 2px solid rgba(255, 255, 255, 0.06);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }

    /* ── Animated Glow ── */
    @keyframes glow {
        0%, 100% { box-shadow: 0 0 5px rgba(255, 107, 107, 0.2); }
        50% { box-shadow: 0 0 20px rgba(255, 107, 107, 0.4); }
    }
    .glow-effect {
        animation: glow 2s ease-in-out infinite;
    }

    /* ── Hide Streamlit Branding ── */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
"""


# ──────────────────────────────────────────────────────────────
# Initialization
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_ml_model():
    """Load the trained model (cached)."""
    model_path = PROJECT_ROOT / "model" / "food_model.pth"
    class_path = PROJECT_ROOT / "model" / "class_names.json"

    if not model_path.exists() or not class_path.exists():
        return None, None, None

    model, class_names, device = load_model(str(model_path), str(class_path))
    return model, class_names, device


def get_confidence_badge(confidence):
    """Return HTML for a color-coded confidence badge."""
    pct = confidence * 100
    if pct >= 80:
        cls = "confidence-high"
    elif pct >= 50:
        cls = "confidence-medium"
    else:
        cls = "confidence-low"
    return f'<span class="confidence-badge {cls}">✨ {pct:.1f}% Confidence</span>'


def get_macro_bar(value, max_value, css_class):
    """Return HTML for a macronutrient progress bar."""
    pct = min((value / max_value) * 100, 100) if max_value > 0 else 0
    return f"""
    <div class="macro-bar-container">
        <div class="macro-bar {css_class}" style="width: {pct}%;"></div>
    </div>
    """


def get_top5_bar(name, confidence, color, max_conf):
    """Return HTML for a top-5 prediction bar."""
    pct = (confidence / max_conf) * 100 if max_conf > 0 else 0
    return f"""
    <div class="top5-item">
        <span class="top5-label">{name.replace('_', ' ')}</span>
        <div class="top5-bar-bg">
            <div class="top5-bar-fill" style="width: {pct}%; background: linear-gradient(90deg, {color}, {color}88);">
                {confidence*100:.1f}%
            </div>
        </div>
    </div>
    """


# ──────────────────────────────────────────────────────────────
# Sidebar — Daily Tracker
# ──────────────────────────────────────────────────────────────
def render_sidebar():
    """Render the daily calorie tracking sidebar."""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">📊 Daily Calorie Tracker</div>',
                    unsafe_allow_html=True)

        # Daily totals
        totals = get_daily_totals()
        st.markdown(f"""
        <div class="daily-total-card">
            <div class="daily-total-label">Today's Total</div>
            <div class="daily-total-value">{totals['total_calories']:.0f} kcal</div>
        </div>
        """, unsafe_allow_html=True)

        # Mini macro breakdown
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🥩 Protein", f"{totals['total_protein']:.0f}g")
            st.metric("🧈 Fats", f"{totals['total_fats']:.0f}g")
        with col2:
            st.metric("🌾 Carbs", f"{totals['total_carbs']:.0f}g")
            st.metric("🥬 Fiber", f"{totals['total_fiber']:.0f}g")

        st.markdown("---")

        # Today's meals log
        st.markdown('<div class="sidebar-header">🍽️ Today\'s Meals</div>',
                    unsafe_allow_html=True)

        meals_by_type = get_meals_by_type()
        has_meals = False

        for meal_type, meals in meals_by_type.items():
            if meals:
                has_meals = True
                emoji = {"Breakfast": "🌅", "Lunch": "☀️",
                         "Dinner": "🌙", "Snack": "🍿"}.get(meal_type, "🍽️")
                st.markdown(f"**{emoji} {meal_type}**")
                for meal in meals:
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.markdown(f"  {meal['food_name'].replace('_', ' ').title()} "
                                    f"— **{meal['calories']:.0f}** kcal")
                    with col_b:
                        if st.button("🗑️", key=f"del_{meal['id']}", help="Remove"):
                            delete_meal(meal["id"])
                            st.rerun()

        if not has_meals:
            st.info("No meals logged today. Upload a food image to get started!")

        st.markdown("---")

        # History
        st.markdown('<div class="sidebar-header">📅 7-Day History</div>',
                    unsafe_allow_html=True)
        history = get_history(7)
        if history:
            for day in history:
                st.markdown(f"**{day['date']}** — {day['total_calories']:.0f} kcal "
                            f"({day['meal_count']} meals)")
        else:
            st.caption("No history yet.")

        st.markdown("---")
        if st.button("🗑️ Clear Today's Log", use_container_width=True):
            clear_today()
            st.rerun()

        # App info
        st.markdown("---")
        st.caption("🧠 Powered by ResNet18 + Food-101")
        st.caption("Built with PyTorch & Streamlit")


# ──────────────────────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────────────────────
def main():
    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize DB
    init_db()

    # Load model
    model, class_names, device = load_ml_model()

    # Render sidebar
    render_sidebar()

    # ── Hero Section ──
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🍽️ Food Calorie Detector</div>
        <div class="hero-subtitle">
            Upload a food image and instantly get calorie estimates & nutritional breakdown
            powered by deep learning
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Check if model is loaded
    if model is None:
        st.warning("⚠️ **Model not found!** Please train the model first by running:")
        st.code("python train.py", language="bash")
        st.info("The training script will download the Food-101 dataset and train a "
                "ResNet18 model. This takes ~15-25 minutes on a GPU.")
        return

    # ── Image Upload ──
    st.markdown("### 📸 Upload Food Image")

    uploaded_file = st.file_uploader(
        "Choose a food image...",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear image of a single food item",
        key="food_upload",
    )

    if uploaded_file is not None:
        # Load and display image
        image = Image.open(uploaded_file)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Layout: Image | Results
        col_img, col_results = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(image, caption="📷 Uploaded Image", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_results:
            with st.spinner("🔍 Analyzing food image..."):
                # Run prediction
                result = predict(model, image, class_names, device)
                nutrition = get_nutrition(result["predicted_class"])

            # ── Prediction Result ──
            food_display = result["predicted_class"].replace("_", " ").title()

            st.markdown(f"""
            <div class="prediction-card glow-effect">
                <div class="food-name">{food_display}</div>
                {get_confidence_badge(result["confidence"])}
            </div>
            """, unsafe_allow_html=True)

            # ── Nutrition Display ──
            if nutrition:
                st.markdown("#### 🔥 Nutritional Information")
                st.caption(f"Per serving: {nutrition['serving_size']}")

                # Calorie card
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom: 1rem;">
                    <div class="metric-label">Calories</div>
                    <div class="metric-value calories-value">{nutrition['calories']}</div>
                    <div class="metric-unit">kcal</div>
                </div>
                """, unsafe_allow_html=True)

                # Macros grid
                mc1, mc2, mc3, mc4 = st.columns(4)
                macros = [
                    (mc1, "Protein", nutrition["protein"], "protein-value", "🥩"),
                    (mc2, "Carbs", nutrition["carbs"], "carbs-value", "🌾"),
                    (mc3, "Fats", nutrition["fats"], "fats-value", "🧈"),
                    (mc4, "Fiber", nutrition["fiber"], "fiber-value", "🥬"),
                ]
                for col, label, value, css_cls, emoji in macros:
                    with col:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-label">{emoji} {label}</div>
                            <div class="metric-value {css_cls}">{value}</div>
                            <div class="metric-unit">grams</div>
                        </div>
                        """, unsafe_allow_html=True)

                # Macro bars
                st.markdown("#### 📊 Macronutrient Breakdown")
                total_macros = nutrition["protein"] + nutrition["carbs"] + nutrition["fats"]

                if total_macros > 0:
                    p_pct = (nutrition["protein"] / total_macros) * 100
                    c_pct = (nutrition["carbs"] / total_macros) * 100
                    f_pct = (nutrition["fats"] / total_macros) * 100

                    bar_col1, bar_col2, bar_col3 = st.columns(3)
                    with bar_col1:
                        st.markdown(f"**🥩 Protein** — {p_pct:.0f}%")
                        st.markdown(get_macro_bar(nutrition["protein"], total_macros,
                                                   "macro-bar-protein"), unsafe_allow_html=True)
                    with bar_col2:
                        st.markdown(f"**🌾 Carbs** — {c_pct:.0f}%")
                        st.markdown(get_macro_bar(nutrition["carbs"], total_macros,
                                                   "macro-bar-carbs"), unsafe_allow_html=True)
                    with bar_col3:
                        st.markdown(f"**🧈 Fats** — {f_pct:.0f}%")
                        st.markdown(get_macro_bar(nutrition["fats"], total_macros,
                                                   "macro-bar-fats"), unsafe_allow_html=True)

        # ── Divider ──
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        # ── Top-5 Predictions ──
        st.markdown("### 🏆 Top-5 Predictions")
        top5_colors = ["#FF6B6B", "#4ECDC4", "#FFD93D", "#FF8E53", "#6BCB77"]
        max_conf = result["top5"][0][1] if result["top5"] else 1

        with st.container():
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            for i, (name, conf) in enumerate(result["top5"]):
                color = top5_colors[i % len(top5_colors)]
                # Render each bar individually
                st.markdown(get_top5_bar(name, conf, color, max_conf), unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Add to Daily Tracker ──
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("### ➕ Add to Daily Tracker")

        track_col1, track_col2, track_col3 = st.columns([2, 2, 1])
        with track_col1:
            meal_type = st.selectbox(
                "Meal Type",
                ["Breakfast", "Lunch", "Dinner", "Snack"],
                key="meal_type_select",
            )
        with track_col2:
            portions = st.number_input(
                "Portions",
                min_value=0.5, max_value=5.0, value=1.0, step=0.5,
                key="portions_input",
            )
        with track_col3:
            st.markdown("<br>", unsafe_allow_html=True)
            add_button = st.button("✅ Log Meal", use_container_width=True,
                                    type="primary", key="log_meal_btn")

        if add_button and nutrition:
            add_meal(
                food_name=result["predicted_class"],
                meal_type=meal_type,
                calories=nutrition["calories"] * portions,
                protein=nutrition["protein"] * portions,
                carbs=nutrition["carbs"] * portions,
                fats=nutrition["fats"] * portions,
                fiber=nutrition["fiber"] * portions,
                serving_size=nutrition["serving_size"],
                confidence=result["confidence"],
            )
            st.success(f"✅ Added {food_display} ({nutrition['calories'] * portions:.0f} kcal) "
                       f"to {meal_type}!")
            st.rerun()

    else:
        # Empty state
        st.markdown("""
        <div class="upload-zone">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📸</div>
            <div style="font-size: 1.2rem; color: #a0aec0; font-weight: 500;">
                Drop a food image here or click to browse
            </div>
            <div style="font-size: 0.9rem; color: #718096; margin-top: 0.5rem;">
                Supports JPG, PNG, WebP • Single food items work best
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Supported foods info
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("### 🍕 Supported Food Categories")

        food_items = [
            ("🍛", "Chicken Curry"), ("🍗", "Chicken Wings"), ("🍚", "Fried Rice"),
            ("🐟", "Grilled Salmon"), ("🍔", "Hamburger"), ("🍦", "Ice Cream"),
            ("🍕", "Pizza"), ("🍜", "Ramen"), ("🥩", "Steak"), ("🍣", "Sushi"),
        ]

        cols = st.columns(5)
        for idx, (emoji, name) in enumerate(food_items):
            with cols[idx % 5]:
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom: 0.8rem; padding: 1rem;">
                    <div style="font-size: 2rem;">{emoji}</div>
                    <div style="font-size: 0.85rem; color: #a0aec0; margin-top: 0.3rem;">
                        {name}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Footer ──
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; padding: 1rem; color: #4a5568; font-size: 0.8rem;">
        🧠 AI-Based Food Calorie Detector &nbsp;|&nbsp;
        Built with PyTorch & Streamlit &nbsp;|&nbsp;
        ResNet18 Transfer Learning on Food-101
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
