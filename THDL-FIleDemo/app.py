import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# --- CẤU HÌNH TỶ GIÁ (Cập nhật theo thời giá) ---
INR_TO_USD = 0.012  # 1 Rupee ≈ 0.012 USD
INR_TO_VND = 305.0  # 1 Rupee ≈ 305 VND

# 1. Load các file đã lưu
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model('house_model.h5', compile=False)
    scaler = joblib.load('scaler.pkl')
    columns = joblib.load('model_columns.pkl')
    return model, scaler, columns

model, scaler, model_columns = load_assets()

# --- GIAO DIỆN ---
st.set_page_config(page_title="Dự đoán giá nhà", page_icon="🏠")
st.title("🏠 Hệ thống Dự đoán Giá nhà Ấn Độ")
st.markdown("Mô hình Deep Learning (ANN) - Độ chính xác: **86%**")

# Nhập liệu
with st.sidebar:
    st.header("Thông số căn nhà")
    area = st.number_input("Diện tích (sqft)", value=1000)
    bhk = st.number_input("Số phòng ngủ (BHK)", value=2)
    bath = st.number_input("Số phòng tắm", value=2)
    parking = st.number_input("Chỗ đậu xe", value=1)

# --- XỬ LÝ DỮ LIỆU ĐẦU VÀO ---
if st.button("Tính toán giá dự kiến"):
    # Tạo DataFrame từ input
    input_data = pd.DataFrame(0, index=[0], columns=model_columns)
    
    input_data['Carpet Area'] = area
    input_data['BHK'] = bhk
    input_data['Bathroom'] = bath
    input_data['Car Parking'] = parking
    
    # Chuẩn hóa và Dự đoán
    input_scaled = scaler.transform(input_data)
    prediction_log = model.predict(input_scaled)
    
    # Chuyển ngược từ Log về giá thực tế (Rupees)
    price_inr = np.expm1(prediction_log)[0][0]
    
    # Chuyển đổi sang các đơn vị khác
    price_usd = price_inr * INR_TO_USD
    price_vnd = price_inr * INR_TO_VND

    # --- HIỂN THỊ KẾT QUẢ ---
    st.success(f"### 💰 Giá dự kiến: {price_inr:,.0f} Rupees")
    
    # Hiển thị các đơn vị quy đổi theo cột cho đẹp
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tiền Ấn Độ (Lac)", f"{price_inr/100000:,.2f} Lac")
    with col2:
        st.metric("Tiền Đô (USD)", f"${price_usd:,.0f}")
    with col3:
        if price_vnd >= 1_000_000_000:
            vnd_display = f"{price_vnd / 1_000_000_000:.2f} Tỷ"
        else:
            vnd_display = f"{price_vnd / 1_000_000:.1f} Triệu"
        
        st.metric("Tiền Việt (VND)", f"{vnd_display} ₫")
        
    st.info(f"💡 *Lưu ý: Tỷ giá quy đổi chỉ mang tính chất tham khảo (1 INR ≈ {INR_TO_VND} VND)*")