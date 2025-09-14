# deriv_app.py

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from collections import deque
import websocket as websocket  # pip install websocket-client
import joblib
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss

def make_features(state):
    cnt = np.array(state["cnt"], dtype=float)
    freq = cnt / cnt.sum() if cnt.sum() > 0 else np.zeros_like(cnt)
    tsl = np.array(state["tsl"], dtype=float)
    tsl_norm = np.tanh(tsl / 1000.0)
    prev = state["prev"] if state["prev"] is not None else -1
    prev_onehot = np.zeros(10)
    if 0 <= prev <= 9:
        prev_onehot[prev] = 1.0
    return np.concatenate([freq, tsl_norm, prev_onehot])

def train_model(csv_file, k=5000, model_path="next_digit_model.joblib"):
    df = pd.read_csv(csv_file)
    if "digit" not in df.columns:
        raise ValueError("CSV must contain a 'digit' column")

    digits = df["digit"].astype(int).values
    X, y = [], []
    dq = deque(maxlen=k)
    cnt = [0] * 10
    last_seen = [-999999] * 10
    prev = None

    for digit in digits:
        if len(dq) == k:
            state = {
                "cnt": cnt.copy(),
                "tsl": [i - last_seen[d] if last_seen[d] >= 0 else 999999 for d in range(10)],
                "prev": prev
            }
            X.append(make_features(state))
            y.append(digit)
            oldest = dq.popleft()
            cnt[oldest] -= 1
        dq.append(digit)
        cnt[digit] += 1
        last_seen[digit] = len(dq) - 1
        prev = digit

    X, y = np.array(X), np.array(y)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=1000, multi_class="multinomial")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)
    loss = log_loss(y_test, y_prob)

    joblib.dump(model, model_path)
    return acc, loss, model_path

def run_live(product, token, model_path, K=5000):
    dq = deque(maxlen=K)
    cnt = [0] * 10
    last_seen = [-999999] * 10
    prev = None

    model = None
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
        except Exception as e:
            st.error(f"Could not load model: {e}")

    ws_url = "wss://ws.binaryws.com/websockets/v3?app_id=1089"
    placeholder = st.empty()

    def make_live_state():
        tsl = [0] * 10
        i = len(dq) - 1
        for d in range(10):
            tsl[d] = i - last_seen[d] if last_seen[d] >= 0 else 999999
        return {"cnt": cnt.copy(), "tsl": tsl, "prev": prev}

    def on_message(ws, message):
        nonlocal dq, cnt, last_seen, prev
        try:
            msg = json.loads(message)
        except Exception:
            return
        if "tick" in msg:
            tick = msg["tick"]
            if "last_digit" in tick:
                digit = int(tick["last_digit"])
            elif "quote" in tick:
                try:
                    digit = int(str(tick["quote"])[-1])
                except Exception:
                    return
            else:
                return

            if len(dq) == K:
                oldest = dq.popleft()
                cnt[oldest] -= 1
            dq.append(digit)
            cnt[digit] += 1
            last_seen[digit] = len(dq) - 1

            live_state = make_live_state()
            features = make_features(live_state).reshape(1, -1)

            prediction_text = ""
            if model is not None:
                try:
                    probs = model.predict_proba(features)[0]
                    best_digit = int(np.argmax(probs))
                    best_prob = float(np.max(probs))
                    prediction_text = f"Predicted Next Digit: {best_digit} (p={best_prob:.3f})"
                except Exception as e:
                    prediction_text = f"Prediction error: {e}"
            else:
                prediction_text = f"Tick digit={digit}"

            timestamp = datetime.utcnow().strftime("%H:%M:%S")
            placeholder.markdown(
                f"**{timestamp}** | Last Digit: {digit} | {prediction_text}"
            )

            prev = digit

    def on_open(ws):
        ws.send(json.dumps({"ticks": product}))

    ws = websocket.WebSocketApp(
        ws_url,
        on_open=on_open,
        on_message=on_message,
        header=[f"Authorization: Bearer {token}"] if token else None,
    )
    ws.run_forever()

def main():
    st.title("📊 Deriv Next Digit Predictor")
    tab1, tab2 = st.tabs(["🔮 Live Prediction", "🛠️ Train Model"])

    with tab1:
        token = st.text_input("Enter your Deriv API token:", type="password")
        product = st.text_input("Enter product (e.g., R_10):", value="R_10")
        model_path = st.text_input("Model file path:", value="next_digit_model.joblib")
        k = st.number_input("Rolling window size (ticks):", value=5000, step=100)

        if st.button("Start Live Prediction"):
            if not token:
                st.warning("Please enter your Deriv API token.")
            else:
                run_live(product, token, model_path, int(k))

    with tab2:
        st.write("Upload historical tick data (CSV with column 'digit') to train a model.")
        csv_file = st.file_uploader("Upload CSV", type="csv")
        k_train = st.number_input("Rolling window size for training:", value=5000, step=100, key="train_k")
        model_out = st.text_input("Output model file path:", value="next_digit_model.joblib")

        if st.button("Train Model") and csv_file is not None:
            with open("uploaded.csv", "wb") as f:
                f.write(csv_file.getbuffer())
            acc, loss, path = train_model("uploaded.csv", int(k_train), model_out)
            st.success(f"Model trained and saved to {path}")
            st.write(f"Accuracy: {acc:.3f}, Log Loss: {loss:.3f}")

if __name__ == "__main__":
    main()
