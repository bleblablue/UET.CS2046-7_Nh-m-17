from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

#==========================================
# 1. ĐỌC DỮ LIỆU
#==========================================

thu_muc = Path(__file__).resolve().parent

train_data = pd.read_csv(thu_muc/ "train.csv")
test_data = pd.read_csv(thu_muc/ "test.csv")

x_train = train_data.drop(columns = ["Outcome"])
y_train = train_data["Outcome"]

x_test = test_data[x_train.columns]
y_test = test_data["Outcome"]

#============================================
# 2. XÂY DỰNG HÀM AMNN
#============================================
def tao_amnn(so_dac_trung):
    tf.keras.backend.clear_session() # Xóa trạng thái xây dựng mô hình cũ mà keras đang quản lý
    tf.keras.utils.set_random_seed(42)

    layers = tf.keras.layers

    dau_vao = tf.keras.Input(shape = (so_dac_trung,), name = "dau_vao",)

    # Nhánh Cộng: 16 nơ-ron học các tổng có trọng số
    nhanh_cong = layers.Dense(16, activation = "relu", name = "nhanh_cong",)(dau_vao)

    # Nhánh nhân: nhân các đặc trưng của từng hồ sơ
    nhanh_nhan = layers.Lambda(lambda x: tf.reduce_prod(x, axis = 1, keepdims = True), output_shape = (1,), name = "nhanh_nhan",)(dau_vao)

    # Kết hợp hai nhánh
    ket_hop = layers.Add(name = "ket_hop")([nhanh_cong, nhanh_nhan])

    lop_an = layers.Dense(8, activation = "relu", name = "lop_an",)(ket_hop)

    dau_ra = layers.Dense(1, activation = "sigmoid", name = "dau_ra")(lop_an)

    model = tf.keras.Model(inputs = dau_vao, outputs = dau_ra, name = "AMNN",)

    model.compile(optimizer = "adam", loss = "binary_crossentropy",)

    return model

#================================================
# 3. Hàm huấn luyện RF, SVM và AMNN ở tầng 1
#================================================

def huan_luyen_tang_1(x_hoc, y_hoc, x_du_doan):
    # Học trung bình và độ lệch chuẩn từ phần huấn luyện dữ liệu
    scaler = StandardScaler()

    x_hoc = scaler.fit_transform(x_hoc).astype("float32")
    x_du_doan = scaler.transform(x_du_doan).astype("float32")

    # Random Forest
    print("Đang huấn luyện RF.......", flush = True)

    model_rf = RandomForestClassifier(
        n_estimators = 100, # Xây dựng 100 cây quyết định
        random_state = 42,
        n_jobs = -1,
    )

    model_rf.fit(x_hoc, y_hoc)
    prob_rf = model_rf.predict_proba(x_du_doan)[:, 1]

    # SVM
    print("Đang huấn luyệnn SVM......", flush = True)

    model_svm = SVC(
        kernel = "rbf",
        C = 1.0,
        gamma = "scale",
        probability = True,
        random_state= 42,
    )

    model_svm.fit(x_hoc, y_hoc)
    prob_svm = model_svm.predict_proba(x_du_doan)[:, 1]

    # AMNN
    print("Đang huấn luyện AMNN......", flush = True)

    model_amnn = tao_amnn(x_hoc.shape[1])

    model_amnn.fit(x_hoc, y_hoc, epochs = 100, verbose = 2, batch_size = 32,)

    prob_amnn = model_amnn.predict(x_du_doan, verbose = 0,).ravel()

    # Ghép xác suất thành 3 cột theo thứ tự RF, SVM, AMNN
    return np.column_stack((prob_rf, prob_svm, prob_amnn))

# Kiểm tra dữ liệu trước khi chia fold
if not y_train.isin([0, 1]).all() or not y_test.isin([0, 1]).all():
    raise ValueError("Cột Outcome phải chứa nhãn 0 hoặc 1")

if not np.isfinite(x_train.to_numpy(dtype = float)).all():
    raise ValueError("Tập train còn thiếu giá trị hoặc vô hạn")

if not np.isfinite(x_test.to_numpy(dtype = float)).all():
    raise ValueError("Tập test còn thiếu giá trị hoặc vô hạn")

if len(y_train.unique()) != 2 or y_train.value_counts().min() < 5:
    raise ValueError("Tập train cần có ít nhất t mẫu mỗi lớp")

# Chia tập train thành 5 fold
chia_fold = StratifiedKFold(
    n_splits = 5,
    shuffle = True, # Xáo trộn các mẫu mỗi lớp trước khi chia fold
    random_state = 42,
)

# Mỗi mẫu train có 3 đặc trưng mới: xác suất RF, SVM, AMNN
x_train_tang_2 = np.zeros((len(x_train), 3))

# Tạo dự đoán ngoài fold cho tầng 2
for fold, (vi_tri_hoc, vi_tri_valid) in enumerate(
    chia_fold.split(x_train, y_train),
    start = 1
):
    print(f"\n===== FOLD {fold}/5 =====", flush = True)

    # Bốn phần dùng để huấn luyện các mô hình tầng 1
    x_hoc = x_train.iloc[vi_tri_hoc]
    y_hoc = y_train.iloc[vi_tri_hoc]

    # Phần còn lại dùng để dự doán ngoài fold
    x_valid = x_train.iloc[vi_tri_valid]

    prob_valid = huan_luyen_tang_1(
        x_hoc,
        y_hoc,
        x_valid,
    )

    # Ghi xác suất vào đúng vị trí mẫu trong tập train
    x_train_tang_2[vi_tri_valid] = prob_valid

# Tạo bảng dữ liệu mới từ kết quả dự đoán của 3 mô hình để lấy dữ liệu đầu vào cho tầng 2 
print("\n DỮ LIỆU HUẤN LUYỆN TẦNG 2 - 5 MẪu ĐẦU")
print(pd.DataFrame(x_train_tang_2, columns = ["RF", "SVM", "AMNN"],).head())

#=========================================
# 4. Huấn luyện LR ở tầng 2
#=========================================
model_tang_2 = LogisticRegression(
    C = 1.0,
    max_iter = 2000,
    random_state = 42
)

model_tang_2.fit(x_train_tang_2, y_train)

# Huấn luyện lại tầng 1 trên toàn bộ train để dự đoán test
print("\n===== HUẤN LUYỆN TẦNG 1 TRÊN TOÀN BỘ TRAIN =====")

x_test_tang_2 = huan_luyen_tang_1(
    x_train,
    y_train,
    x_test
)

# Tầng 2 nhận ba xác suất của 3 mô hình và đưa ra dự đoán cuối cùng
y_prob = model_tang_2.predict_proba(x_test_tang_2)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# In kết quả
print("\n KẾT QUẢ MÔ HÌNH STACKING")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division = 0))
print("Recall:", recall_score(y_test, y_pred, zero_division = 0))
print("F1-score:", f1_score(y_test, y_pred, zero_division = 0))

print("\n Confusion Matrrix:")
print(confusion_matrix(y_test, y_pred, labels = [0, 1]))

print("\n Classification Report:")
print(classification_report(y_test, y_pred, digits = 4, zero_division = 0))