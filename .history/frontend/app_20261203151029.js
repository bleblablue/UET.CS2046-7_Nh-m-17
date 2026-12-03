"use strict";

// 1. Khai báo 8 đặc trưng theo thứ tự cột của bộ dữ liệu Pima
const fields = [
            {key: "Pregnancies", label: "Số lần mang thai", unit: "lần", sample: 2, integer: true},
            {key: "Glucose", label: "Glucose huyết tương (mg/dL)", unit: "mg/dL", sample: 120},
            {key: "BloodPressure", label: "Huyết áp tâm trương (mmHgg)", unit: "mmHg", sample: 72},
            {key: "SkinThickness", label: "Độ dày nếp gấp da (mm)", unit: "mm", sample: 25},
            {key: "Insulin", label: "Insulin huyết thanh (μU/mL)", unit: "μU/mL", sample: 85},
            {key: "BMI", label: "Chỉ số BMI (kg/m²)", unit: "kg/m²", sample: 28.5},
            {key: "DiabetesPedigreeFunction", label: "Chỉ số phả hệ tiểu đường (DPF)", unit: "", sample: 0.42},
            {key: "Age", label:"Tuổi", unit: "tuổi", sample: 35, integer: true }
        ];
const byId = (id) => document.getElementById(id);

const form = byId("form");
const endpoint = window.GLUCARE_CONFIG?.predictionEndpoint || "";
let activeRequest = null;

if (endpoint){
    document.querySelector(".mode").textContent = "Chế độ mô hình";
}

// 2. Tạo các ô nhập trong phần tử <div id="fields">
for (const field of fields) {
    const wrapper = document.createElement("div");
    wrapper.className = "field";

    const label = document.createElement("label");
    label.htmlFor = field.key;
    label.textContent = field.label;

    const inputBox = document.createElement("div");
    inputBox.className = "inputbox";

    const input = document.createElement("input");
    input.id = field.key;
    input.name = field.key;
    input.type = "text";
    input.required = true;
    input.autocomplete = "off";
    input.inputMode = field.integer ? "numeric" : "decimal";
    input.placeholder = "VD: " + field.sample.toLocaleString("vi-VN");
    input.setAttribute("aria-describedby", `${field.key}-unit ${field.key}-error`);

    const unit = document.createElement("span");
    unit.id = `${field.key}-unit`;
    unit.className = "unit";
    unit.textContent = field.unit;

    const error = document.createElement("span");
    error.id = `${field.key}-error`;
    error.className = "error";

    inputBox.append(input, unit);
    wrapper.append(label, inputBox, error);
    byId("fields").appendChild(wrapper);
}

// 3. Vẽ vòng tròn bán nguyệt dự đoán
byId("meter").setAttribute("viewBox", "0 0 320 185");
byId("meter").innerHTML = `
    <path
        d = "M 30 150 A 130 130 0 0 1 290 150"
        fill="none" stroke="#304052" stroke-width="13"
        stroke-linecap="round"
    />

    <path
        id="gauge-fill"
        d="M 30 150 A 130 130 0 0 1 290 150"
        pathLength="100" fill="none" stroke="#62e2cc"
        stroke-width="13" stroke-linecap="round"
        stroke-dasharray="0 100" visibility="hidden"
    />

    <g fill="#a9b8c9" font-size="13" text-anchor="middle">
        <text x="30" y="177">0%</text>
        <text x="290" y="177">100%</text>
    </g>
`;

function showResult(title, message, probability = null) {
    byId("status").textContent = title;
    byId("message").textContent = message;

    const fill = byId("gauge-fill");
    const percent = probability === null ? 0 : probability * 100;

    fill.setAttribute("stroke-dasharray", `${percent} ${100 - percent}`);
    fill.setAttribute("visibility", percent > 0 ? "visible" : "hidden");

    byId("score").textContent = probability === null ? "--%" : percent.toLocaleString("vi-VN", { maximumFractionDigits: 1}) + "%";
}

// 4. Hiển thị và xóa thông báo lỗi cho từng ô nhập
function setFieldError(key, message) {
    const input = byId(key);
    input.setAttribute("aria-invalid", message ? "true" : "false");
    input.closest(".field").classList.toggle("invalid", Boolean(message));
    byId(`${key}-error`).textContent = message;
}

function readValues() {
    const values = {};
    let firstInvalid = null;

    for (const field of fields) {
        const input = byId(field.key);

        // Cho phép nhập 28.5 hoặc 28,5
        const raw = input.value.trim().replace(",", ".");
        const value = Number(raw);
        let error = "";

        if (raw === ""){
            error = "Chưa nhập chỉ số này";

        } else if (!/^(?:d+(?:\.\d+)?|\.\d+)$/.test(raw) || !Number.isFinite(value)) {
            error == "Vui lòng nhập một số hợp lệ";

        } else if (field.integer && !Number.isSafeInteger(value)) {
            error = "Vui lòng nhập số nguyên";

        } else if (
            value === 0 &&
            field.key !== "Pregnancies" &&
            field.key !== "DiabetesPedigreeFunction"
        ) {
            error = "Vui lòng nhập giá trị lớn hơn 0";
        }

        setFieldError(field.key, error);

        if (error && !firstInvalid) {
            firstInvalid = input;
        }

        values[field.key] = value;
    }

    if (firstInvalid) {
        firstInvalid.focus();
        return null;
    }

    return values;
}

// Hủy yêu cầu cũ kho người dùng sửa dữ liệu hoặc bấm đặt lại
function cancelRequest() {
    if (activeRequest) {
        activeRequest.abort();
        activeRequest = null;
    }
}

// 5. Nút dùng dữ liệu mẫu
byId("sample").addEventListener("click", () => {
    cancelRequest();

    for (const field of fields) {
        byId(field.key).value = field.sample.toLocaleString("vi-VN");
        setFieldError(field.key, "");
    }

    showResult("Đã điền dữ liệu mẫu", "Bấm 'Phân tích nguy cơ' để xem kết quả");
});

// 6. Nút đặt lại và thao tác chỉnh sửa
form.addEventListener("reset", () => {
    cancelRequest();

    for (const field of fields) {
        setFieldError(field.key, "");
    }
    showResult("Chờ phân tích", "Nhập các chỉ số hoặc chọn dữ liệu mẫu");
});

form.addEventListener("input", (event) => {
    cancelRequest();
    setFieldError(event.target.id, "");
    showResult("Chờ phân tích", "Bấm 'Phân tích nguy cơ' để cập nhật kết quả");
});

// 7. Nút phân tích
form.addEventListener("submit", async (event) => {
    event.preventDefault();
    cancelRequest();

    const values = readValues();
    if (!values) return;

    // Chạy khi chưa có backend
    if (!endpoint) {
        const isSample = fields.every(
            (field) => values[field.key] === field.sample
        );

        if (isSample) {
            showResult(
                "Kết quả minh họa",
                "32% là giá trị cố định dùng để thử mẫu",
                0.32
            );
        } else {
            showResult(
                "Đã nhận đủ các chỉ số",
                "Cần kết nối mô hình "
            );
        }
        return;
    }
    const controller = new AbortController();
    activeRequest = controller;
    const timeout = setTimeout(() => controller.abort(), 20000);

    showResult("Đang phân tích", "Đang chờ mô hình trả kết quả");

    try {
        const response = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ feature: values }),
            signal: controller.signal
        });

        if (!response.ok) {
            throw new Error(`Máy chủ trả về lỗi ${response.status}.`);
        }

        const data = await response.json();
        const probability = data.probability;

        if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
            throw new Error("API cần trả về probability là một số từ 0 đến 1");
        }

        if (activeRequest === controller) {
            showResult("Đã phân tích",
                "Xác suất thuộc lớp Outcome = 1 do mô hình trả về",
                probability
            );
        }
    } catch (error){
        if (activeRequest === controller) {
            const message = error.name === "AbortError"
              ? "Mô hình phản hồi quá lâu. Hãy thử lại"
              : "Không đọc được kết quả";

            showResult("Chưa có kết quả", message);
        }
    } finally {
        clearTimeout(timeout);
        if (activeRequest === controller) activeRequest = null;
    }
});

// 8. Mở và đóng hộp hướng dẫn
byId("guide").addEventListener("click", () => byId("help").showModal());
byId("close").addEventListener("click", () => byId("help").closest());