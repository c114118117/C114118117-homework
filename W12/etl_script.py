import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

# 以純字串讀取，避免 ID 因空值被自動轉成浮點數 (如 1000.0)
df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
df = df.apply(lambda s: s.str.strip())

print(f"=== 開始資料清洗（原始總筆數：{len(df)} 筆）===\n")

# ---------------------------------------------------------
# 1. ID（字串、非空、不重複）
# ---------------------------------------------------------
id_empty_mask = df["ID"] == ""
print(f"[排除] ID 為空值：{id_empty_mask.sum()} 筆（原因：識別欄位缺失，無法與還款紀錄對帳）")
df = df[~id_empty_mask].copy()

id_dup_mask = df.duplicated(subset=["ID"], keep="first")
print(f"[排除] ID 重複列：{id_dup_mask.sum()} 筆（原因：同批資料重複匯出兩次，保留第一筆）")
df = df[~id_dup_mask].copy()

# ---------------------------------------------------------
# 2. AGE（整數、範圍 18-100）
# ---------------------------------------------------------
age_num = pd.to_numeric(df["AGE"], errors="coerce")
age_invalid_mask = (df["AGE"] != "") & (age_num.isna() | (age_num < 18) | (age_num > 100))
print(f"[設 NULL] AGE 不合規（-1 或 unknown）：{age_invalid_mask.sum()} 筆（原因：系統預設缺漏占位符）")
df["AGE"] = age_num.where((age_num >= 18) & (age_num <= 100), np.nan).astype("Int64")

# ---------------------------------------------------------
# 3. MARITAL_STATUS（類別：single / married / divorced）
# ---------------------------------------------------------
valid_marital = {"single", "married", "divorced"}
ms_invalid_mask = (df["MARITAL_STATUS"] != "") & (~df["MARITAL_STATUS"].isin(valid_marital))
print(f"[設 NULL] MARITAL_STATUS 拒答代碼（?? 或 NULL）：{ms_invalid_mask.sum()} 筆（原因：申請人拒答，依法規不得用於授信）")
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].where(df["MARITAL_STATUS"].isin(valid_marital), np.nan)

# ---------------------------------------------------------
# 4. PAY_0（整數、範圍 -2-9）
# ---------------------------------------------------------
pay_late_mask = df["PAY_0"] == "late"
print(f"[補值] PAY_0 為 'late' 轉換為 1：{pay_late_mask.sum()} 筆（原因：業務定義為催收手動標記之至少逾期 1 個月）")
pay_mapped = df["PAY_0"].replace({"late": "1"})
pay_num = pd.to_numeric(pay_mapped, errors="coerce")
df["PAY_0"] = pay_num.where((pay_num >= -2) & (pay_num <= 9), np.nan).astype("Int64")

# ---------------------------------------------------------
# 5. BILL_AMT1（數值、新台幣元）
# ---------------------------------------------------------
bill_na_mask = df["BILL_AMT1"] == "n/a"
print(f"[設 NULL] BILL_AMT1 為 'n/a'：{bill_na_mask.sum()} 筆（原因：帳務系統同步失敗，實際金額未知）")
df["BILL_AMT1"] = pd.to_numeric(df["BILL_AMT1"], errors="coerce")

# ---------------------------------------------------------
# 6. default（整數 0 / 1，目標變數）
# ---------------------------------------------------------
df["default"] = pd.to_numeric(df["default"], errors="coerce").astype("Int64")

# ---------------------------------------------------------
# 7. signup_at（時間、ISO-8601 UTC）
# ---------------------------------------------------------
sig_nad_mask = df["signup_at"] == "not-a-date"
print(f"[設 NULL] signup_at 為 'not-a-date'：{sig_nad_mask.sum()} 筆（原因：無效日期字串無法解析）")

def parse_to_utc(val: str):
    if not val or val == "not-a-date":
        return pd.NaT
    # 純日期 MM/DD/YYYY 補上台北時間 (+08:00) 午夜 00:00:00
    if len(val) == 10 and "/" in val:
        val = f"{val} 00:00:00+08:00"
    return pd.to_datetime(val, errors="coerce", utc=True)

dt_utc = df["signup_at"].apply(parse_to_utc)
df["signup_at"] = dt_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

# ---------------------------------------------------------
# 8. LEAK_FUTURE_DEFAULT（整數 0 / 1，依範本要求保留整欄並符合型別規格）
# ---------------------------------------------------------
df["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(df["LEAK_FUTURE_DEFAULT"], errors="coerce").astype("Int64")

# ---------------------------------------------------------
# 輸出前自動化驗收檢查（QA 門檻）
# ---------------------------------------------------------
required_cols = ["ID", "PAY_0", "default"]
assert all(col in df.columns for col in required_cols), "缺少必要輸出欄位！"
assert df["ID"].isna().sum() == 0, "ID 不可有空值！"
assert df["ID"].duplicated().sum() == 0, "ID 不可有重複！"

missing_rate_3cols = df[required_cols].isna().any(axis=1).mean()
print(f"\n=== 清洗完成（輸出總筆數：{len(df)} 筆）===")
print(f"QA 核心三欄 (ID, PAY_0, default) 缺漏率：{missing_rate_3cols:.2%}（門檻 < 20.00%）")
assert missing_rate_3cols < 0.20, "核心三欄缺漏率超過 20% 退件門檻！"

# 輸出檔案必須包含 ID, PAY_0, default（系統會檢查），
# 其他欄位也要留著（不要整欄刪掉）；各欄的型別與範圍要符合「欄位規格」檔。
df.to_csv("credit-clean.csv", index=False)