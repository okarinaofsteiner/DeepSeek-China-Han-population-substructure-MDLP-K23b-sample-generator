# Simulated MDLP K23b Han Chinese dataset (based on 1980 estimates + both province and non-urban county 23mofang averages).ipynb

# ============================================================
# CELL 1 — Setup (no installs needed; numpy/pandas preinstalled)
# ============================================================
import numpy as np
import pandas as pd
from google.colab import files  # only needed for the download cell

print("numpy", np.__version__, "| pandas", pd.__version__)

# ============================================================
# CELL 2 — Constants and reference profiles
# ============================================================
COMPONENTS = [
    "Amerindian", "Ancestral_Altaic", "S_Central_Asian", "Arctic",
    "South_Indian", "Australoid", "Austronesian", "Caucasian",
    "Archaic_Human", "East_African", "East_Siberian", "EEF",
    "Khoisan", "Melano_Polynesian", "Archaic_African", "Near_East",
    "North_African", "Paleo_Siberian", "African_Pygmy", "South_East_Asian",
    "SSA", "Tungus-Altaic", "EHG",
]

REF = {}
def _add(name, vals):
    REF[name] = np.array(vals, dtype=float) / 100.0

# --- Northern Mandarin / Jin ----------------------------------------------
_add("Dongbei_Jilin", [0.09,0.11,0.15,0.16,0.13,0.05,19.59,0.12,0.00,0.01,1.03,0.05,0.00,0.17,0.01,0.06,0.04,0.28,0.00,45.61,0.00,32.26,0.07])
_add("Beijing", [0.09,0.12,0.17,0.17,0.14,0.05,19.29,0.13,0.00,0.01,1.07,0.05,0.00,0.18,0.01,0.06,0.04,0.29,0.00,45.64,0.00,32.20,0.08])
_add("LanYin_Gansu", [0.13,0.27,0.54,0.21,0.29,0.08,19.35,0.41,0.01,0.01,1.32,0.11,0.00,0.20,0.01,0.10,0.06,0.34,0.01,45.58,0.01,30.71,0.26])
_add("Jin_Shaanxi_Yulin", [0.14,0.30,0.60,0.22,0.29,0.07,17.81,0.47,0.01,0.02,1.66,0.13,0.00,0.20,0.01,0.11,0.06,0.37,0.01,44.84,0.01,32.38,0.29])
_add("Jin_Shanxi_Lvliang", [0.13,0.28,0.56,0.21,0.27,0.07,17.68,0.43,0.01,0.02,1.70,0.12,0.00,0.20,0.01,0.11,0.06,0.36,0.01,44.84,0.01,32.65,0.28])
_add("Jin_Taiyuan", [0.11,0.17,0.30,0.18,0.18,0.06,18.39,0.23,0.00,0.01,1.35,0.08,0.00,0.19,0.01,0.08,0.05,0.31,0.00,45.39,0.00,32.57,0.15])
_add("Jin_Changzhi", [0.09,0.12,0.17,0.17,0.14,0.05,18.95,0.13,0.00,0.01,1.00,0.05,0.00,0.18,0.01,0.06,0.04,0.29,0.00,45.99,0.00,32.35,0.08])
_add("JiaoLiao_Yantai", [0.08,0.09,0.13,0.15,0.11,0.05,19.73,0.10,0.00,0.01,0.79,0.04,0.00,0.17,0.01,0.06,0.04,0.27,0.00,45.96,0.00,32.36,0.05])
_add("JiaoLiao_Dalian", [0.09,0.09,0.13,0.15,0.11,0.05,19.51,0.10,0.00,0.01,0.84,0.04,0.00,0.17,0.01,0.06,0.04,0.27,0.00,45.74,0.00,32.52,0.05])
_add("JiLu_Tangshan", [0.09,0.11,0.17,0.17,0.13,0.05,19.31,0.13,0.00,0.01,1.07,0.05,0.00,0.18,0.01,0.06,0.04,0.29,0.00,45.57,0.00,32.36,0.08])
_add("JiLu_Baoding", [0.10,0.13,0.21,0.17,0.15,0.05,19.09,0.16,0.00,0.01,1.15,0.06,0.00,0.18,0.01,0.07,0.04,0.30,0.00,45.62,0.00,32.39,0.10])
_add("JiLu_Hengshui", [0.09,0.10,0.15,0.16,0.13,0.05,19.17,0.12,0.00,0.01,1.00,0.05,0.00,0.18,0.01,0.06,0.04,0.28,0.00,45.77,0.00,32.44,0.07])
_add("JiLu_Jinan", [0.09,0.11,0.17,0.16,0.13,0.05,19.21,0.13,0.00,0.01,0.91,0.05,0.00,0.18,0.01,0.06,0.04,0.28,0.00,45.77,0.00,32.46,0.07])
_add("Zhongyuan_Heze", [0.09,0.11,0.17,0.16,0.13,0.05,19.46,0.13,0.00,0.01,0.91,0.05,0.00,0.18,0.01,0.06,0.04,0.28,0.00,45.90,0.00,32.17,0.07])
_add("Zhongyuan_Zhengzhou", [0.10,0.14,0.23,0.17,0.16,0.06,19.53,0.18,0.00,0.01,1.02,0.06,0.00,0.18,0.01,0.07,0.04,0.29,0.00,45.75,0.00,31.69,0.11])
_add("Zhongyuan_Yuncheng", [0.10,0.14,0.23,0.18,0.16,0.06,18.92,0.17,0.00,0.01,1.13,0.06,0.00,0.19,0.01,0.07,0.04,0.30,0.00,45.97,0.00,32.34,0.11])
_add("Zhongyuan_Weinan", [0.11,0.20,0.37,0.19,0.22,0.07,18.69,0.28,0.01,0.01,1.19,0.09,0.00,0.19,0.01,0.08,0.05,0.32,0.01,45.81,0.01,31.83,0.17])
_add("Zhongyuan_Tianshui", [0.13,0.26,0.46,0.22,0.29,0.09,18.27,0.34,0.01,0.02,1.38,0.10,0.00,0.21,0.02,0.09,0.05,0.35,0.01,46.75,0.01,31.16,0.22])
_add("Zhongyuan_Huainan", [0.08,0.09,0.14,0.15,0.13,0.06,21.32,0.10,0.00,0.01,0.78,0.04,0.00,0.17,0.01,0.05,0.03,0.26,0.00,45.95,0.00,30.45,0.06])
_add("Zhongyuan_Hanzhong", [0.09,0.13,0.19,0.17,0.19,0.09,23.03,0.13,0.01,0.01,0.97,0.05,0.00,0.18,0.01,0.05,0.03,0.28,0.01,46.50,0.00,27.78,0.09])
_add("Zhongyuan_Xinyang", [0.08,0.08,0.12,0.14,0.14,0.08,24.92,0.09,0.01,0.01,0.68,0.04,0.00,0.16,0.01,0.04,0.03,0.25,0.00,46.16,0.00,27.02,0.05])

# --- Jianghuai Mandarin ---------------------------------------------------
_add("Jianghuai_Suqian", [0.08,0.07,0.10,0.14,0.11,0.05,21.58,0.07,0.00,0.01,0.62,0.03,0.00,0.17,0.01,0.05,0.03,0.25,0.00,46.05,0.00,30.33,0.03])
_add("Jianghuai_Yancheng", [0.08,0.07,0.09,0.14,0.12,0.06,22.89,0.07,0.00,0.01,0.59,0.03,0.00,0.16,0.01,0.05,0.03,0.24,0.00,46.12,0.00,29.21,0.03])
_add("Jianghuai_Haian", [0.07,0.06,0.09,0.14,0.12,0.06,23.38,0.06,0.00,0.01,0.58,0.03,0.00,0.16,0.01,0.04,0.03,0.24,0.00,46.10,0.00,28.77,0.03])
_add("Jianghuai_Yangzhou", [0.07,0.06,0.09,0.14,0.12,0.06,23.42,0.06,0.00,0.01,0.58,0.03,0.00,0.16,0.01,0.04,0.03,0.24,0.00,46.05,0.00,28.67,0.03])
_add("Jianghuai_Nanjing", [0.08,0.07,0.10,0.14,0.13,0.07,23.78,0.07,0.00,0.01,0.60,0.03,0.00,0.16,0.01,0.04,0.03,0.25,0.00,46.11,0.00,28.27,0.04])
_add("Jianghuai_Chuzhou", [0.08,0.07,0.11,0.14,0.13,0.07,23.44,0.08,0.00,0.01,0.67,0.03,0.00,0.16,0.01,0.05,0.03,0.25,0.00,46.02,0.00,28.51,0.04])
_add("Jianghuai_Hefei", [0.08,0.08,0.11,0.14,0.13,0.07,23.45,0.08,0.00,0.01,0.68,0.04,0.00,0.16,0.01,0.05,0.03,0.25,0.00,46.07,0.00,28.52,0.04])
_add("Jianghuai_Wuhu", [0.07,0.06,0.08,0.14,0.13,0.07,24.50,0.06,0.00,0.01,0.59,0.03,0.00,0.15,0.01,0.04,0.03,0.24,0.00,46.09,0.00,27.57,0.03])
_add("Jianghuai_Tongcheng", [0.07,0.07,0.09,0.14,0.14,0.08,25.83,0.07,0.01,0.01,0.60,0.03,0.00,0.15,0.01,0.04,0.03,0.24,0.00,46.07,0.00,26.31,0.04])
_add("Jianghuai_Huanggang", [0.07,0.05,0.06,0.13,0.14,0.09,27.95,0.04,0.01,0.01,0.56,0.02,0.00,0.14,0.01,0.03,0.02,0.23,0.00,46.20,0.00,24.11,0.02])

# --- SW Mandarin ----------------------------------------------------------
_add("SW_Xiangyang", [0.08,0.08,0.12,0.15,0.15,0.08,24.64,0.09,0.01,0.01,0.71,0.04,0.00,0.16,0.01,0.04,0.03,0.25,0.00,46.16,0.00,27.04,0.05])
_add("SW_Jingzhou", [0.08,0.07,0.09,0.15,0.16,0.09,27.11,0.06,0.01,0.01,0.67,0.03,0.00,0.15,0.01,0.04,0.02,0.24,0.01,46.30,0.00,24.58,0.04])
_add("SW_Changde", [0.07,0.06,0.07,0.14,0.18,0.11,30.03,0.05,0.01,0.01,0.62,0.02,0.00,0.14,0.01,0.03,0.02,0.23,0.01,46.59,0.00,21.56,0.03])
_add("SW_Guangyuan", [0.10,0.16,0.22,0.20,0.26,0.12,23.70,0.15,0.01,0.01,0.96,0.06,0.00,0.19,0.01,0.06,0.03,0.30,0.01,47.59,0.01,25.76,0.10])
_add("SW_Nanchong", [0.09,0.12,0.12,0.19,0.24,0.12,24.69,0.07,0.01,0.01,0.74,0.04,0.00,0.19,0.01,0.04,0.03,0.28,0.01,48.29,0.01,24.66,0.05])
_add("SW_Meishan", [0.08,0.07,0.08,0.16,0.20,0.12,28.97,0.05,0.01,0.01,0.65,0.03,0.00,0.16,0.01,0.03,0.02,0.24,0.01,46.99,0.00,21.97,0.04])
_add("SW_Luzhou", [0.09,0.08,0.09,0.17,0.22,0.14,30.47,0.06,0.01,0.01,0.66,0.03,0.00,0.16,0.01,0.03,0.02,0.25,0.01,47.23,0.01,20.22,0.04])
_add("SW_Ziyang", [0.08,0.06,0.08,0.15,0.21,0.14,33.05,0.05,0.01,0.01,0.60,0.02,0.00,0.15,0.01,0.02,0.01,0.23,0.01,46.94,0.01,18.11,0.04])
_add("SW_Guangan", [0.08,0.06,0.07,0.15,0.20,0.14,32.23,0.04,0.01,0.01,0.61,0.02,0.00,0.15,0.01,0.02,0.01,0.23,0.01,46.89,0.01,19.02,0.03])
_add("SW_Rongchang", [0.07,0.05,0.06,0.14,0.19,0.13,32.55,0.04,0.01,0.00,0.60,0.02,0.00,0.14,0.01,0.02,0.01,0.22,0.01,46.68,0.01,18.98,0.03])
_add("SW_Wushan", [0.08,0.07,0.09,0.15,0.17,0.10,27.54,0.06,0.01,0.01,0.65,0.03,0.00,0.16,0.01,0.03,0.02,0.24,0.01,46.72,0.00,23.90,0.04])
_add("SW_Qujing", [0.09,0.13,0.17,0.18,0.23,0.11,24.67,0.12,0.01,0.01,0.84,0.05,0.00,0.18,0.01,0.05,0.03,0.28,0.01,47.43,0.01,25.31,0.08])
_add("SW_Bijie", [0.08,0.08,0.08,0.17,0.23,0.15,30.86,0.05,0.01,0.01,0.66,0.03,0.00,0.16,0.01,0.03,0.02,0.24,0.01,47.45,0.01,19.64,0.04])
_add("SW_Guilin", [0.07,0.04,0.07,0.13,0.20,0.15,36.23,0.05,0.01,0.00,0.56,0.02,0.00,0.14,0.00,0.02,0.01,0.20,0.01,46.15,0.01,15.77,0.04])

# --- Wu -------------------------------------------------------------------
_add("Wu_Gaochun", [0.07,0.06,0.08,0.14,0.12,0.07,24.44,0.06,0.00,0.01,0.59,0.03,0.00,0.16,0.01,0.04,0.03,0.24,0.00,46.17,0.00,27.64,0.03])
_add("Wu_Danyang", [0.07,0.06,0.09,0.14,0.12,0.06,23.66,0.06,0.00,0.01,0.58,0.03,0.00,0.16,0.01,0.04,0.03,0.24,0.00,46.00,0.00,28.41,0.03])
_add("Wu_Changzhou", [0.07,0.06,0.08,0.14,0.12,0.07,24.30,0.06,0.00,0.01,0.56,0.03,0.00,0.16,0.01,0.04,0.03,0.24,0.00,46.12,0.00,27.88,0.03])
_add("Wu_Suzhou", [0.07,0.06,0.08,0.13,0.12,0.07,24.80,0.06,0.00,0.01,0.55,0.03,0.00,0.15,0.01,0.04,0.03,0.23,0.00,46.06,0.00,27.36,0.03])
_add("Wu_Shanghai", [0.07,0.06,0.08,0.13,0.12,0.07,25.04,0.06,0.00,0.01,0.55,0.03,0.00,0.15,0.01,0.04,0.03,0.23,0.00,46.12,0.00,27.17,0.03])
_add("Wu_Jiaxing", [0.07,0.05,0.07,0.13,0.12,0.07,25.59,0.05,0.00,0.01,0.55,0.03,0.00,0.15,0.01,0.04,0.02,0.23,0.00,46.12,0.00,26.64,0.03])
_add("Wu_Shaoxing", [0.07,0.05,0.07,0.13,0.13,0.08,25.88,0.05,0.01,0.01,0.54,0.03,0.00,0.15,0.01,0.04,0.02,0.23,0.00,46.13,0.00,26.35,0.03])
_add("Wu_Jinhua", [0.07,0.05,0.07,0.13,0.13,0.08,26.72,0.05,0.01,0.01,0.55,0.02,0.00,0.14,0.01,0.03,0.02,0.23,0.00,46.12,0.00,25.54,0.02])
_add("Wu_Quzhou", [0.07,0.04,0.06,0.13,0.14,0.09,27.98,0.04,0.01,0.01,0.53,0.02,0.00,0.14,0.01,0.03,0.02,0.22,0.00,46.07,0.00,24.27,0.02])
_add("Wu_Taizhou", [0.07,0.04,0.06,0.13,0.14,0.09,28.40,0.04,0.01,0.00,0.53,0.02,0.00,0.14,0.01,0.03,0.02,0.22,0.00,46.11,0.00,23.94,0.02])
_add("Wu_Lishui", [0.06,0.04,0.05,0.13,0.14,0.09,29.26,0.04,0.01,0.00,0.50,0.02,0.00,0.13,0.00,0.02,0.02,0.22,0.00,46.09,0.00,23.04,0.02])
_add("Wu_Wenzhou", [0.06,0.04,0.05,0.12,0.14,0.09,29.73,0.04,0.01,0.00,0.51,0.02,0.00,0.13,0.00,0.02,0.02,0.22,0.00,46.08,0.00,22.69,0.02])

# --- Huizhou / Gan / Xiang ------------------------------------------------
_add("Huizhou_Shexian", [0.07,0.06,0.07,0.13,0.13,0.08,26.39,0.05,0.01,0.01,0.57,0.03,0.00,0.15,0.01,0.03,0.02,0.23,0.00,46.03,0.00,25.81,0.03])
_add("Gan_Susong", [0.07,0.05,0.07,0.13,0.14,0.09,27.80,0.05,0.01,0.01,0.59,0.02,0.00,0.14,0.01,0.03,0.02,0.23,0.00,46.15,0.00,24.39,0.03])
_add("Gan_Chongyang", [0.07,0.05,0.08,0.13,0.15,0.10,28.81,0.05,0.01,0.01,0.57,0.02,0.00,0.14,0.01,0.03,0.02,0.22,0.01,46.23,0.00,23.15,0.03])
_add("Gan_Wannian", [0.07,0.05,0.07,0.13,0.15,0.10,29.78,0.05,0.01,0.00,0.54,0.02,0.00,0.14,0.01,0.03,0.02,0.22,0.00,46.72,0.00,22.94,0.03])
_add("Gan_Nanchang", [0.07,0.05,0.07,0.13,0.15,0.10,29.52,0.05,0.01,0.00,0.54,0.02,0.00,0.14,0.01,0.03,0.02,0.22,0.00,46.21,0.00,22.63,0.03])
_add("Gan_Nancheng", [0.06,0.04,0.06,0.13,0.16,0.12,31.05,0.04,0.01,0.00,0.53,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.41,0.00,20.86,0.02])
_add("Gan_Fengcheng", [0.07,0.04,0.06,0.13,0.17,0.12,30.83,0.04,0.01,0.00,0.57,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.44,0.00,20.99,0.03])
_add("Gan_Yuanzhou", [0.06,0.04,0.05,0.12,0.17,0.13,32.20,0.04,0.01,0.00,0.58,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.47,0.00,19.70,0.02])
_add("Gan_Jian", [0.07,0.04,0.06,0.13,0.18,0.13,32.40,0.04,0.01,0.00,0.60,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.59,0.00,19.33,0.03])
_add("Gan_Youxian", [0.06,0.04,0.05,0.13,0.18,0.13,32.81,0.04,0.01,0.00,0.58,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.59,0.00,18.85,0.02])
_add("Xiang_Taojiang", [0.07,0.05,0.06,0.13,0.18,0.13,31.08,0.04,0.01,0.00,0.65,0.02,0.00,0.14,0.00,0.02,0.01,0.22,0.00,46.77,0.00,20.35,0.03])
_add("Xiang_Xiangtan", [0.07,0.05,0.06,0.13,0.18,0.13,31.82,0.04,0.01,0.00,0.61,0.02,0.00,0.14,0.00,0.02,0.01,0.21,0.00,46.75,0.00,19.71,0.03])
_add("Xiang_Hengyang", [0.07,0.04,0.05,0.13,0.19,0.15,33.45,0.03,0.01,0.00,0.60,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.85,0.00,18.11,0.02])
_add("Xiang_Shaoyang", [0.07,0.04,0.05,0.13,0.20,0.15,33.28,0.04,0.01,0.00,0.60,0.02,0.00,0.14,0.00,0.02,0.01,0.21,0.00,47.01,0.00,17.97,0.02])
_add("Xiang_Quanzhou", [0.07,0.03,0.04,0.13,0.21,0.18,36.55,0.02,0.01,0.00,0.54,0.01,0.00,0.13,0.00,0.01,0.01,0.19,0.01,47.05,0.00,14.77,0.02])

# --- Min / Hakka / Yue ----------------------------------------------------
_add("Min_Minbei", [0.06,0.04,0.05,0.12,0.16,0.12,31.65,0.04,0.01,0.00,0.57,0.02,0.00,0.13,0.00,0.02,0.01,0.21,0.00,46.26,0.00,20.40,0.02])
_add("Min_Hokchew", [0.06,0.03,0.03,0.12,0.16,0.12,32.35,0.02,0.01,0.00,0.50,0.01,0.00,0.12,0.00,0.01,0.01,0.20,0.00,46.31,0.00,19.82,0.01])
_add("Min_Hokkien", [0.06,0.03,0.04,0.12,0.17,0.12,33.53,0.03,0.01,0.00,0.55,0.01,0.00,0.12,0.00,0.01,0.01,0.20,0.00,46.20,0.00,18.77,0.02])
_add("Min_Teochew", [0.06,0.02,0.04,0.12,0.17,0.13,34.35,0.03,0.01,0.00,0.52,0.01,0.00,0.11,0.00,0.01,0.01,0.20,0.00,46.28,0.00,17.91,0.02])
_add("Min_Leizhou", [0.06,0.02,0.03,0.12,0.19,0.16,38.22,0.02,0.01,0.00,0.48,0.01,0.00,0.12,0.00,0.01,0.00,0.18,0.01,46.37,0.00,14.06,0.02])
_add("Hakka_Changting", [0.06,0.03,0.05,0.12,0.17,0.13,33.39,0.03,0.01,0.00,0.56,0.01,0.00,0.12,0.00,0.01,0.01,0.20,0.00,46.40,0.00,18.65,0.02])
_add("Hakka_Yudu", [0.06,0.03,0.04,0.12,0.18,0.14,33.83,0.03,0.01,0.00,0.54,0.01,0.00,0.12,0.00,0.01,0.01,0.20,0.00,46.48,0.00,18.04,0.02])
_add("Hakka_Meizhou", [0.06,0.03,0.04,0.12,0.19,0.14,35.57,0.03,0.01,0.00,0.55,0.01,0.00,0.12,0.00,0.01,0.01,0.19,0.00,46.47,0.00,16.53,0.02])
_add("Hakka_Heyuan", [0.06,0.02,0.03,0.12,0.19,0.15,36.71,0.02,0.01,0.00,0.51,0.01,0.00,0.12,0.00,0.01,0.00,0.19,0.00,46.42,0.00,15.40,0.02])
_add("Yue_Shunde", [0.07,0.03,0.04,0.12,0.20,0.17,38.69,0.03,0.01,0.00,0.43,0.01,0.00,0.13,0.00,0.01,0.01,0.18,0.01,46.35,0.00,13.48,0.02])
_add("Yue_Enping", [0.07,0.03,0.06,0.12,0.21,0.17,38.77,0.04,0.01,0.00,0.44,0.01,0.00,0.13,0.00,0.01,0.01,0.18,0.01,46.33,0.00,13.26,0.03])
_add("Yue_Fengkai", [0.07,0.02,0.03,0.12,0.21,0.18,39.81,0.02,0.01,0.00,0.42,0.01,0.00,0.14,0.00,0.01,0.00,0.18,0.01,46.28,0.00,12.16,0.01])
_add("Yue_Wuzhou", [0.07,0.02,0.01,0.12,0.21,0.19,40.48,0.01,0.01,0.01,0.43,0.01,0.01,0.14,0.01,0.01,0.00,0.18,0.01,46.36,0.01,11.71,0.01])

# --- Province-level mixed profiles ---------------------------------------
_add("Prov_InnerMongolia", [0.22,0.49,1.57,0.35,0.46,0.13,17.05,1.36,0.01,0.02,1.94,0.76,0.00,0.24,0.02,0.72,0.13,0.44,0.01,41.94,0.01,31.06,1.06])
_add("Prov_Gansu", [0.19,0.36,0.78,0.30,0.38,0.12,19.19,0.61,0.01,0.02,1.01,0.22,0.00,0.24,0.02,0.20,0.11,0.34,0.01,45.21,0.01,30.28,0.41])
_add("Prov_Beijing", [0.15,0.21,0.37,0.26,0.23,0.10,19.79,0.29,0.00,0.01,0.89,0.12,0.00,0.22,0.01,0.12,0.09,0.30,0.00,45.32,0.00,31.30,0.19])
_add("Prov_Shaanxi", [0.20,0.33,0.60,0.34,0.33,0.14,18.93,0.47,0.01,0.01,0.96,0.16,0.00,0.26,0.01,0.15,0.14,0.32,0.01,44.82,0.01,31.51,0.30])
_add("Prov_Liaoning", [0.15,0.21,0.31,0.27,0.22,0.10,19.34,0.24,0.00,0.01,1.03,0.07,0.00,0.22,0.01,0.08,0.09,0.31,0.00,45.00,0.00,32.19,0.14])
_add("Prov_Jilin", [0.14,0.16,0.19,0.26,0.18,0.10,19.21,0.15,0.00,0.01,0.86,0.05,0.00,0.22,0.01,0.06,0.09,0.29,0.00,45.27,0.00,32.64,0.08])
_add("Prov_Shanxi", [0.17,0.27,0.46,0.29,0.28,0.11,18.51,0.35,0.00,0.01,1.01,0.10,0.00,0.24,0.01,0.09,0.11,0.32,0.00,45.25,0.01,32.21,0.21])
_add("Prov_Hebei", [0.16,0.20,0.26,0.28,0.21,0.11,19.26,0.20,0.00,0.01,0.83,0.06,0.00,0.24,0.01,0.07,0.10,0.29,0.00,45.34,0.00,32.09,0.11])
_add("Prov_Heilongjiang", [0.16,0.21,0.35,0.27,0.23,0.10,18.75,0.28,0.00,0.01,0.84,0.11,0.00,0.24,0.01,0.12,0.10,0.29,0.00,45.40,0.00,32.35,0.18])
_add("Prov_Shandong", [0.12,0.15,0.27,0.20,0.17,0.07,19.49,0.22,0.00,0.01,0.74,0.09,0.00,0.20,0.01,0.10,0.06,0.27,0.00,45.74,0.00,31.94,0.14])
_add("Prov_Henan", [0.16,0.22,0.37,0.28,0.24,0.11,19.65,0.29,0.00,0.01,0.74,0.12,0.00,0.24,0.01,0.12,0.11,0.28,0.00,45.55,0.00,31.27,0.19])
_add("Prov_Jiangsu", [0.11,0.12,0.14,0.21,0.16,0.09,22.90,0.10,0.00,0.01,0.62,0.04,0.00,0.19,0.01,0.05,0.06,0.25,0.00,45.95,0.00,28.91,0.06])
_add("Prov_Shanghai", [0.11,0.10,0.10,0.20,0.16,0.10,24.35,0.07,0.00,0.01,0.59,0.03,0.00,0.19,0.01,0.04,0.06,0.24,0.00,45.96,0.00,27.65,0.04])
_add("Prov_Anhui", [0.11,0.14,0.27,0.20,0.18,0.09,23.50,0.22,0.00,0.01,0.65,0.11,0.00,0.19,0.01,0.11,0.06,0.25,0.00,45.68,0.00,28.05,0.15])
_add("Prov_Zhejiang", [0.10,0.09,0.08,0.19,0.16,0.11,26.22,0.06,0.01,0.01,0.55,0.03,0.00,0.18,0.01,0.04,0.05,0.23,0.00,46.10,0.00,25.76,0.03])
_add("Prov_Hubei", [0.11,0.10,0.09,0.21,0.18,0.12,27.13,0.07,0.01,0.01,0.59,0.03,0.00,0.19,0.01,0.04,0.06,0.24,0.01,46.27,0.00,24.51,0.04])
_add("Prov_Yunnan", [0.13,0.17,0.22,0.24,0.29,0.15,26.38,0.15,0.01,0.01,0.65,0.05,0.00,0.22,0.01,0.05,0.06,0.27,0.01,47.56,0.01,23.25,0.10])
_add("Prov_Sichuan", [0.12,0.12,0.11,0.24,0.23,0.16,29.17,0.07,0.01,0.01,0.55,0.03,0.00,0.19,0.01,0.03,0.06,0.23,0.01,46.65,0.01,21.94,0.05])
_add("Prov_Jiangxi", [0.10,0.08,0.09,0.19,0.19,0.13,30.75,0.07,0.01,0.00,0.51,0.02,0.00,0.16,0.00,0.03,0.05,0.21,0.00,45.98,0.00,21.37,0.04])
_add("Prov_Chongqing", [0.12,0.11,0.09,0.24,0.23,0.17,30.79,0.06,0.01,0.01,0.57,0.03,0.00,0.19,0.01,0.03,0.06,0.23,0.01,46.49,0.00,20.52,0.04])
_add("Prov_Hunan", [0.11,0.08,0.05,0.21,0.19,0.15,31.68,0.04,0.01,0.00,0.58,0.02,0.00,0.17,0.00,0.02,0.05,0.21,0.00,46.03,0.00,20.37,0.02])
_add("Prov_Fujian", [0.10,0.07,0.04,0.21,0.19,0.15,32.40,0.02,0.01,0.00,0.47,0.01,0.00,0.17,0.00,0.02,0.05,0.20,0.00,45.85,0.00,20.02,0.01])
_add("Prov_Guangdong", [0.09,0.06,0.04,0.18,0.21,0.17,36.69,0.03,0.01,0.00,0.42,0.01,0.00,0.15,0.00,0.01,0.04,0.18,0.01,46.13,0.00,15.55,0.02])
_add("Prov_Guangxi", [0.09,0.04,0.03,0.16,0.21,0.17,38.14,0.02,0.01,0.00,0.42,0.01,0.00,0.15,0.00,0.01,0.02,0.18,0.01,46.38,0.01,13.96,0.02])

# --- non-Han MDLP K23b reference populations for modeling Yunnan and Hainan ---
_add("Tibetian_Madou", [0.35,1.19,0.41,0.75,1.6,0.22,0.09,0.11,0.03,0.07,1.85,0.24,0.02,0.53,0.07,0.26,0.08,0.7,0.03,60.85,0.06,30.38,0.11])
_add("Naxi", [0.11,0,0,0.3,0.29,0.27,9.84,0,0,0,0.96,0,0,0.35,0,0,0,0.53,0,63.5,0,23.85,0])
_add("Yi", [0.11,0,0,0.5,0.16,0.23,10.53,0,0,0,0.98,0,0,0.23,0.02,0,0,0.33,0,64.07,0,22.84,0])
_add("Hmong", [0.26,0.19,0.22,0.42,0.51,0.57,37.41,0.06,0.07,0.01,0.74,0.24,0.11,0.26,0.04,0.15,0.02,0.37,0.24,48.31,0.05,9.62,0.13])
_add("Lahu", [0.14,0.01,0,0.2,0.64,0.76,32.77,0,0,0,1.16,0,0,0.26,0,0,0,0.22,0,62.77,0,1.07,0])
_add("Zhuang", [0.23,0.08,0.01,0.24,0.31,0.62,46.18,0.01,0.03,0.07,0.83,0,0.03,0.37,0.09,0.06,0,0.32,0.13,43.93,0.03,6.38,0.04])
_add("Jiamao", [0.49,0.13,0.05,0.35,0.43,0.49,46.24,0.01,0.04,0.06,0.76,0.05,0.09,0.68,0.04,0.01,0.09,0.24,0.02,42.67,0.02,7,0.04])
_add("Dai", [0.03,0,0,0.06,0.19,0.12,49.92,0,0,0,0.15,0,0,0.06,0,0,0,0.05,0,49.02,0,0.41,0])


# --- Blended profiles for the northwestern/southwestern "other" regions ---
def _blend(*pairs):
    v = sum(w * REF[k] for k, w in pairs)
    return v / v.sum()

REF["Prov_Xinjiang"] = _blend(
    ("Prov_Henan", 0.45), ("Prov_Gansu", 0.30), ("Prov_Shaanxi", 0.15),
    ("Prov_Sichuan", 0.10))
REF["Prov_Qinghai"] = _blend(
    ("Prov_Gansu", 0.45), ("Prov_Sichuan", 0.30), ("Prov_Henan", 0.25))
REF["Prov_Ningxia"] = _blend(
    ("Prov_Gansu", 0.45), ("Prov_Henan", 0.35), ("Prov_Shaanxi", 0.20))
REF["Prov_Tibet"] = _blend(
    ("Prov_Sichuan", 0.60), ("Prov_Henan", 0.20), ("Prov_Gansu", 0.20))

REF["Shaannan_Blend"] = _blend(
    ("Zhongyuan_Hanzhong", 0.60), ("SW_Guangyuan", 0.40))

# --- Blended profiles for modeling local admixture offset for Yunnan and Hainan ---
REF["Hani_proxy"] = _blend(
    ("Prov_Yunnan", 0.50), ("Lahu", 0.35))
REF["Yunnan_indigenous"] = _blend(
    ("Yi", 0.40),("Hani_proxy", 0.15), ("Dai", 0.15), ("Hmong", 0.10), ("Naxi", 0.05), ("Tibetian_Madou", 0.05), ("Zhuang", 0.10))
REF["Yunnan_admixed"] = _blend(
    ("Prov_Yunnan", 0.90), ("Yunnan_indigenous", 0.10))

# Guangxi REF entries
# ---------------------------------------------------------------------------
# Goulou: Yue_Wuzhou is a Teng County sample, which is a Goulou locality.

# Yongxun: no Yongxun profile available. Yue_Enping (Siyi, Guangdong) is a placeholder baseline; blend with Zhuang to approximate the documented Kra-Dai admixture in Guangxi Yue speakers. 
# https://www.researchgate.net/journal/BMC-Biology-1741-7007/publication/378772566_Differentiated_adaptative_genetic_architecture_and_language-related_demographical_history_in_South_China_inferred_from_619_genomes_from_56_populations/links/65e934e8c3b52a11701bad17/Differentiated-adaptative-genetic-architecture-and-language-related-demographical-history-in-South-China-inferred-from-619-genomes-from-56-populations.pdf
REF["Guangxi_Yue_Yongxun"] = _blend(("Yue_Enping", 0.70), ("Zhuang", 0.30))
# Pinghua: SW_Guilin is a Mandarin placeholder; the 2024 GPH study estimates ~43% Zhuang-related ancestry, so blend accordingly.
REF["Guangxi_Pinghua"] = _blend(("SW_Guilin", 0.57), ("Zhuang", 0.43))


REF["Hainan_Li_proxy"] = _blend(
    ("Jiamao", 0.50), ("Zhuang", 0.50))
# Dialect-specific admixture rates (Deepseek cited this: https://www.nature.com/articles/s41431-020-0599-7#1)
REF["Hainan_Hainanese"] = _blend(("Min_Leizhou", 0.55), ("Hainan_Li_proxy", 0.45))
#REF["Hainan_Hakka"]     = _blend(("Hakka_Heyuan", 0.65), ("Hainan_Li_proxy", 0.35))
#REF["Hainan_Yue"]       = _blend(("Yue_Shunde",   0.85), ("Hainan_Li_proxy", 0.15))
#REF["Hainan_Other"]     = _blend(("Prov_Guangdong", 0.80), ("Hainan_Li_proxy", 0.20))
REF["Hainan_Other"]     = _blend(("Prov_Guangdong", 0.90), ("Hainan_Li_proxy", 0.10))


for k in REF:
    REF[k] = np.clip(REF[k], 0, None)
    REF[k] = REF[k] / REF[k].sum()

print(f"Loaded {len(REF)} reference profiles.")


# ============================================================
# CELL 3 — Province definitions + within-group covariance
# ============================================================
PROVINCES = {
    # Sichuan with 1982 Chongqing retroactively subtracted
    "Sichuan":   (69.9, [("SC_Chengdu_Chongqing1", 0.32, "Prov_Sichuan"),   # core Chengdu plain
                         ("SC_Chengdu_Chongqing2", 0.20, "SW_Nanchong"),    # east-central basin
                         ("SC_Chengdu_Chongqing3", 0.12, "SW_Guangan"),     # south-central
                         ("SC_Minjiang",          0.24, "SW_Meishan"),      # south/west, Min River valley
                         ("SC_Renfu",             0.07, "SW_Ziyang"),       # Tuo River valley
                         ("SC_Yamian",            0.05, "SW_Guangyuan")]),  # far west
    # 1982 Chongqing retroactive
    "Chongqing": (26.1, [("CQ_Chengdu_Chongqing", 0.85, "Prov_Chongqing"),
                         ("CQ_Minjiang",          0.15, "SW_Meishan")]),
    "Shandong":  (74.0, [("SD_JiaoLiao", 0.38, "JiaoLiao_Yantai"),
                         ("SD_JiLu",     0.42, "JiLu_Jinan"),
                         ("SD_Zhongyuan", 0.20, "Zhongyuan_Heze")]),
    "Henan":     (74.0, [("HEN_Zhongyuan", 0.88, "Zhongyuan_Zhengzhou"),
                         ("HEN_Jin",       0.09, "Jin_Shaanxi_Yulin"),
                         ("HEN_Jianghuai", 0.03, "Jianghuai_Huanggang")]),
    "Hebei":     (52.0, [("HEB_JiLu",     0.87, "JiLu_Baoding"),
                         ("HEB_Jin",       0.09, "Prov_Shanxi"),
                         ("HEB_Beijing",   0.04, "Prov_Beijing")]),
    # revision to Zhongyuan proxy
    "Jiangsu":   (60.0, [("JS_Zhongyuan",   0.25, "Zhongyuan_Huainan"),
                         ("JS_Jianghuai_Hongchao",   0.45, "Jianghuai_Nanjing"),
                         ("JS_Jianghuai_Nantong",   0.45, "Jianghuai_Nanjing"),
                         ("JS_Wu_Suzhou",   0.12, "Wu_Suzhou"),
                         ("JS_Wu_Changzhou", 0.08, "Wu_Changzhou")]),
    # Guangdong: subtract Hainan's ~4.8M Han (1982)
    "Guangdong": (51.2, [("GD_Yue",             0.47, "Yue_Shunde"),
                         ("GD_Hakka",           0.28, "Hakka_Meizhou"),
                         ("GD_Teochew",         0.20, "Min_Teochew"),
                         ("GD_Leizhou",         0.03, "Min_Leizhou"),
                         ("GD_Other",           0.02, "Prov_Guangdong")]),
    # Hainan: carved out; revised proxy
    "Hainan":    (4.8,  [("HAN_Hainanese",       0.72, "Hainan_Hainanese"),
                         ("HAN_Other",           0.28, "Hainan_Other")]),
    "Hunan":     (52.0, [("HUN_Xiang_New",       0.45, "Xiang_Xiangtan"),
                         ("HUN_Xiang_Old",       0.20, "Xiang_Shaoyang"),
                         ("HUN_SW_Mandarin",     0.25, "SW_Changde"),
                         ("HUN_Gan",             0.05, "Gan_Youxian"),
                         ("HUN_Hakka",           0.05, "Hakka_Yudu")]),
    # revision to Anhui
    "Anhui":     (48.0, [("AH_Zhongyuan",   0.45, "Zhongyuan_Huainan"),
                         ("AH_Jianghuai_Hongchao", 0.24, "Jianghuai_Hefei"),
                         ("AH_Jianghuai_Huangxiao", 0.05, "Jianghuai_Huanggang"),
                         ("AH_Gan",         0.14, "Gan_Susong"),
                         ("AH_Wu_Xuancheng", 0.06, "Wu_Quzhou"),   # proxy; no Anhui Wu profile
                         ("AH_Huizhou",     0.06, "Huizhou_Shexian")]),
    "Hubei":     (46.0, [("HUB_Jianghuai",       0.32, "Jianghuai_Huanggang"),
                         ("HUB_SW",              0.62, "Prov_Hubei"),
                         ("HUB_Gan",             0.06, "Gan_Chongyang")]),
    "Zhejiang":  (38.0, [("ZJ_Taihu",    0.50, "Wu_Shaoxing"),      # northern Wu core
                         ("ZJ_Oujiang",  0.13, "Wu_Wenzhou"),      # Wenzhou (very distinct)
                         ("ZJ_Jinqu",    0.15, "Wu_Jinhua"),       # Jinhua/Quzhou
                         ("ZJ_Shangli",  0.09, "Wu_Lishui"),       # Lishui/southern Quzhou
                         ("ZJ_Taizhou",  0.13, "Wu_Taizhou")]),    # Taizhou
    # Updated Guangxi model
    "Guangxi":   (22.5, [("GX_Yue_Goulou",   0.32, "Yue_Wuzhou"),            # direct Goulou sample
                         ("GX_Yue_Yongxun",  0.13, "Guangxi_Yue_Yongxun"),   # placeholder + Zhuang
                         ("GX_SW_Mandarin",  0.26, "SW_Guilin"),             # Gui-Liu, not heavily admixed beyond model
                         ("GX_Hakka",        0.16, "Hakka_Meizhou"),         # Guangdong-derived Guangxi Hakka
                         ("GX_Pinghua",      0.09, "Guangxi_Pinghua"),       # placeholder + Zhuang
                         ("GX_Xiang",        0.03, "Xiang_Quanzhou")]),        # northern border counties
    "Liaoning":  (32.0, [("Liaoning",        1.00, "Prov_Liaoning")]),
    "Jiangxi":   (32.0, [("JX_Gan_ChangDu", 0.35, "Gan_Nanchang"),
                         ("JX_Gan_JiCha",   0.20, "Gan_Jian"),
                         ("JX_Gan_FuGuang", 0.15, "Gan_Fengcheng"),
                         ("JX_Hakka",       0.20, "Hakka_Yudu"),
                         ("JX_Wu_Min_border", 0.10, "Wu_Quzhou")]),
    "Heilongjiang": (32.0, [("Heilongjiang", 1.00, "Prov_Heilongjiang")]),
    "Shaanxi":   (28.0, [("SX_Guanzhong", 0.48, "Zhongyuan_Weinan"),
                         ("SX_Shaannan",  0.22, "Zhongyuan_Hanzhong"),
                         ("SX_Jin",       0.30, "Jin_Shaanxi_Yulin")]),
    "Shanxi":    (24.0, [("SW_Jin",             0.80, "Prov_Shanxi"),
                         ("SW_Zhongyuan",       0.20, "Zhongyuan_Yuncheng")]),
    "Fujian":    (25.0, [("FJ_Hokkien",         0.45, "Min_Hokkien"),
                         ("FJ_Hokchew",         0.25, "Min_Hokchew"),
                         ("FJ_Minbei",          0.10, "Min_Minbei"),
                         ("FJ_Hakka",           0.15, "Hakka_Changting"),
                         ("FJ_Other",           0.05, "Prov_Fujian")]),
    "Jilin":     (22.0, [("Jilin",           1.00, "Prov_Jilin")]),
    "Gansu":     (19.0, [("GS_LanYin",          0.50, "LanYin_Gansu"),
                         ("GS_Zhongyuan",       0.50, "Zhongyuan_Tianshui")]),
    "InnerMongolia": (17.0, [("InnerMongolia", 1.00, "Prov_InnerMongolia")]),
    "Yunnan":    (22.0, [("YUN_SW_Kunming",      0.50, "Prov_Yunnan"),
                         ("YUN_SW_Qujing",       0.25, "SW_Qujing"),
                         ("YUN_SW_West",         0.15, "SW_Guangyuan"),
                         ("YUN_Minority_Admixed", 0.10, "Yunnan_admixed")]),
    "Guizhou":   (21.0, [("GZ_SW_North",        0.55, "SW_Bijie"),
                         ("GZ_SW_Central",      0.30, "Prov_Chongqing"),
                         ("GZ_SW_South",        0.15, "SW_Guilin")]),
    "Beijing":   (9.0,  [("Beijing",         1.00, "Prov_Beijing")]),
    "Shanghai":  (11.0, [("Shanghai",        1.00, "Prov_Shanghai")]),
    "Xinjiang":  (5.3,  [("Xinjiang",        1.00, "Prov_Xinjiang")]),
    "Qinghai":   (2.4,  [("Qinghai",         1.00, "Prov_Qinghai")]),
    "Ningxia":   (3.2,  [("Ningxia",         1.00, "Prov_Ningxia")]),
    "Tibet":     (0.9,  [("Tibet",           1.00, "Prov_Tibet")]),
}

print(f"{len(PROVINCES)} provinces, total Han pop weight = "
      f"{sum(p[0] for p in PROVINCES.values()):.1f} M")

# ---------------------------------------------------------------------------
# Within-group covariance (23x23, proportion units).
# Fallback is isotropic with marginal SD = 0.005 (~0.5 pp per component).
# The sum-zero fix in draw_ancestry removes the renormalization bias.
# ---------------------------------------------------------------------------
def default_within_group_cov(marginal_sd=0.005):
    return np.eye(len(COMPONENTS)) * (marginal_sd ** 2)

WITHIN_GROUP_COV = default_within_group_cov(0.005)   # <-- override with real Sigma
print(f"WITHIN_GROUP_COV: mean diag SD ~ "
      f"{np.sqrt(np.diag(WITHIN_GROUP_COV)).mean():.4f}")


# ============================================================
# CELL 4 — Simulation functions (sum-zero + big-three constraint)
# ============================================================
BIG3 = ["South_East_Asian", "Austronesian", "Tungus-Altaic"]
BIG3_IDX = [COMPONENTS.index(c) for c in BIG3]

# Profiles whose distinctive small-component composition should be
# preserved even when a global big3_center is set.
SPECIAL_PROFILES = {
    "Prov_InnerMongolia", "Prov_Gansu", "Prov_Xinjiang",
    "Prov_Qinghai", "Prov_Ningxia", "Prov_Tibet",
    "LanYin_Gansu", "Zhongyuan_Tianshui", "Zhongyuan_Weinan",
    "Jin_Shaanxi_Yulin", "Jin_Shanxi_Lvliang",
}

def _largest_remainder(total, shares):
    shares = np.asarray(shares, dtype=float)
    shares = shares / shares.sum()
    raw = total * shares
    counts = np.floor(raw).astype(int)
    remainder = total - counts.sum()
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return counts

def allocate_province_counts(n):
    provs = list(PROVINCES.keys())
    pops = np.array([PROVINCES[p][0] for p in provs], dtype=float)
    shares = pops / pops.sum()
    counts = _largest_remainder(n, shares)
    assert counts.sum() == n
    return dict(zip(provs, counts)), dict(zip(provs, shares))

def allocate_dialect_counts(prov, n_prov):
    groups = PROVINCES[prov][1]
    names  = [g[0] for g in groups]
    shares = np.array([g[1] for g in groups], dtype=float)
    shares = shares / shares.sum()
    counts = _largest_remainder(n_prov, shares)
    assert counts.sum() == n_prov, (prov, n_prov, counts.sum())
    return [(names[i], groups[i][2], shares[i], int(counts[i]))
            for i in range(len(groups))]

def _resolve_cov(cov, profile_key):
    if cov is None: return None
    if isinstance(cov, dict):
        if profile_key in cov: return cov[profile_key]
        if "_pooled" in cov: return cov["_pooled"]
        return next(iter(cov.values()))
    return cov

def draw_ancestry(profile_key, rng, cov=None, scale=1.0,
                  big3_center=None, big3_sd=0.005, big3_floor=0.97):
    """
    Draw one individual's 23-component vector.
    Stage 1: sum-zero noise around mu (Candidate-2 fix).
    Stage 2: rescale big-three sum to a narrow band around a target.
    """
    mu = np.clip(REF[profile_key], 1e-6, None)
    Sigma = _resolve_cov(cov, profile_key)
    if Sigma is None:
        return mu / mu.sum()

    # Stage 1: sum-zero noise
    eps = rng.multivariate_normal(np.zeros(len(mu)), Sigma * (scale ** 2))
    eps -= eps.mean()
    v = np.clip(mu + eps, 0.0, None)
    v /= v.sum()

    # Stage 2: constrain big-three sum
    if big3_center is None or profile_key in SPECIAL_PROFILES:
        center = mu[BIG3_IDX].sum()
    else:
        center = big3_center
    target = rng.normal(center, big3_sd)
    target = max(target, big3_floor)
    target = min(target, 1.0 - 1e-6)

    current = v[BIG3_IDX].sum()
    if current > 0:
        v[BIG3_IDX] *= target / current
    rest_mask = np.ones(len(v), dtype=bool); rest_mask[BIG3_IDX] = False
    rest = v[rest_mask].sum()
    if rest > 0:
        v[rest_mask] *= (1.0 - target) / rest
    v = np.clip(v, 0.0, None)
    return v / v.sum()

def simulate_genotypes(comps, n_snp=20000, seed=42, sparsity=0.5):
    rng = np.random.default_rng(seed + 1)
    n, k = comps.shape
    beta = rng.normal(0, 0.5, size=(n_snp, k))
    beta[rng.random((n_snp, k)) < sparsity] = 0.0
    intercept = rng.normal(0, 0.3, size=n_snp)
    comps_c = comps - comps.mean(axis=0, keepdims=True)
    p = 1.0 / (1.0 + np.exp(-(comps_c @ beta.T + intercept)))
    return rng.binomial(2, np.clip(p, 0.01, 0.99)).astype(np.int8)

def run_simulation(n=5000, n_snp=0, seed=42,
                   cov=None, scale=1.0,
                   big3_center=None, big3_sd=0.005, big3_floor=0.97,
                   out_prefix="han_simulated", verbose=True):
    rng = np.random.default_rng(seed)
    prov_counts, prov_shares = allocate_province_counts(n)

    meta_rows, comps_list = [], []
    indiv = 0
    for prov, n_prov in prov_counts.items():
        if n_prov == 0: continue
        for dialect, profile_key, share, n_dial in \
                allocate_dialect_counts(prov, n_prov):
            for _ in range(n_dial):
                comps_list.append(
                    draw_ancestry(profile_key, rng, cov=cov, scale=scale,
                                  big3_center=big3_center,
                                  big3_sd=big3_sd, big3_floor=big3_floor))
                meta_rows.append({"individual": indiv, "province": prov,
                                  "dialect": dialect, "profile_key": profile_key,
                                  "prov_share": prov_shares[prov],
                                  "dialect_share": share})
                indiv += 1

    meta = pd.DataFrame(meta_rows)
    comps = np.vstack(comps_list)
    anc = pd.DataFrame(comps * 100.0, columns=COMPONENTS)
    anc.insert(0, "dialect",  meta["dialect"].values)
    anc.insert(0, "province", meta["province"].values)
    anc.insert(0, "individual", meta["individual"].values)

    G = None
    if n_snp > 0:
        G = simulate_genotypes(comps, n_snp=n_snp, seed=seed)

    anc.to_csv(f"{out_prefix}_ancestry.csv", index=False, float_format="%.4f")
    meta.to_csv(f"{out_prefix}_meta.csv", index=False, float_format="%.4f")
    if G is not None: np.save(f"{out_prefix}_genotypes.npy", G)

    if verbose:
        print(f"Total individuals: {len(meta)}\n")
        print("Province counts (target vs realized):")
        tbl = (meta.groupby("province").size().rename("realized").to_frame()
               .join(pd.Series(prov_counts, name="target"))
               .join(pd.Series(prov_shares, name="share").round(5)))
        print(tbl.sort_values("target", ascending=False).to_string())

        # Big-three diagnostic
        big3_sum = anc[BIG3].sum(axis=1)
        print(f"\nBig-three (SEA+Austro+TA) sum: mean={big3_sum.mean():.2f}%, "
              f"SD={big3_sum.std():.2f}, min={big3_sum.min():.2f}, "
              f"max={big3_sum.max():.2f}")
        print(f"Samples below 97%: {(big3_sum < 97).sum()} "
              f"({100*(big3_sum < 97).mean():.1f}%)")

        SEA = "South_East_Asian"
        total_pop = sum(p[0] for p in PROVINCES.values())
        frame_sea = sum((pop*share/total_pop)*REF[key][COMPONENTS.index(SEA)]
                        for prov,(pop,groups) in PROVINCES.items()
                        for _,share,key in groups)
        print(f"\nFrame-weighted SEA mean: {frame_sea*100:.3f}%")
        print(f"Realized simulated SEA mean: {anc[SEA].mean():.3f}%")

        print(f"\nWrote: {out_prefix}_ancestry.csv, {out_prefix}_meta.csv"
              + (f", {out_prefix}_genotypes.npy" if G is not None else ""))

    return meta, anc, G

print("Functions defined.")

# ============================================================
# CELL 5 — Run it
# ============================================================
N_INDIVIDUALS = 1000
N_SNPS        = 0
SEED          = 42
PREFIX        = "han_simulated"
SCALE         = 1.0

meta, anc, G = run_simulation(
    n=N_INDIVIDUALS, n_snp=N_SNPS, seed=SEED,
    cov=WITHIN_GROUP_COV, scale=SCALE,
    big3_center=0.985,   # target 98.5% big-three sum
    big3_sd=0.005,       # ±0.5 pp band around target
    big3_floor=0.97,     # hard floor at 97%
    out_prefix=PREFIX, verbose=True,
)

print("\n--- Ancestry preview ---")
display(anc.iloc[:5, :8])
print("\n--- Metadata preview ---")
display(meta.head())
