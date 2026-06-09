import os
import pandas as pd
import pyedflib
import mne


edf_path = "data/raw/liu.edf"
csv_path = "data/raw/liu.csv"


def read_csv_auto(path):
    for enc in ["utf-8-sig", "gbk", "gb18030", "utf-8"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("无法自动识别 CSV 编码，请手动指定 encoding。")


def classify_channel_name(name: str) -> str:
    s = name.lower()

    eeg_keys = ["eeg", "f3", "f4", "c3", "c4", "o1", "o2", "cz", "fz", "pz"]
    eog_keys = ["eog", "e1", "e2", "loc", "roc", "leog", "reog"]
    emg_keys = ["emg", "chin", "submental", "mental", "chin1", "chin2"]
    ecg_keys = ["ecg", "ekg"]
    spo2_keys = ["spo2", "sao2", "oxygen", "oximeter"]
    resp_keys = ["airflow", "flow", "thor", "abd", "chest", "nasal", "resp"]

    if any(k in s for k in eeg_keys):
        return "EEG?"
    if any(k in s for k in eog_keys):
        return "EOG?"
    if any(k in s for k in emg_keys):
        return "EMG?"
    if any(k in s for k in ecg_keys):
        return "ECG?"
    if any(k in s for k in spo2_keys):
        return "SpO2?"
    if any(k in s for k in resp_keys):
        return "Resp?"
    return "Other"


def inspect_edf_header(path):
    f = pyedflib.EdfReader(path)

    try:
        labels = f.getSignalLabels()
        sample_rates = f.getSampleFrequencies()
        n_samples = f.getNSamples()
        headers = f.getSignalHeaders()

        rows = []
        for i, label in enumerate(labels):
            sr = float(sample_rates[i])
            ns = int(n_samples[i])
            h = headers[i]

            rows.append({
                "index": i,
                "label": label,
                "guess_type": classify_channel_name(label),
                "sample_rate_hz": sr,
                "n_samples": ns,
                "duration_sec": ns / sr if sr > 0 else None,
                "unit": h.get("dimension", ""),
                "physical_min": h.get("physical_min", ""),
                "physical_max": h.get("physical_max", ""),
                "digital_min": h.get("digital_min", ""),
                "digital_max": h.get("digital_max", ""),
                "prefilter": h.get("prefilter", ""),
                "transducer": h.get("transducer", ""),
            })

        df = pd.DataFrame(rows)

        print("\n===== EDF 基本信息 =====")
        print("文件:", path)
        print("开始时间:", f.getStartdatetime())
        print("通道数:", f.signals_in_file)

        duration = df["duration_sec"].max()
        print("估计总时长:", duration, "秒")
        print("估计总时长:", duration / 3600, "小时")
        print("按 30 秒切分的 epoch 数:", int(duration // 30))

        print("\n===== 通道信息 =====")
        print(df.to_string(index=False))

        df.to_csv("edf_channel_overview.csv", index=False, encoding="utf-8-sig")
        print("\n已保存通道信息到 edf_channel_overview.csv")

        return df, duration

    finally:
        f.close()


def inspect_label_csv(path, edf_duration_sec=None):
    label_df = read_csv_auto(path)

    print("\n===== CSV 标注信息 =====")
    print("文件:", path)
    print("列名:", list(label_df.columns))
    print("前 10 行:")
    print(label_df.head(10).to_string(index=False))

    if "睡眠阶段" in label_df.columns:
        print("\n睡眠阶段分布:")
        print(label_df["睡眠阶段"].value_counts(dropna=False))

    print("\nCSV 行数:", len(label_df))
    print("按 30 秒估计的标注总时长:", len(label_df) * 30, "秒")
    print("按 30 秒估计的标注总时长:", len(label_df) * 30 / 3600, "小时")

    if edf_duration_sec is not None:
        edf_epoch_count = int(edf_duration_sec // 30)
        print("\n===== EDF 与 CSV 粗略对齐检查 =====")
        print("EDF 估计 epoch 数:", edf_epoch_count)
        print("CSV 标注 epoch 数:", len(label_df))
        print("差值:", len(label_df) - edf_epoch_count)

        if abs(len(label_df) - edf_epoch_count) <= 1:
            print("结论: CSV 标注数量与 EDF 时长基本匹配。")
        else:
            print("结论: CSV 标注数量与 EDF 时长不完全匹配，可能存在开灯/关灯截取、记录前后空白段、或时间起点不一致。")

    return label_df


def preview_edf_with_mne(path):
    print("\n===== MNE 读取 EDF =====")
    raw = mne.io.read_raw_edf(path, preload=False, stim_channel=None, verbose="ERROR")

    print(raw)
    print("\n通道名:")
    print(raw.ch_names)

    print("\nMNE info:")
    print(raw.info)

    # 保存前 30 秒波形图
    n_channels = min(12, len(raw.ch_names))
    fig = raw.plot(
        start=0,
        duration=30,
        n_channels=n_channels,
        scalings="auto",
        show=False
    )
    fig.savefig("edf_first_30s.png", dpi=200)
    print("\n已保存前 30 秒波形图到 edf_first_30s.png")

    return raw


if __name__ == "__main__":
    channel_df, duration_sec = inspect_edf_header(edf_path)
    label_df = inspect_label_csv(csv_path, duration_sec)
    raw = preview_edf_with_mne(edf_path)