import csv
import io
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SPK Pemilihan Pelembap Wajah (AHP + SAW)",
    layout="wide"
)

# ==========================================
# KONFIGURASI KRITERIA
# ==========================================
CRITERIA = [
    {"kode": "C1", "nama": "Tipe Jenis Kulit", "default_tipe": "Benefit"},
    {"kode": "C2", "nama": "Masalah Kulit", "default_tipe": "Benefit"},
    {"kode": "C3", "nama": "Harga", "default_tipe": "Cost"},
    {"kode": "C4", "nama": "Tekstur Produk", "default_tipe": "Benefit"},
    {"kode": "C5", "nama": "Isi/Netto", "default_tipe": "Benefit"},
]
CODES = [c["kode"] for c in CRITERIA]
NAMES = [f"{c['nama']} ({c['kode']})" for c in CRITERIA]
PAIRS = [
    (0, 1), (0, 2), (0, 3), (0, 4),
    (1, 2), (1, 3), (1, 4),
    (2, 3), (2, 4),
    (3, 4)
]
RI_TABLE = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}


# ==========================================
# FUNGSI BACA CSV AHP & PERHITUNGAN
# ==========================================
def parse_ahp_csv_stream(text_stream):
    """Membaca tabel 2 (Geometric Mean) dari stream CSV responden."""
    rows = []
    header = None
    reader = csv.reader(text_stream)
    in_section_2 = False
    for row in reader:
        if not any(cell.strip() for cell in row):
            if in_section_2 and rows:
                break
            continue
        if row[0].strip().startswith("2. Geometric Mean"):
            in_section_2 = True
            continue
        if in_section_2:
            if row[0].strip() == "No":
                gm_idx = next(
                    (i for i, c in enumerate(row) if "Geometric Mean" in c),
                    4
                )
                header = [c.strip() for c in row[:gm_idx]]
                continue
            if header and row[0].strip().isdigit():
                rows.append(row[:len(header)])

    df = pd.DataFrame(rows, columns=header)
    for col in df.columns[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_ahp_from_csv(filepath):
    """Membaca tabel 2 (Geometric Mean) dari file CSV lokal."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        return parse_ahp_csv_stream(f)


def compute_ahp(df_resp):
    """Menghitung seluruh tahapan AHP secara otomatis dari tabel responden."""
    resp_cols = [c for c in df_resp.columns if c not in ["No", "Perbandingan"]]
    df_gm = df_resp.copy()

    # 1. Geometric Mean tiap pasangan
    gm_values = []
    for _, row in df_gm.iterrows():
        vals = [float(row[c]) for c in resp_cols if pd.notna(row[c]) and float(row[c]) > 0]
        gm = float(np.prod(vals) ** (1.0 / len(vals)))
        gm_values.append(gm)
    df_gm["Geometric Mean"] = gm_values

    # 2. Matriks Pairwise Comparison (5x5)
    n = len(CODES)
    M = np.ones((n, n), dtype=float)
    for (i, j), val in zip(PAIRS, gm_values):
        M[i, j] = val
        M[j, i] = 1.0 / val

    col_sum = M.sum(axis=0)

    # 3. Normalisasi & Bobot Prioritas
    M_norm = M / col_sum
    weights = M_norm.mean(axis=1)

    # 4. Weighted Sum Vector & Consistency Vector
    M_weighted = M * weights
    weighted_sum = M_weighted.sum(axis=1)
    consistency_vec = weighted_sum / weights

    # 5. Lambda Max, CI, CR
    lambda_max = float(consistency_vec.mean())
    ci = (lambda_max - n) / (n - 1)
    ri = RI_TABLE[n]
    cr = ci / ri

    return {
        "df_gm": df_gm,
        "M": M,
        "col_sum": col_sum,
        "M_norm": M_norm,
        "weights": weights,
        "M_weighted": M_weighted,
        "weighted_sum": weighted_sum,
        "consistency_vec": consistency_vec,
        "lambda_max": lambda_max,
        "ci": ci,
        "ri": ri,
        "cr": cr,
    }


def compute_saw(df_alt, weights, attr_types):
    """Menghitung seluruh tahapan SAW menggunakan bobot dari AHP."""
    X = df_alt[CODES].astype(float).copy()
    R = pd.DataFrame(index=df_alt.index, columns=CODES, dtype=float)

    for col in CODES:
        if attr_types[col] == "Benefit":
            R[col] = X[col] / X[col].max()
        else:  # Cost
            R[col] = X[col].min() / X[col]

    W_series = pd.Series(weights, index=CODES)
    weighted_R = R.mul(W_series, axis=1)
    scores = weighted_R.sum(axis=1)

    hasil = pd.DataFrame({
        "Alternatif": df_alt["Alternatif"],
        "Nilai Preferensi (V)": scores
    })
    hasil["Peringkat"] = hasil["Nilai Preferensi (V)"].rank(
        ascending=False, method="min"
    ).astype(int)
    hasil = hasil.sort_values("Peringkat").reset_index(drop=True)

    return R, weighted_R, hasil


def generate_sample_alternatives(n=30):
    """Membuat 30 data contoh sementara jika data_alternatif.csv tidak ditemukan."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "Alternatif": [f"Pelembap Produk {i:02d}" for i in range(1, n + 1)],
        "C1": rng.integers(1, 6, size=n),
        "C2": rng.integers(1, 6, size=n),
        "C3": rng.integers(25, 250, size=n) * 1000,
        "C4": rng.integers(1, 6, size=n),
        "C5": rng.choice([30, 50, 75, 100], size=n)
    })


# ==========================================
# INISIALISASI SESSION STATE
# ==========================================
if "df_resp" not in st.session_state:
    try:
        st.session_state["df_resp"] = load_ahp_from_csv("Perhitungan SPK - Geometric Mean.csv")
    except FileNotFoundError:
        st.error("File 'Perhitungan SPK - Geometric Mean.csv' tidak ditemukan di folder yang sama dengan app.py.")
        st.stop()

if "attr_types" not in st.session_state:
    st.session_state["attr_types"] = {c["kode"]: c["default_tipe"] for c in CRITERIA}

if "df_alt" not in st.session_state:
    try:
        st.session_state["df_alt"] = pd.read_csv("data_alternatif.csv")[["Alternatif", "C1", "C2", "C3", "C4", "C5"]]
        st.session_state["is_sample_alt"] = False
    except FileNotFoundError:
        st.session_state["df_alt"] = generate_sample_alternatives(30)
        st.session_state["is_sample_alt"] = True

# Hitung AHP secara otomatis dari data responden terbaru
ahp = compute_ahp(st.session_state["df_resp"])

# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
st.sidebar.title("Navigasi SPK")
menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "1. Menu Utama & Input Data",
        "2. Perhitungan AHP (Bobot Kriteria)",
        "3. Perhitungan SAW & Hasil Peringkat",
        "4. Analisis Sensitivitas"
    ]
)

st.sidebar.markdown("---")
st.sidebar.metric("Consistency Ratio (CR)", f"{ahp['cr']*100:.2f}%")
if ahp["cr"] <= 0.10:
    st.sidebar.success("Status AHP: Konsisten (CR ≤ 10%)")
else:
    st.sidebar.error("Status AHP: Tidak Konsisten (CR > 10%)")


# ==========================================
# MENU 1: MENU UTAMA & INPUT DATA
# ==========================================
if menu == "1. Menu Utama & Input Data":
    st.title("Sistem Pendukung Keputusan Pemilihan Pelembap Wajah")
    st.caption("Implementasi Metode Terintegrasi AHP (Pembobotan Kriteria) & SAW (Pemeringkatan Alternatif)")

    st.subheader("A. Daftar Kriteria & Jenis Atribut")
    cols = st.columns(5)
    for idx, c in enumerate(CRITERIA):
        with cols[idx]:
            st.markdown(f"**{c['kode']} – {c['nama']}**")
            st.session_state["attr_types"][c["kode"]] = st.selectbox(
                f"Tipe {c['kode']}",
                ["Benefit", "Cost"],
                index=0 if st.session_state["attr_types"][c["kode"]] == "Benefit" else 1,
                key=f"sel_{c['kode']}"
            )

    st.markdown("---")
    st.subheader("B. Data Penilaian Responden AHP (dari CSV)")
    uploaded_ahp = st.file_uploader("Upload file CSV AHP baru (opsional)", type=["csv"], key="upload_ahp")
    if uploaded_ahp is not None:
        try:
            text_stream = io.StringIO(uploaded_ahp.getvalue().decode("utf-8-sig"))
            df_ahp_new = parse_ahp_csv_stream(text_stream)
            if not df_ahp_new.empty:
                st.session_state["df_resp"] = df_ahp_new
                st.success("Berhasil memuat data responden AHP baru.")
            else:
                st.error("Format CSV AHP tidak sesuai (bagian '2. Geometric Mean' tidak ditemukan).")
        except Exception as e:
            st.error(f"Gagal membaca CSV AHP: {e}")

    st.info("Anda dapat mengubah nilai skala Saaty langsung di tabel di bawah ini. Seluruh tahapan AHP dan SAW akan dihitung ulang secara otomatis.")

    edited_resp = st.data_editor(
        st.session_state["df_resp"],
        use_container_width=True,
        hide_index=True,
        disabled=["No", "Perbandingan"]
    )
    st.session_state["df_resp"] = edited_resp

    st.markdown("---")
    st.subheader("C. Data Alternatif Produk (Minimal 30 Data)")
    st.write("Format kolom CSV alternatif wajib: `Alternatif, C1, C2, C3, C4, C5`")

    uploaded_alt = st.file_uploader("Upload file CSV Data Alternatif baru (opsional)", type=["csv"], key="upload_alt")
    if uploaded_alt is not None:
        df_uploaded = pd.read_csv(uploaded_alt)
        required_cols = {"Alternatif", "C1", "C2", "C3", "C4", "C5"}
        if required_cols.issubset(df_uploaded.columns):
            st.session_state["df_alt"] = df_uploaded[["Alternatif", "C1", "C2", "C3", "C4", "C5"]]
            st.session_state["is_sample_alt"] = False
            st.success(f"Berhasil memuat {len(df_uploaded)} data alternatif.")
        else:
            st.error(f"Kolom CSV tidak sesuai. Harus memiliki: {', '.join(required_cols)}")

    if st.session_state["is_sample_alt"]:
        st.warning("File 'data_alternatif.csv' tidak ditemukan. Aplikasi menampilkan 30 data contoh sementara.")
    else:
        st.success(f"Data alternatif aktif: {len(st.session_state['df_alt'])} produk pelembap.")

    st.dataframe(st.session_state["df_alt"], use_container_width=True)


# ==========================================
# MENU 2: PERHITUNGAN AHP
# ==========================================
elif menu == "2. Perhitungan AHP (Bobot Kriteria)":
    st.title("Tahapan Perhitungan AHP")

    st.subheader("1. Agregasi Responden (Geometric Mean)")
    st.dataframe(ahp["df_gm"], use_container_width=True, hide_index=True)

    st.subheader("2. Matriks Pairwise Comparison")
    df_M = pd.DataFrame(ahp["M"], index=NAMES, columns=CODES)
    df_M.loc["JUMLAH"] = ahp["col_sum"]
    st.dataframe(df_M.style.format("{:.4f}"), use_container_width=True)

    st.subheader("3. Normalisasi Matriks & Bobot Prioritas")
    df_norm = pd.DataFrame(ahp["M_norm"], index=NAMES, columns=CODES)
    df_norm["Bobot Prioritas (w)"] = ahp["weights"]
    df_norm["Persentase (%)"] = ahp["weights"] * 100
    st.dataframe(
        df_norm.style.format({c: "{:.4f}" for c in CODES + ["Bobot Prioritas (w)"]} | {"Persentase (%)": "{:.2f}%"}),
        use_container_width=True
    )

    st.bar_chart(pd.Series(ahp["weights"], index=CODES, name="Bobot AHP"))

    st.subheader("4. Weighted Sum Vector & Consistency Vector")
    df_wsv = pd.DataFrame({
        "Kriteria": NAMES,
        "Weighted Sum": ahp["weighted_sum"],
        "Bobot (w)": ahp["weights"],
        "Consistency Vector": ahp["consistency_vec"]
    })
    st.dataframe(
        df_wsv.style.format({"Weighted Sum": "{:.4f}", "Bobot (w)": "{:.4f}", "Consistency Vector": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("5. Pengujian Konsistensi (CR ≤ 0,10)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lambda Max (λmaks)", f"{ahp['lambda_max']:.4f}")
    c2.metric("Consistency Index (CI)", f"{ahp['ci']:.4f}")
    c3.metric("Random Index (RI, n=5)", f"{ahp['ri']:.2f}")
    c4.metric("Consistency Ratio (CR)", f"{ahp['cr']:.4f} ({ahp['cr']*100:.2f}%)")

    if ahp["cr"] <= 0.10:
        st.success("Hasil Uji Konsistensi: KONSISTEN (CR ≤ 0,10). Bobot kriteria valid digunakan untuk metode SAW.")
    else:
        st.error("Hasil Uji Konsistensi: TIDAK KONSISTEN (CR > 0,10). Silakan tinjau ulang penilaian responden.")


# ==========================================
# MENU 3: PERHITUNGAN SAW & HASIL
# ==========================================
elif menu == "3. Perhitungan SAW & Hasil Peringkat":
    st.title("Tahapan Perhitungan SAW & Hasil Pemeringkatan")

    df_alt = st.session_state["df_alt"]
    attr_types = st.session_state["attr_types"]
    R, weighted_R, hasil = compute_saw(df_alt, ahp["weights"], attr_types)

    st.subheader("1. Matriks Keputusan (Data Alternatif)")
    st.dataframe(df_alt, use_container_width=True, hide_index=True)

    st.subheader("2. Matriks Ternormalisasi (R)")
    df_R_show = pd.concat([df_alt[["Alternatif"]], R], axis=1)
    st.dataframe(df_R_show.style.format({c: "{:.4f}" for c in CODES}), use_container_width=True, hide_index=True)

    st.subheader("3. Kontribusi Kriteria (Matriks R × Bobot AHP)")
    df_wR_show = pd.concat([df_alt[["Alternatif"]], weighted_R], axis=1)
    df_wR_show["Total Skor (V)"] = weighted_R.sum(axis=1)
    st.dataframe(
        df_wR_show.style.format({c: "{:.4f}" for c in CODES + ["Total Skor (V)"]}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("4. Hasil Pemeringkatan Akhir")
    top1 = hasil.iloc[0]
    bottom1 = hasil.iloc[-1]

    col_a, col_b = st.columns(2)
    col_a.success(f"**Peringkat Tertinggi (#1):** {top1['Alternatif']} — Skor: **{top1['Nilai Preferensi (V)']:.4f}**")
    col_b.error(f"**Peringkat Terendah (#{len(hasil)}):** {bottom1['Alternatif']} — Skor: **{bottom1['Nilai Preferensi (V)']:.4f}**")

    st.dataframe(
        hasil.style.format({"Nilai Preferensi (V)": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Grafik 10 Besar Alternatif Terbaik")
    top10 = hasil.head(10).set_index("Alternatif")["Nilai Preferensi (V)"]
    st.bar_chart(top10)


# ==========================================
# MENU 4: ANALISIS SENSITIVITAS
# ==========================================
elif menu == "4. Analisis Sensitivitas":
    st.title("Analisis Sensitivitas Bobot Kriteria")
    st.write("Menguji perubahan hasil pemeringkatan ketika bobot salah satu kriteria diubah, dengan tetap mempertahankan total bobot sebesar 1.")

    df_alt = st.session_state["df_alt"]
    attr_types = st.session_state["attr_types"]
    base_weights = ahp["weights"].copy()

    target_code = st.selectbox("Pilih kriteria yang bobotnya akan diubah:", CODES)
    target_idx = CODES.index(target_code)

    new_w = st.slider(
        f"Ubah bobot {target_code} (Bobot awal: {base_weights[target_idx]:.4f})",
        min_value=0.05,
        max_value=0.80,
        value=float(round(base_weights[target_idx], 2)),
        step=0.05
    )

    # Normalisasi ulang bobot kriteria lain secara proporsional agar total tetap = 1
    sim_weights = base_weights.copy()
    remaining_old = 1.0 - base_weights[target_idx]
    remaining_new = 1.0 - new_w
    for i in range(len(sim_weights)):
        if i == target_idx:
            sim_weights[i] = new_w
        else:
            sim_weights[i] = base_weights[i] * (remaining_new / remaining_old)

    df_w_comp = pd.DataFrame({
        "Kriteria": NAMES,
        "Bobot Awal (AHP)": base_weights,
        "Bobot Simulasi": sim_weights
    })
    st.subheader("Perbandingan Bobot (Total = 1.0000)")
    st.dataframe(
        df_w_comp.style.format({"Bobot Awal (AHP)": "{:.4f}", "Bobot Simulasi": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )
    st.caption(f"Verifikasi Total Bobot Simulasi: **{sim_weights.sum():.4f}**")

    _, _, hasil_awal = compute_saw(df_alt, base_weights, attr_types)
    _, _, hasil_baru = compute_saw(df_alt, sim_weights, attr_types)

    comp = hasil_awal.merge(
        hasil_baru, on="Alternatif", suffixes=(" Awal", " Baru")
    )
    comp["Perubahan Peringkat"] = comp["Peringkat Awal"] - comp["Peringkat Baru"]

    st.subheader("Perbandingan Peringkat Awal vs Simulasi")
    st.dataframe(
        comp.style.format({
            "Nilai Preferensi (V) Awal": "{:.4f}",
            "Nilai Preferensi (V) Baru": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )
